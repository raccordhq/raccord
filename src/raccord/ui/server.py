"""The raccord daemon (M9): JSON API + SSE + blob streaming, FastAPI.

Single process, read-mostly: the ONLY mutations are take accept/override
(the M5 calibration path, shared with the CLI), render enqueue, and repair
enqueue — all three delegated to :mod:`raccord.report.feedback` and the
:class:`~raccord.ui.facade.OrchestratorFacade`. No auth: the daemon binds
to localhost by default and trusts its user (documented in docs/ui.md).
"""

import json
import re
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, JsonValue

from raccord.core.errors import NotFoundError, RaccordError
from raccord.core.ids import BlobRef
from raccord.report.feedback import accept_take, override_take
from raccord.ui import data, pages
from raccord.ui.facade import OrchestratorFacade
from raccord.world.store import WorldStore

_CHUNK = 64 * 1024

_RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")

_SSE_POLL_SECONDS = 15.0
"""Heartbeat interval: a comment line keeps idle SSE connections alive."""


class AcceptBody(BaseModel):
    """POST body for take acceptance."""

    note: str = ""


class OverrideBody(BaseModel):
    """POST body for verdict override (the reason is mandatory)."""

    reason: str


class _Unsatisfiable(Exception):
    """Requested range lies outside the blob."""


def _parse_range(header: str, size: int) -> tuple[int, int] | None:
    """Parse a single-range ``Range`` header into inclusive (start, end).

    Returns ``None`` for malformed headers (HTTP: ignore, serve 200).

    Raises:
        _Unsatisfiable: If the range lies outside the blob (HTTP 416).
    """
    match = _RANGE_RE.fullmatch(header.strip())
    if match is None:
        return None
    start_text, end_text = match.groups()
    if not start_text and not end_text:
        return None
    if not start_text:  # suffix form: the last N bytes
        suffix = int(end_text)
        if suffix == 0 or size == 0:
            raise _Unsatisfiable
        return max(size - suffix, 0), size - 1
    start = int(start_text)
    if start >= size:
        raise _Unsatisfiable
    end = min(int(end_text), size - 1) if end_text else size - 1
    if end < start:
        raise _Unsatisfiable
    return start, end


def _content_type(head: bytes) -> str:
    if head.startswith(b"\x89PNG"):
        return "image/png"
    if head.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if head[4:8] == b"ftyp":
        return "video/mp4"
    return "application/octet-stream"


def _file_chunks(path: Path, start: int, end: int) -> Iterator[bytes]:
    """Yield the inclusive byte range [start, end] of a file in chunks."""
    remaining = end - start + 1
    with path.open("rb") as handle:
        handle.seek(start)
        while remaining > 0:
            chunk = handle.read(min(_CHUNK, remaining))
            if not chunk:
                return
            remaining -= len(chunk)
            yield chunk


def create_app(project_root: Path, facade: OrchestratorFacade, *, project_id: str) -> FastAPI:
    """Build the daemon app over one project.

    The facade's worker thread starts/stops with the app lifespan; request
    handlers open short-lived stores (SQLite connections are per-thread —
    handlers run in the threadpool).
    """
    root = Path(project_root)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        facade.start()
        try:
            yield
        finally:
            facade.stop()

    app = FastAPI(title="raccord", lifespan=lifespan)

    @app.exception_handler(RaccordError)
    async def _raccord_error(_: Request, exc: RaccordError) -> JSONResponse:
        status = 404 if isinstance(exc, NotFoundError) else 409
        return JSONResponse(status_code=status, content={"detail": str(exc)})

    # -- reads ---------------------------------------------------------------

    @app.get("/api/project")
    def project() -> dict[str, JsonValue]:
        with WorldStore(root) as store:
            return data.project_summary(store, project_id=project_id, family=facade.family)

    @app.get("/api/shots")
    def shots(order: str = Query("worst", pattern="^(worst|story)$")) -> dict[str, JsonValue]:
        with WorldStore(root) as store:
            rows: list[JsonValue] = list(data.shots_json(store, worst_first=order == "worst"))
        return {"shots": rows}

    @app.get("/api/takes/{take_id}")
    def take(take_id: str) -> dict[str, JsonValue]:
        with WorldStore(root) as store:
            return data.take_json(store, take_id)

    @app.get("/api/world")
    def world() -> dict[str, JsonValue]:
        with WorldStore(root) as store:
            return data.world_json(store)

    @app.get("/api/contracts/{shot_id}")
    def contract(shot_id: str) -> dict[str, JsonValue]:
        with WorldStore(root) as store:
            return data.contract_json(store, shot_id, facade.family)

    @app.get("/blobs/{sha256}")
    def blob(sha256: str, request: Request) -> Response:
        with WorldStore(root) as store:
            try:
                path = store.blobs.open_path(BlobRef(sha256))
            except RaccordError:
                return JSONResponse(status_code=404, content={"detail": f"blob {sha256}"})
            size = path.stat().st_size
            with path.open("rb") as handle:
                head = handle.read(16)
            media_type = _content_type(head)
        base_headers = {"Accept-Ranges": "bytes"}
        range_header = request.headers.get("range")
        span: tuple[int, int] | None = None
        if range_header is not None:
            try:
                span = _parse_range(range_header, size)
            except _Unsatisfiable:
                return Response(
                    status_code=416,
                    headers={**base_headers, "Content-Range": f"bytes */{size}"},
                )
        if span is None:
            return StreamingResponse(
                _file_chunks(path, 0, size - 1) if size else iter(()),
                media_type=media_type,
                headers={**base_headers, "Content-Length": str(size)},
            )
        start, end = span
        return StreamingResponse(
            _file_chunks(path, start, end),
            status_code=206,
            media_type=media_type,
            headers={
                **base_headers,
                "Content-Range": f"bytes {start}-{end}/{size}",
                "Content-Length": str(end - start + 1),
            },
        )

    @app.get("/api/events")
    def events(
        max_events: int | None = Query(None, alias="max", ge=1),
    ) -> StreamingResponse:
        def stream() -> Iterator[str]:
            with facade.bus.subscribe() as subscription:
                yield ": connected\n\n"
                sent = 0
                while max_events is None or sent < max_events:
                    event = subscription.get(timeout=_SSE_POLL_SECONDS)
                    if event is None:
                        yield ": keep-alive\n\n"
                        continue
                    yield f"data: {json.dumps(event, sort_keys=True)}\n\n"
                    sent += 1

        return StreamingResponse(stream(), media_type="text/event-stream")

    # -- pages (buildless: server-rendered Jinja2 + vanilla JS) -----------------

    @app.get("/", response_class=HTMLResponse)
    def dashboard_page() -> str:
        with WorldStore(root) as store:
            return pages.dashboard(store, project_id=project_id)

    @app.get("/takes/{take_id}", response_class=HTMLResponse)
    def take_page(take_id: str) -> str:
        with WorldStore(root) as store:
            return pages.take_room(store, take_id)

    @app.get("/world", response_class=HTMLResponse)
    def world_page() -> str:
        with WorldStore(root) as store:
            return pages.world_browser(store)

    @app.get("/shots/{shot_id}/contract", response_class=HTMLResponse)
    def contract_page(shot_id: str) -> str:
        with WorldStore(root) as store:
            return pages.contract_preview(store, shot_id, facade.family)

    # -- actions (the ONLY mutations) ------------------------------------------

    @app.post("/api/takes/{take_id}/accept")
    def accept(take_id: str, body: AcceptBody) -> dict[str, JsonValue]:
        with WorldStore(root) as store:
            verdict = accept_take(store, take_id, body.note)
        return {
            "take_id": take_id,
            "action": "accept",
            "verdict_id": verdict.verdict_id,
            "classification": verdict.classification,
        }

    @app.post("/api/takes/{take_id}/override")
    def override(take_id: str, body: OverrideBody) -> dict[str, JsonValue]:
        with WorldStore(root) as store:
            verdict = override_take(store, take_id, body.reason)
        return {
            "take_id": take_id,
            "action": "override",
            "verdict_id": verdict.verdict_id,
            "classification": verdict.classification,
        }

    @app.post("/api/shots/{shot_id}/render")
    def render(shot_id: str) -> dict[str, JsonValue]:
        return facade.enqueue_render(shot_id)

    @app.post("/api/takes/{take_id}/repair")
    def repair(take_id: str) -> dict[str, JsonValue]:
        return facade.enqueue_repair(take_id)

    return app
