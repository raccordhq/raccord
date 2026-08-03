"""The OpenBook web application.

A small JSON API plus a single static page. Uploads start a background job; the
page polls it and offers the finished PDF (and the text renderings) for
download.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from openbook.config import Settings, load_settings
from openbook.ingest import SUPPORTED_EXTENSIONS
from openbook.jobs import Job, JobStore, ModelFactory, run_job
from openbook.languages import catalog
from openbook.translate.anthropic_model import EFFORT_CHOICES, MODEL_CHOICES

STATIC_DIR = Path(__file__).parent / "static"

_MEDIA_TYPES = {
    "pdf": "application/pdf",
    "markdown": "text/markdown; charset=utf-8",
    "html": "text/html; charset=utf-8",
    "text": "text/plain; charset=utf-8",
}


def create_app(
    settings: Settings | None = None, *, model_factory: ModelFactory | None = None
) -> FastAPI:
    """Build the ASGI application.

    Args:
        settings: Configuration; read from the environment when omitted.
        model_factory: Builds the translation engine. Tests pass a fake here;
            in production the default constructs a Claude-backed engine on
            demand so the server starts even without an API key.

    Returns:
        The configured :class:`~fastapi.FastAPI` app.
    """
    config = settings or load_settings()
    store = JobStore(config.work_dir, ttl_seconds=config.job_ttl_seconds)

    app = FastAPI(
        title="OpenBook",
        version="0.1.0",
        summary="Translate any book into any language and download it as a PDF.",
    )
    app.state.settings = config
    app.state.store = store

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        """Serve the single-page interface."""
        page = STATIC_DIR / "index.html"
        if not page.is_file():  # pragma: no cover - packaging error
            raise HTTPException(status_code=500, detail="UI assets are missing")
        return HTMLResponse(page.read_text(encoding="utf-8"))

    @app.get("/api/config")
    async def api_config() -> dict[str, Any]:
        """Describe what the server accepts, for the UI to render."""
        return {
            "languages": [
                {
                    "code": language.code,
                    "name": language.name,
                    "endonym": language.endonym,
                    "rtl": language.rtl,
                }
                for language in catalog()
            ],
            "models": [{"id": ident, "label": label} for ident, label in MODEL_CHOICES],
            "efforts": list(EFFORT_CHOICES),
            "default_model": config.model,
            "default_effort": config.effort,
            "extensions": list(SUPPORTED_EXTENSIONS),
            "max_upload_bytes": config.max_upload_bytes,
            "ready": config.has_api_key or model_factory is not None,
        }

    @app.post("/api/jobs", status_code=202)
    async def create_job(
        background: BackgroundTasks,
        language: str = Form(...),
        file: UploadFile | None = File(default=None),
        text: str | None = Form(default=None),
        title: str | None = Form(default=None),
        model: str | None = Form(default=None),
    ) -> JSONResponse:
        """Accept a book and start translating it.

        Args:
            background: FastAPI background task registry.
            language: Target language; any free-form name is accepted.
            file: The uploaded book.
            text: Pasted text, used when no file is supplied.
            title: Title to use for pasted text.
            model: Engine override.

        Returns:
            The newly created job.

        Raises:
            HTTPException: If the request carried no readable book, the upload
                was too large, or the language was blank.
        """
        store.purge_expired()

        if file is not None and file.filename:
            data = await file.read()
            filename = file.filename
        elif text and text.strip():
            data = text.encode("utf-8")
            filename = f"{(title or 'Pasted text').strip()}.txt"
        else:
            raise HTTPException(status_code=400, detail="Upload a file or paste some text.")

        if len(data) > config.max_upload_bytes:
            limit = config.max_upload_bytes // (1024 * 1024)
            raise HTTPException(status_code=413, detail=f"That file is larger than {limit} MB.")
        if not data.strip():
            raise HTTPException(status_code=400, detail="That file is empty.")

        chosen = model or config.model
        allowed = {ident for ident, _ in MODEL_CHOICES}
        if chosen not in allowed:
            raise HTTPException(status_code=400, detail=f"Unknown model {chosen!r}.")

        try:
            job = store.create(filename=filename, target=language, model=chosen)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        def factory() -> Any:
            if model_factory is not None:
                return model_factory()
            from openbook.translate.anthropic_model import AnthropicChatModel

            return AnthropicChatModel(api_key=config.api_key, model=chosen, effort=config.effort)

        background.add_task(
            run_job,
            store,
            job,
            data,
            factory,
            batch_chars=config.batch_chars,
            concurrency=config.concurrency,
            font_dir=config.font_dir,
        )
        return JSONResponse(job.to_dict(), status_code=202)

    @app.get("/api/jobs")
    async def list_jobs() -> dict[str, Any]:
        """List the jobs this server knows about."""
        return {"jobs": [job.to_dict() for job in store.list()]}

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str) -> dict[str, Any]:
        """Return the current state of one job.

        Args:
            job_id: The job identifier.

        Returns:
            The job as a dictionary.

        Raises:
            HTTPException: If no such job exists.
        """
        return _require(store, job_id).to_dict()

    @app.get("/api/jobs/{job_id}/download/{fmt}")
    async def download(job_id: str, fmt: str) -> FileResponse:
        """Download one of a finished job's outputs.

        Args:
            job_id: The job identifier.
            fmt: ``pdf``, ``markdown``, ``html`` or ``text``.

        Returns:
            The file, as an attachment.

        Raises:
            HTTPException: If the job or the requested output does not exist.
        """
        job = _require(store, job_id)
        path = store.output_path(job, fmt)
        if path is None:
            raise HTTPException(status_code=404, detail=f"No {fmt} output for this job.")
        return FileResponse(
            path,
            media_type=_MEDIA_TYPES.get(fmt, "application/octet-stream"),
            filename=path.name,
        )

    @app.delete("/api/jobs/{job_id}", status_code=204)
    async def delete_job(job_id: str) -> None:
        """Delete a job and its files.

        Args:
            job_id: The job identifier.

        Raises:
            HTTPException: If no such job exists.
        """
        store.remove(_require(store, job_id))

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        """Report whether the server can translate."""
        return {
            "status": "ok",
            "engine_configured": config.has_api_key or model_factory is not None,
            "model": config.model,
            "jobs": len(store.list()),
        }

    return app


def _require(store: JobStore, job_id: str) -> Job:
    """Fetch a job or raise a 404."""
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="No such job. It may have expired.")
    return job


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:  # pragma: no cover - entry point
    """Run the app with uvicorn.

    Args:
        host: Interface to bind.
        port: Port to listen on.
    """
    import uvicorn

    uvicorn.run(create_app(), host=host, port=port, log_level="info")


__all__ = ["create_app", "serve"]
