"""L5 Review&Report: static HTML continuity dashboard (jinja2, zero JS).

``build_report`` renders ``report/index.html`` — shots × latest verdict,
worst-first — plus one page per shot with check score curves as inline SVG
sparklines (failing spans shaded), diagnosis text, evidence thumbnails, and
the canonical references the take was judged against. Everything is read
from the store; GPU minutes come from take manifests (recorded by the
orchestrator), so the report layer needs no view of the job queue.
"""

from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import jinja2
from pydantic import JsonValue

from raccord.core.ids import BlobRef
from raccord.world.store import TakeRecord, VerdictRecord, WorldStore

_PNG_MAGIC = b"\x89PNG"

_RANK = {"fail": 0, "repairable": 1, "pass_with_warnings": 2, "pass": 3}
_UNRENDERED_RANK = 4

_ENV = jinja2.Environment(
    loader=jinja2.FunctionLoader(
        lambda name: (resources.files("raccord.report") / "templates" / name).read_text(
            encoding="utf-8"
        )
    ),
    autoescape=True,
    undefined=jinja2.StrictUndefined,
)


@dataclass(frozen=True, slots=True)
class ShotRow:
    """One dashboard row: a shot with its latest take/verdict rollup."""

    shot_id: str
    story_pos: str
    classification: str  # "unrendered" when no take exists
    needs_human: bool
    attempts: int
    gpu_minutes: float
    diagnosis: str

    @property
    def rank(self) -> tuple[int, int]:
        """Worst-first sort key (needs_human ahead of plain fail)."""
        base = _RANK.get(self.classification, _UNRENDERED_RANK)
        return (base, 0 if self.needs_human else 1)


def sparkline_svg(
    curve: list[float | None],
    spans: list[tuple[int, int]],
    width: int = 240,
    height: int = 40,
) -> str:
    """Inline SVG sparkline of a [0, 1] score curve with shaded failing spans.

    ``None`` frames (no signal) break the polyline. Pure string assembly —
    deterministic for identical inputs.
    """
    if not curve:
        return f'<svg class="spark" width="{width}" height="{height}"></svg>'
    step = width / max(len(curve) - 1, 1)

    def x(idx: int) -> float:
        return round(idx * step, 2)

    def y(value: float) -> float:
        clamped = min(max(value, 0.0), 1.0)
        return round(height - 2 - clamped * (height - 4), 2)

    parts = [f'<svg class="spark" width="{width}" height="{height}">']
    for start, end in spans:
        rect_w = round(max(end - 1 - start, 0) * step + step / 2, 2)
        parts.append(
            f'<rect class="failing" x="{x(start)}" y="0" width="{rect_w}" height="{height}"/>'
        )
    segment: list[str] = []
    for idx, value in enumerate(curve):
        if value is None:
            if len(segment) > 1:
                parts.append(f'<polyline class="curve" points="{" ".join(segment)}"/>')
            segment = []
            continue
        segment.append(f"{x(idx)},{y(value)}")
    if len(segment) > 1:
        parts.append(f'<polyline class="curve" points="{" ".join(segment)}"/>')
    parts.append("</svg>")
    return "".join(parts)


def build_report(store: WorldStore, out_dir: Path) -> Path:
    """Write the dashboard and per-shot pages; returns the index path."""
    out_dir = Path(out_dir)
    assets = out_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    rows = []
    pages = []
    for shot in store.list_shots():
        takes = store.takes_for_shot(shot.shot_id)
        latest_verdict = _latest_verdict(store, takes)
        rows.append(_row(shot.shot_id, str(shot.story_pos), takes, latest_verdict))
        pages.append(_shot_page(store, shot.shot_id, str(shot.story_pos), takes, assets))
    rows.sort(key=lambda r: (r.rank, r.story_pos, r.shot_id))

    (out_dir / "index.html").write_text(
        _ENV.get_template("index.html.j2").render(rows=rows), encoding="utf-8"
    )
    for page in pages:
        (out_dir / f"shot-{page['shot_id']}.html").write_text(
            _ENV.get_template("shot.html.j2").render(**page), encoding="utf-8"
        )
    return out_dir / "index.html"


def _latest_verdict(store: WorldStore, takes: tuple[TakeRecord, ...]) -> VerdictRecord | None:
    latest = None
    for take in takes:
        verdicts = store.verdicts_for_take(take.take_id)
        if verdicts:
            latest = verdicts[-1]
    return latest


def _row(
    shot_id: str,
    story_pos: str,
    takes: tuple[TakeRecord, ...],
    verdict: VerdictRecord | None,
) -> ShotRow:
    gpu_seconds = 0.0
    attempts = 0
    for take in takes:
        raw = take.manifest.get("gpu_seconds", 0.0)
        if isinstance(raw, int | float):
            gpu_seconds += float(raw)
        attempt = take.manifest.get("attempt")
        if isinstance(attempt, int):
            attempts = max(attempts, attempt)
    if verdict is None:
        return ShotRow(shot_id, story_pos, "unrendered", False, attempts, gpu_seconds / 60, "")
    return ShotRow(
        shot_id=shot_id,
        story_pos=story_pos,
        classification=verdict.classification,
        needs_human=verdict.diagnosis.startswith("needs_human:"),
        attempts=max(attempts, len(takes)),
        gpu_minutes=gpu_seconds / 60,
        diagnosis=verdict.diagnosis,
    )


def _shot_page(
    store: WorldStore,
    shot_id: str,
    story_pos: str,
    takes: tuple[TakeRecord, ...],
    assets: Path,
) -> dict[str, object]:
    take_blocks = []
    for take in reversed(takes):  # newest first
        for verdict in reversed(store.verdicts_for_take(take.take_id)):
            take_blocks.append(
                {
                    "take_id": take.take_id,
                    "attempt": take.manifest.get("attempt", "?"),
                    "classification": verdict.classification,
                    "diagnosis": verdict.diagnosis,
                    "checks": _check_blocks(store, verdict, assets),
                }
            )
    return {
        "shot_id": shot_id,
        "story_pos": story_pos,
        "take_blocks": take_blocks,
        "references": _reference_blocks(store, shot_id, assets),
    }


def _check_blocks(
    store: WorldStore, verdict: VerdictRecord, assets: Path
) -> list[dict[str, object]]:
    checks = verdict.scores.get("checks")
    if not isinstance(checks, list):
        return []
    blocks: list[dict[str, object]] = []
    for check in checks:
        if not isinstance(check, dict):
            continue
        curve = [
            value if isinstance(value, int | float) else None
            for value in _as_list(check.get("curve"))
        ]
        spans: list[tuple[int, int]] = []
        for span in _as_list(check.get("failing_spans")):
            if (
                isinstance(span, list)
                and len(span) == 2
                and isinstance(span[0], int)
                and isinstance(span[1], int)
            ):
                spans.append((span[0], span[1]))
        evidence = check.get("evidence")
        thumbnails = []
        if isinstance(evidence, dict):
            for frame_idx in sorted(evidence, key=int):
                sha = evidence[frame_idx]
                if isinstance(sha, str) and _export_blob(store, sha, assets):
                    thumbnails.append({"frame": frame_idx, "src": f"assets/{sha}.png"})
        blocks.append(
            {
                "check_id": check.get("check_id", "?"),
                "score": check.get("score"),
                "diagnosis": check.get("diagnosis", ""),
                "sparkline": sparkline_svg(curve, spans),
                "thumbnails": thumbnails,
            }
        )
    return blocks


def _reference_blocks(store: WorldStore, shot_id: str, assets: Path) -> list[dict[str, object]]:
    shot = store.shot(shot_id)
    snapshot = store.world().at(shot.story_pos)
    blocks: list[dict[str, object]] = []
    for entity_id in shot.entities:
        entity = next((e for e in snapshot.entities if e.entity_id == entity_id), None)
        if entity is None:
            continue
        state = entity.active_state()
        images: list[dict[str, str | None]] = []
        for ref in state.references:
            if _export_blob(store, ref.blob_ref, assets):
                images.append({"src": f"assets/{ref.blob_ref}.png", "role": ref.role})
            else:
                images.append({"src": None, "role": f"{ref.role} (non-image)"})
        blocks.append({"label": f"{entity.name}@{state.name}", "images": images})
    return blocks


def _export_blob(store: WorldStore, sha: str, assets: Path) -> bool:
    """Copy a blob into the report assets when it is a PNG; returns success."""
    data = store.blobs.get(BlobRef(sha))
    if not data.startswith(_PNG_MAGIC):
        return False
    target = assets / f"{sha}.png"
    if not target.exists():  # blobs are immutable: same sha, same bytes
        target.write_bytes(data)
    return True


def _as_list(value: JsonValue | None) -> list[JsonValue]:
    return value if isinstance(value, list) else []
