"""L5 Review&Report: static HTML continuity dashboard (jinja2, zero JS).

``build_report`` renders ``report/index.html`` — shots × latest verdict,
worst-first — plus one page per shot with check score curves as inline SVG
sparklines (failing spans shaded), diagnosis text, evidence thumbnails, and
the canonical references the take was judged against. Everything is read
from the store; GPU minutes come from take manifests (recorded by the
orchestrator), so the report layer needs no view of the job queue.
"""

from importlib import resources
from pathlib import Path

import jinja2
from pydantic import JsonValue

from raccord.core.ids import BlobRef
from raccord.report.rows import ShotRow, latest_verdict, shot_row
from raccord.report.svg import sparkline_svg
from raccord.world.store import TakeRecord, VerdictRecord, WorldStore

__all__ = ["ShotRow", "build_report", "sparkline_svg"]

_PNG_MAGIC = b"\x89PNG"

_ENV = jinja2.Environment(
    loader=jinja2.FunctionLoader(
        lambda name: (resources.files("raccord.report") / "templates" / name).read_text(
            encoding="utf-8"
        )
    ),
    autoescape=True,
    undefined=jinja2.StrictUndefined,
)


def build_report(store: WorldStore, out_dir: Path) -> Path:
    """Write the dashboard and per-shot pages; returns the index path."""
    out_dir = Path(out_dir)
    assets = out_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    rows = []
    pages = []
    for shot in store.list_shots():
        takes = store.takes_for_shot(shot.shot_id)
        verdict = latest_verdict(store, takes)
        rows.append(shot_row(shot.shot_id, str(shot.story_pos), takes, verdict))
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
