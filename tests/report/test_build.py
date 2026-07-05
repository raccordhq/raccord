"""HTML report: worst-first ordering, sparklines, spans, evidence, references."""

from pathlib import Path

from pydantic import JsonValue

from raccord.lint.evidence import annotate_frame
from raccord.report.build import build_report, sparkline_svg
from raccord.world.store import WorldStore
from tests.lint.fixtures import solid_frame
from tests.world.fakes import character_descriptor


def _take_with_verdict(
    store: WorldStore,
    entity: str,
    pos: str,
    classification: str,
    diagnosis: str = "",
    scores: dict[str, JsonValue] | None = None,
    attempt: int = 1,
) -> tuple[str, str]:
    shot_id = store.add_shot(pos, [entity], "close")
    manifest: dict[str, JsonValue] = {"attempt": attempt, "gpu_seconds": 30.0}
    take_id = store.record_take(shot_id, manifest, f"video-{pos}".encode())
    store.record_verdict(take_id, classification, scores or {}, diagnosis)  # type: ignore[arg-type]
    return shot_id, take_id


def test_dashboard_orders_worst_first(store: WorldStore, tmp_path: Path) -> None:
    entity = store.create_entity("Elena", character_descriptor())
    passing, _ = _take_with_verdict(store, entity, "1.1", "pass")
    warned, _ = _take_with_verdict(store, entity, "1.2", "pass_with_warnings")
    repairable, _ = _take_with_verdict(store, entity, "1.3", "repairable")
    failed, _ = _take_with_verdict(store, entity, "1.4", "fail", "identity gone")
    human, _ = _take_with_verdict(store, entity, "1.5", "fail", "needs_human: budget spent")
    unrendered = store.add_shot("1.6", [entity], "close")

    index = build_report(store, tmp_path / "report")
    html = index.read_text(encoding="utf-8")
    positions = [
        html.index(shot) for shot in (human, failed, repairable, warned, passing, unrendered)
    ]
    assert positions == sorted(positions), "rows must be worst-first"
    assert "fail (needs human)" in html
    assert "unrendered" in html


def test_shot_page_renders_curves_spans_and_evidence(store: WorldStore, tmp_path: Path) -> None:
    entity = store.create_entity("Elena", character_descriptor())
    evidence_ref = store.blobs.put(annotate_frame(solid_frame((90, 90, 90)), []))
    scores: dict[str, JsonValue] = {
        "checks": [
            {
                "check_id": "identity",
                "subject_id": "e/s",
                "score": 0.41,
                "curve": [1.0, 0.9, None, 0.2, 0.1],
                "failing_spans": [[3, 5]],
                "diagnosis": "identity drift for Elena@default from frame 3",
                "evidence": {"3": evidence_ref.sha256},
            }
        ]
    }
    shot_id, _ = _take_with_verdict(
        store, entity, "2.1", "repairable", "identity drift", scores, attempt=2
    )

    build_report(store, tmp_path / "report")
    page = (tmp_path / "report" / f"shot-{shot_id}.html").read_text(encoding="utf-8")
    assert '<svg class="spark"' in page
    assert '<polyline class="curve"' in page
    assert '<rect class="failing"' in page  # shaded span
    assert "identity drift for Elena@default from frame 3" in page
    assert f"assets/{evidence_ref.sha256}.png" in page
    assert (tmp_path / "report" / "assets" / f"{evidence_ref.sha256}.png").exists()
    # non-image canonical references degrade to labels, not broken images
    state = store.state_id(entity, "default")
    store.add_reference(entity, state, b"not-a-png", "front")
    build_report(store, tmp_path / "report")
    page = (tmp_path / "report" / f"shot-{shot_id}.html").read_text(encoding="utf-8")
    assert "non-image" in page


def test_sparkline_handles_gaps_and_empty_curves() -> None:
    svg = sparkline_svg([0.9, None, 0.8, 0.7], [(2, 4)])
    assert svg.count("<polyline") == 1  # the single-point segment is dropped
    assert '<rect class="failing"' in svg
    assert sparkline_svg([], []).startswith("<svg")
    assert sparkline_svg([0.5], []).count("<polyline") == 0  # one point, no line
