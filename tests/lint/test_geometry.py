"""GeometryScreenGrammarCheck (M6): axis of action, eyelines, gross layout.

Acceptance 2: declared-axis crossings flag with spans; an
established-by-first-pass axis freezes on the first PASSING take and later
takes are judged against it, the diagnosis naming the establishing take.
"""

import numpy as np
from numpy.typing import NDArray

from raccord.lint.geometry import AXIS_CHECK_ID, GEOMETRY_CHECK_ID, GeometryScreenGrammarCheck
from raccord.lint.index import StoreIndex
from raccord.lint.models import Box, CheckResult
from raccord.lint.verdict import VerdictEngine, persist_verdict
from raccord.world.rules import AxisOfAction, EstablishedByFirstPass, LineBetween
from raccord.world.store import WorldStore
from tests.lint.fakes import (
    FakeDepthEstimator,
    FakeObjectDetector,
    FakePoseEstimator,
    FakeVideoReader,
)
from tests.lint.fixtures import FixtureVideo, FrameSpec, ObjectSpec
from tests.lint.worldbuild import add_character, add_location, contract_for

GRAY = (90, 90, 90)
LEFT_BOX = Box(8, 10, 20, 34)  # center x = 14 → screen-left
RIGHT_BOX = Box(44, 10, 56, 34)  # center x = 50 → screen-right


def _check() -> GeometryScreenGrammarCheck:
    return GeometryScreenGrammarCheck(
        FakeObjectDetector(), FakePoseEstimator(), FakeDepthEstimator()
    )


def _frames(video: FixtureVideo) -> list[NDArray[np.uint8]]:
    return list(FakeVideoReader().frames(video.video_bytes))


def _two_shot(
    elena: tuple[Box, str],
    marcus: tuple[Box, str],
    count: int = 12,
    depth: str | None = None,
) -> FixtureVideo:
    return FixtureVideo(
        [
            FrameSpec(
                GRAY,
                objects=(
                    ObjectSpec("elena", elena[0], facing=elena[1]),
                    ObjectSpec("marcus", marcus[0], facing=marcus[1]),
                ),
                depth=depth,
            )
            for _ in range(count)
        ]
    )


def _single(label: str, box: Box, facing: str, count: int = 12) -> FixtureVideo:
    return FixtureVideo(
        [FrameSpec(GRAY, objects=(ObjectSpec(label, box, facing=facing),)) for _ in range(count)]
    )


def _axis_result(results: tuple[CheckResult, ...]) -> CheckResult:
    (result,) = [r for r in results if r.check_id == AXIS_CHECK_ID]
    return result


def _verify_and_persist(store: WorldStore, shot_id: str, video: FixtureVideo) -> tuple[str, str]:
    """Run the geometry check alone, fuse, persist; returns (take, verdict)."""
    take_id = store.record_take(shot_id, {}, video.video_bytes)
    contract = contract_for(store, shot_id)
    results = _check().run(_frames(video), contract, StoreIndex(store))
    verdict = VerdictEngine().fuse(results, contract)
    verdict_id = persist_verdict(store, take_id, verdict)
    return take_id, verdict_id


# --- declared axis -------------------------------------------------------------


def test_declared_axis_compliant_passes(store: WorldStore) -> None:
    elena, _ = add_character(store, "Elena", "elena")
    marcus, _ = add_character(store, "Marcus", "marcus")
    rule_id = store.add_typed_rule(
        AxisOfAction(scene=4, anchor=LineBetween(entity_a=elena, entity_b=marcus))
    )
    shot_id = store.add_shot("4.1", [elena, marcus], "medium")
    video = _two_shot((LEFT_BOX, "right"), (RIGHT_BOX, "left"))
    results = _check().run(_frames(video), contract_for(store, shot_id), StoreIndex(store))
    result = _axis_result(results)
    assert result.failing_spans == ()
    assert result.score == 1.0
    assert f"axis held vs axis declared by rule {rule_id}" in result.diagnosis
    subjects = result.observations["subjects"]
    assert subjects == {
        "elena": {"side": "left", "facing": "right"},
        "marcus": {"side": "right", "facing": "left"},
    }


def test_declared_axis_crossing_flagged_with_span(store: WorldStore) -> None:
    elena, _ = add_character(store, "Elena", "elena")
    marcus, _ = add_character(store, "Marcus", "marcus")
    store.add_typed_rule(AxisOfAction(scene=4, anchor=LineBetween(entity_a=elena, entity_b=marcus)))
    shot_id = store.add_shot("4.1", [elena, marcus], "medium")
    held = _two_shot((LEFT_BOX, "right"), (RIGHT_BOX, "left"), count=10).frames
    crossed = _two_shot((RIGHT_BOX, "left"), (LEFT_BOX, "right"), count=10).frames
    video = FixtureVideo(list(held) + list(crossed))
    results = _check().run(_frames(video), contract_for(store, shot_id), StoreIndex(store))
    result = _axis_result(results)
    assert result.failing_spans == ((10, 20),)
    assert "axis crossed in 4.1 vs axis declared by rule" in result.diagnosis
    assert "from frame 10" in result.diagnosis


# --- established-by-first-pass axis (persistence) --------------------------------


def test_established_axis_freezes_on_first_pass_and_judges_later_takes(
    store: WorldStore,
) -> None:
    """Acceptance 2: the axis is frozen by the first PASSING take; later
    takes are judged against it and the diagnosis names the reference."""
    elena, _ = add_character(store, "Elena", "elena")
    marcus, _ = add_character(store, "Marcus", "marcus")
    store.add_typed_rule(AxisOfAction(scene=4, anchor=EstablishedByFirstPass()))

    shot1 = store.add_shot("4.1", [elena, marcus], "medium")
    held = _two_shot((LEFT_BOX, "right"), (RIGHT_BOX, "left"))
    take1, _ = _verify_and_persist(store, shot1, held)

    frozen = store.scene_axis(4)
    assert frozen is not None
    assert frozen["take_id"] == take1
    assert frozen["story_pos"] == "4.1"
    assert frozen["subjects"] == {
        "elena": {"side": "left", "facing": "right"},
        "marcus": {"side": "right", "facing": "left"},
    }

    shot2 = store.add_shot("4.3", [elena, marcus], "medium")
    crossed = _two_shot((RIGHT_BOX, "left"), (LEFT_BOX, "right"))
    results = _check().run(_frames(crossed), contract_for(store, shot2), StoreIndex(store))
    result = _axis_result(results)
    assert result.failing_spans == ((0, 12),)
    assert f"axis crossed in 4.3 vs axis established by take {take1} in 4.1" in result.diagnosis

    compliant = _two_shot((LEFT_BOX, "right"), (RIGHT_BOX, "left"))
    results = _check().run(_frames(compliant), contract_for(store, shot2), StoreIndex(store))
    assert _axis_result(results).failing_spans == ()


def test_unestablished_axis_is_vacuous(store: WorldStore) -> None:
    elena, _ = add_character(store, "Elena", "elena")
    store.add_typed_rule(AxisOfAction(scene=4, anchor=EstablishedByFirstPass()))
    shot_id = store.add_shot("4.1", [elena], "medium")
    video = _single("elena", LEFT_BOX, "right")
    results = _check().run(_frames(video), contract_for(store, shot_id), StoreIndex(store))
    result = _axis_result(results)
    assert result.failing_spans == ()
    assert result.score == 1.0
    assert "axis unestablished for scene 4" in result.diagnosis


def test_failing_take_does_not_establish_the_axis(store: WorldStore) -> None:
    """Only a PASSING take freezes the axis: a fused non-pass changes nothing."""
    elena, _ = add_character(store, "Elena", "elena")
    marcus, _ = add_character(store, "Marcus", "marcus")
    store.add_typed_rule(AxisOfAction(scene=4, anchor=EstablishedByFirstPass()))
    store.add_typed_rule(AxisOfAction(scene=4, anchor=LineBetween(entity_a=elena, entity_b=marcus)))
    shot_id = store.add_shot("4.1", [elena, marcus], "medium")
    # crossed vs the DECLARED rule → the fused verdict cannot be "pass"
    crossed = _two_shot((RIGHT_BOX, "left"), (LEFT_BOX, "right"))
    _verify_and_persist(store, shot_id, crossed)
    assert store.scene_axis(4) is None


def test_axis_unobservable_take_stays_unchecked(store: WorldStore) -> None:
    elena, _ = add_character(store, "Elena", "elena")
    marcus, _ = add_character(store, "Marcus", "marcus")
    store.add_typed_rule(AxisOfAction(scene=4, anchor=LineBetween(entity_a=elena, entity_b=marcus)))
    shot_id = store.add_shot("4.1", [elena], "medium")
    video = FixtureVideo([FrameSpec(GRAY) for _ in range(8)])  # cutaway: nobody on screen
    contract = contract_for(store, shot_id)
    results = _check().run(_frames(video), contract, StoreIndex(store))
    assert [r for r in results if r.check_id == AXIS_CHECK_ID] == []
    verdict = VerdictEngine().fuse(results, contract)
    assert any(item.startswith("axis_of_action:") for item in verdict.unchecked)
    assert verdict.classification == "pass"


# --- eyelines ---------------------------------------------------------------------


def test_eyeline_break_names_the_sibling_take(store: WorldStore) -> None:
    elena, _ = add_character(store, "Elena", "elena")
    marcus, _ = add_character(store, "Marcus", "marcus")
    store.add_typed_rule(AxisOfAction(scene=4, anchor=LineBetween(entity_a=elena, entity_b=marcus)))
    shot1 = store.add_shot("4.1", [marcus], "close")
    take1, _ = _verify_and_persist(store, shot1, _single("marcus", RIGHT_BOX, "left"))

    shot2 = store.add_shot("4.2", [elena], "close")
    video = _single("elena", LEFT_BOX, "left")  # both singles face left: eyeline breaks
    results = _check().run(_frames(video), contract_for(store, shot2), StoreIndex(store))
    result = _axis_result(results)
    assert result.failing_spans == ((0, 12),)
    assert f"eyeline breaks vs take {take1} in 4.1 (marcus also faces left)" in result.diagnosis


# --- gross layout -------------------------------------------------------------------


def test_layout_first_take_records_then_divergence_flags(store: WorldStore) -> None:
    elena, _ = add_character(store, "Elena", "elena")
    alley, alley_state = add_location(store, "Alley", GRAY)

    shot1 = store.add_shot("4.1", [elena, alley], "wide")
    video1 = FixtureVideo([FrameSpec(GRAY, depth="alley-a") for _ in range(12)])
    take1, _ = _verify_and_persist(store, shot1, video1)

    shot2 = store.add_shot("4.2", [elena, alley], "wide")
    contract2 = contract_for(store, shot2)
    index = StoreIndex(store)

    diverged = FixtureVideo([FrameSpec(GRAY, depth="somewhere-else") for _ in range(12)])
    results = _check().run(_frames(diverged), contract2, index)
    (layout,) = [r for r in results if r.check_id == GEOMETRY_CHECK_ID]
    assert layout.subject_id == f"{alley}/{alley_state}"
    assert layout.failing_spans == ((0, 12),)
    assert "layout differs from 1 sibling passing take(s) of Alley@default" in layout.diagnosis
    assert f"vs take {take1} in 4.1" in layout.diagnosis

    matching = FixtureVideo([FrameSpec(GRAY, depth="alley-a") for _ in range(12)])
    results = _check().run(_frames(matching), contract2, index)
    (layout,) = [r for r in results if r.check_id == GEOMETRY_CHECK_ID]
    assert layout.failing_spans == ()
    assert "layout consistent with 1 sibling passing take(s)" in layout.diagnosis


def test_layout_without_depth_signal_stays_unchecked(store: WorldStore) -> None:
    alley, _ = add_location(store, "Alley", GRAY)
    shot_id = store.add_shot("4.1", [alley], "wide")
    video = FixtureVideo([FrameSpec(GRAY) for _ in range(8)])  # no depth marker anywhere
    results = _check().run(_frames(video), contract_for(store, shot_id), StoreIndex(store))
    assert [r for r in results if r.check_id == GEOMETRY_CHECK_ID] == []


def test_first_layout_take_passes_vacuously(store: WorldStore) -> None:
    alley, _ = add_location(store, "Alley", GRAY)
    shot_id = store.add_shot("4.1", [alley], "wide")
    video = FixtureVideo([FrameSpec(GRAY, depth="alley-a") for _ in range(8)])
    results = _check().run(_frames(video), contract_for(store, shot_id), StoreIndex(store))
    (layout,) = [r for r in results if r.check_id == GEOMETRY_CHECK_ID]
    assert layout.failing_spans == ()
    assert layout.score == 1.0
    assert "layout recorded" in layout.diagnosis
    assert isinstance(layout.observations["layout"], list)
