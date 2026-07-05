"""Pass 3: framing-aware reference selection (acceptance 2)."""

import pytest

from raccord.compile.defaults import load_family_defaults
from raccord.compile.models import CapabilityProfile, ResolvedEntity
from raccord.compile.references import select_references
from tests.compile.fakes import entity_snapshot, ref_hash, resolved
from tests.world.fakes import character_descriptor

ALL_ROLES = [
    ("front", ref_hash("front")),
    ("three_quarter", ref_hash("three_quarter")),
    ("profile", ref_hash("profile")),
    ("full_body", ref_hash("full_body")),
    ("detail", ref_hash("detail")),
    ("front", ref_hash("front-2")),
    ("detail", ref_hash("detail-2")),
]


def _profile(budget: int) -> CapabilityProfile:
    defaults = load_family_defaults("wan2.x")
    return defaults.capabilities.model_copy(update={"reference_budget": budget})


def _elena() -> ResolvedEntity:
    return resolved(
        entity_snapshot(
            "e1",
            "Elena",
            character_descriptor(),
            refs=[(sha, role) for role, sha in ALL_ROLES],
        )
    )


@pytest.mark.parametrize("budget", [1, 2, 3, 4, 5, 6])
def test_budget_respected(budget: int) -> None:
    picked = select_references([_elena()], "close", _profile(budget))
    assert len(picked) == min(budget, len(ALL_ROLES))


def test_close_framing_prefers_front_then_detail() -> None:
    picked = select_references([_elena()], "close", _profile(4))
    fronts = sorted([ref_hash("front"), ref_hash("front-2")])
    details = sorted([ref_hash("detail"), ref_hash("detail-2")])
    assert [ref.sha256 for ref in picked] == fronts + details


def test_wide_framing_prefers_full_body() -> None:
    picked = select_references([_elena()], "wide", _profile(1))
    assert picked[0].sha256 == ref_hash("full_body")


def test_ties_break_on_ascending_blob_hash() -> None:
    picked = select_references([_elena()], "close", _profile(2))
    assert [ref.sha256 for ref in picked] == sorted([ref_hash("front"), ref_hash("front-2")])


def test_duplicate_blobs_appear_once() -> None:
    shared = ref_hash("shared")
    a = resolved(entity_snapshot("e1", "A", character_descriptor(), refs=[(shared, "front")]))
    b = resolved(entity_snapshot("e2", "B", character_descriptor(), refs=[(shared, "detail")]))
    picked = select_references([a, b], "close", _profile(6))
    assert [ref.sha256 for ref in picked] == [shared]
