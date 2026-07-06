"""VerdictEngine: fuse check results against the contract; persist verdicts.

Classification rules (thresholds come from the contract's obligations):

- ``fail``: some obligation fails and the fault is not repairable.
- ``repairable``: EVERY failing obligation is ladder-addressable (identity,
  color, appearance, prop presence/custody — the faults the escalation
  ladder can act on) AND its failing spans are localized (below
  ``max_repairable_fraction`` of the clip). Failing on score alone, with no
  localizable span, is never repairable.
- ``pass_with_warnings``: nothing fails, but some curve dips below its
  threshold for fewer consecutive frames than a span requires (wobble).
- ``pass``: everything verified within thresholds.

Obligations no supplied check serves are surfaced as ``unchecked`` — they
never silently pass, and never fail either. A verdict classifies; marking a
take *accepted* stays an explicit human action (CLI in M4), recorded via
``WorldStore.record_verdict_feedback`` (the M5 calibration data).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from pydantic import JsonValue

from raccord.core.errors import RaccordError
from raccord.lint.curves import dips_below
from raccord.lint.geometry import AXIS_CHECK_ID
from raccord.lint.index import COLOR_SUMMARY_KEY
from raccord.lint.models import (
    CheckResult,
    ContractView,
    ObligationView,
    Verdict,
    subject_label,
)
from raccord.world.store import VerdictClassification, WorldStore

DEFAULT_MAX_REPAIRABLE_FRACTION = 0.25

LADDER_ADDRESSABLE = frozenset({"identity", "color", "appearance", "prop_presence", "prop_custody"})
"""Fault kinds the escalation ladder has a targeted repair for.

Custody faults re-seed but never drive a hardening hint (their subject is a
scene, not an entity state); style locks stay non-addressable — a wobbling
look is not a localized fault the ladder can act on.
"""


@dataclass(frozen=True, slots=True)
class VerdictConfig:
    """Fusion knobs; per-project calibration from feedback history is M5."""

    max_repairable_fraction: float = DEFAULT_MAX_REPAIRABLE_FRACTION
    ladder_addressable: frozenset[str] = LADDER_ADDRESSABLE


class VerdictEngine:
    """Fuses per-check score curves into one classified verdict."""

    def __init__(self, config: VerdictConfig | None = None) -> None:
        """Use shipped defaults unless a config is given."""
        self._config = config if config is not None else VerdictConfig()

    def fuse(self, check_results: Sequence[CheckResult], contract: ContractView) -> Verdict:
        """Judge a take: match results to obligations, classify, diagnose.

        Raises:
            RaccordError: If two results claim the same obligation — a
                mis-wired check suite must not silently shadow itself.
        """
        by_key: dict[tuple[str, str], CheckResult] = {}
        for result in check_results:
            key = (result.check_id, result.subject_id)
            if key in by_key:
                raise RaccordError(
                    f"duplicate check result for {result.check_id}:{result.subject_id}"
                )
            by_key[key] = result

        failing: list[tuple[ObligationView, CheckResult]] = []
        warnings: list[ObligationView] = []
        unchecked: list[str] = []
        for obligation in contract.obligations:
            matched = by_key.get((obligation.check_id, obligation.subject_id))
            if matched is None:
                unchecked.append(f"{obligation.check_id}:{obligation.subject_id}")
            elif matched.failing_spans or matched.score < obligation.threshold:
                failing.append((obligation, matched))
            elif dips_below(matched.per_frame, obligation.threshold):
                warnings.append(obligation)

        return Verdict(
            classification=self._classify(failing, warnings),
            per_check=tuple(check_results),
            unchecked=tuple(unchecked),
            diagnosis=self._diagnose(failing, warnings, unchecked),
        )

    def _classify(
        self,
        failing: Sequence[tuple[ObligationView, CheckResult]],
        warnings: Sequence[ObligationView],
    ) -> VerdictClassification:
        if failing:
            if all(self._repairable(obligation, result) for obligation, result in failing):
                return "repairable"
            return "fail"
        if warnings:
            return "pass_with_warnings"
        return "pass"

    def _repairable(self, obligation: ObligationView, result: CheckResult) -> bool:
        if obligation.check_id not in self._config.ladder_addressable:
            return False
        if not result.failing_spans:
            return False
        total = int(result.per_frame.shape[0])
        if total == 0:
            return False
        span_frames = sum(end - start for start, end in result.failing_spans)
        return span_frames / total < self._config.max_repairable_fraction

    def _diagnose(
        self,
        failing: Sequence[tuple[ObligationView, CheckResult]],
        warnings: Sequence[ObligationView],
        unchecked: Sequence[str],
    ) -> str:
        lines = [result.diagnosis for _, result in failing]
        lines.extend(f"wobble below threshold for {subject_label(ob)}" for ob in warnings)
        if unchecked:
            lines.append("unchecked: " + ", ".join(unchecked))
        if not lines:
            return "all obligations verified within thresholds"
        return "; ".join(lines)


def persist_verdict(store: WorldStore, take_id: str, verdict: Verdict) -> str:
    """Store a verdict; returns the verdict id.

    The scores payload is lossless where it matters downstream: per-check
    curves (``NaN`` → ``null``), spans, evidence blob refs, the unchecked
    list, per-check ``observations`` (M6 geometry payloads sibling takes
    read back), and — when the color check ran — the take's mean color
    features under ``COLOR_SUMMARY_KEY``, which sibling takes' color checks
    read back as running scene statistics.

    A ``pass`` verdict whose axis check observed an
    established-by-first-pass scene freezes that scene's axis (write-once
    on the scene row): this take IS the scene's first passing take.
    """
    checks: list[JsonValue] = []
    for result in verdict.per_check:
        entry: dict[str, JsonValue] = {
            "check_id": result.check_id,
            "subject_id": result.subject_id,
            "score": result.score,
            "curve": [None if math.isnan(value) else value for value in result.per_frame.tolist()],
            "failing_spans": [[start, end] for start, end in result.failing_spans],
            "diagnosis": result.diagnosis,
            "evidence": {
                str(frame_idx): ref.sha256 for frame_idx, ref in sorted(result.evidence.items())
            },
        }
        if result.observations:
            entry["observations"] = result.observations
        checks.append(entry)
    scores: dict[str, JsonValue] = {"checks": checks, "unchecked": list(verdict.unchecked)}
    summaries = [result.summary for result in verdict.per_check if result.summary is not None]
    if summaries:
        scores[COLOR_SUMMARY_KEY] = [float(value) for value in np.stack(summaries).mean(axis=0)]
    verdict_id = store.record_verdict(take_id, verdict.classification, scores, verdict.diagnosis)
    if verdict.classification == "pass":
        _freeze_established_axis(store, take_id, verdict)
    return verdict_id


def _freeze_established_axis(store: WorldStore, take_id: str, verdict: Verdict) -> None:
    """Write-once scene-axis establishment from the first passing take (M6)."""
    candidates = [
        result
        for result in verdict.per_check
        if result.check_id == AXIS_CHECK_ID
        and result.observations.get("mode") == "established_by_first_pass"
        and result.observations.get("subjects")
    ]
    if not candidates:
        return
    shot = store.shot(store.take(take_id).shot_id)
    for result in candidates:
        store.establish_scene_axis(
            shot.story_pos.scene,
            {
                "take_id": take_id,
                "story_pos": str(shot.story_pos),
                "subjects": result.observations["subjects"],
            },
        )
