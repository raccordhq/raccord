"""Dashboard read models shared by the static report and the UI (M9).

Everything here is a pure read over the store: the shots × latest-verdict
rollup (worst-first), and per-character identity drift trends across story
order. GPU minutes come from take manifests (recorded by the orchestrator),
so no view of the job queue is needed.
"""

from dataclasses import dataclass

from raccord.core.storypos import StoryPos
from raccord.world.store import TakeRecord, VerdictRecord, WorldStore

_RANK = {"fail": 0, "repairable": 1, "pass_with_warnings": 2, "pass": 3}
_UNRENDERED_RANK = 4

IDENTITY_CHECK_ID = "identity"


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


@dataclass(frozen=True, slots=True)
class DriftTrend:
    """One character's identity scores across story order (dashboard trend)."""

    entity_id: str
    name: str
    points: tuple[tuple[StoryPos, float], ...]


def latest_verdict(store: WorldStore, takes: tuple[TakeRecord, ...]) -> VerdictRecord | None:
    """The latest verdict of the latest verdict-carrying take, if any."""
    latest = None
    for take in takes:
        verdicts = store.verdicts_for_take(take.take_id)
        if verdicts:
            latest = verdicts[-1]
    return latest


def shot_row(
    shot_id: str,
    story_pos: str,
    takes: tuple[TakeRecord, ...],
    verdict: VerdictRecord | None,
) -> ShotRow:
    """Roll one shot's takes and latest verdict into a dashboard row."""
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


def shot_rows(store: WorldStore, worst_first: bool = True) -> tuple[ShotRow, ...]:
    """Every shot's dashboard row, worst-first (or story order)."""
    rows = []
    for shot in store.list_shots():
        takes = store.takes_for_shot(shot.shot_id)
        verdict = latest_verdict(store, takes)
        rows.append(shot_row(shot.shot_id, str(shot.story_pos), takes, verdict))
    if worst_first:
        rows.sort(key=lambda r: (r.rank, r.story_pos, r.shot_id))
    return tuple(rows)


def drift_trends(store: WorldStore) -> tuple[DriftTrend, ...]:
    """Per-character identity-score trend across story order.

    For every character entity, walks the shots in story order and collects
    the identity score of each shot's latest verdict for any subject of
    that character (any state — states switch across the story, the
    character's identity is the through-line). Shots without a verdict or
    without an identity check for the character contribute no point.
    """
    snapshot = store.world().at("0.0")
    characters = [e for e in snapshot.entities if e.kind == "character"]
    points: dict[str, list[tuple[StoryPos, float]]] = {e.entity_id: [] for e in characters}
    for shot in store.list_shots():
        verdict = latest_verdict(store, store.takes_for_shot(shot.shot_id))
        if verdict is None:
            continue
        checks = verdict.scores.get("checks")
        if not isinstance(checks, list):
            continue
        for check in checks:
            if not isinstance(check, dict) or check.get("check_id") != IDENTITY_CHECK_ID:
                continue
            subject = check.get("subject_id")
            score = check.get("score")
            if not isinstance(subject, str) or not isinstance(score, int | float):
                continue
            entity_id = subject.partition("/")[0]
            if entity_id in points:
                points[entity_id].append((shot.story_pos, float(score)))
    return tuple(
        DriftTrend(entity_id=e.entity_id, name=e.name, points=tuple(points[e.entity_id]))
        for e in characters
    )
