"""L5 take actions: accept and override, shared by the CLI and the UI (M9).

Acceptance is an explicit human decision recorded against a take's LATEST
verdict; it feeds M5 threshold calibration. Both the ``raccord take`` CLI
commands and the daemon's POST endpoints call these functions — one code
path, so the calibration fold sees identical events whichever surface the
human used.
"""

from raccord.core.errors import RaccordError
from raccord.world.store import VerdictRecord, WorldStore


def latest_verdict_for_take(store: WorldStore, take_id: str) -> VerdictRecord:
    """The take's latest verdict — the one human feedback judges.

    Raises:
        NotFoundError: If the take does not exist.
        RaccordError: If the take has no verdict yet.
    """
    verdicts = store.verdicts_for_take(take_id)
    if not verdicts:
        raise RaccordError(f"take {take_id!r} has no verdict yet; run 'raccord render' first")
    return verdicts[-1]


def accept_take(store: WorldStore, take_id: str, note: str = "") -> VerdictRecord:
    """Record explicit human acceptance of a take (M5 calibration data).

    Returns the verdict the acceptance was recorded against.

    Raises:
        NotFoundError: If the take does not exist.
        RaccordError: If the take has no verdict yet.
    """
    verdict = latest_verdict_for_take(store, take_id)
    store.record_verdict_feedback(verdict.verdict_id, "accept", note)
    return verdict


def override_take(store: WorldStore, take_id: str, reason: str) -> VerdictRecord:
    """Accept a take DESPITE its verdict (the L5 override-to-accept path).

    Returns the verdict that was overridden.

    Raises:
        NotFoundError: If the take does not exist.
        RaccordError: If the take has no verdict yet.
    """
    verdict = latest_verdict_for_take(store, take_id)
    store.record_verdict_feedback(verdict.verdict_id, "accept", f"override: {reason}")
    return verdict
