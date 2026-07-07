"""Human-triggered orchestrate actions (M9): the UI's write surface.

The daemon's POST endpoints reduce to these functions plus
:meth:`Orchestrator.plan_shots`; keeping them here (not in the UI layer)
means the eligibility rules stay next to the ladder logic they mirror, and
the UI's facade stays a thin pass-through.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import JsonValue

from raccord.compile.contract import build_contract
from raccord.compile.defaults import load_family_defaults
from raccord.core.errors import RaccordError
from raccord.lint.verdict import verdict_from_record
from raccord.orchestrate.ladder import RepairPolicy, repair_plan
from raccord.orchestrate.ports import Repairer
from raccord.orchestrate.queue import JobQueue
from raccord.world.store import TakeRecord, VerdictRecord, WorldStore
from raccord.world.view import WorldSnapshot, WorldVersion


@dataclass(frozen=True, slots=True)
class RepairRequest:
    """One enqueued human-triggered repair: its jobs and fault kind."""

    repair_job_id: str
    verify_job_id: str
    kind: str


def manifest_thresholds(take: TakeRecord) -> dict[str, float] | None:
    """The thresholds snapshot stamped at render time, if the take has one.

    Pre-M5 takes carry none; verification then falls back to family
    defaults.
    """
    raw = take.manifest.get("thresholds")
    if not isinstance(raw, dict):
        return None
    return {
        key: float(value)
        for key, value in raw.items()
        if isinstance(key, str) and isinstance(value, int | float)
    }


def snapshot_for_take(store: WorldStore, take: TakeRecord) -> WorldSnapshot:
    """Resolve the world exactly as the take saw it (two clocks, I4).

    Raises:
        RaccordError: If the take's manifest carries no world version.
    """
    shot = store.shot(take.shot_id)
    stored = take.manifest.get("world_version")
    if not isinstance(stored, dict):
        raise RaccordError(f"take {take.take_id!r} has no world_version in its manifest")
    version = WorldVersion(
        event_count=int(stored["event_count"]),  # type: ignore[arg-type]
        log_hash=str(stored["log_hash"]),
    )
    return store.world().at(shot.story_pos, version)


def latest_check_verdict(store: WorldStore, take_id: str) -> VerdictRecord:
    """The take's latest verdict that carries per-check scores.

    Budget-exhaustion appends a synthetic ``fail`` verdict with no checks
    (M4); repair planning needs the linter's judgement underneath it.

    Raises:
        NotFoundError: If the take does not exist.
        RaccordError: If no verdict carries checks.
    """
    for record in reversed(store.verdicts_for_take(take_id)):
        if isinstance(record.scores.get("checks"), list):
            return record
    raise RaccordError(f"take {take_id!r} has no linter verdict to plan a repair from")


def enqueue_repair_for_take(
    store: WorldStore,
    queue: JobQueue,
    take_id: str,
    *,
    policy: RepairPolicy,
    repairers: Sequence[Repairer],
    family: str,
) -> RepairRequest:
    """Enqueue a ladder-4 repair (+ re-verify) for a stored take, if eligible.

    Mirrors the scheduler's step-4 gates: the take's latest linter verdict
    must classify ``repairable``, a registered repairer must cover the
    fault kind, the failing spans must stay under the policy's localization
    gate, at most one repair of a kind runs per attempt, and the repairer
    itself must agree (``can_repair`` over the recompiled contract).

    Raises:
        NotFoundError: If the take does not exist.
        RaccordError: If any eligibility gate refuses (message says which).
    """
    take = store.take(take_id)
    record = latest_check_verdict(store, take_id)
    if record.classification != "repairable":
        raise RaccordError(
            f"take {take_id!r} classified {record.classification!r}; "
            "only repairable faults have a targeted repair"
        )
    verdict = verdict_from_record(record)
    by_kind = {repairer.kind: repairer for repairer in repairers}
    plan = repair_plan(verdict, policy, registered=frozenset(by_kind))
    if plan is None:
        registered = ", ".join(sorted(by_kind)) or "none"
        raise RaccordError(
            f"take {take_id!r} is not repair-eligible: no fault kind with a registered "
            f"repairer ({registered}) has spans under the {policy.max_repair_fraction:.0%} "
            "localization gate"
        )
    raw_attempt = take.manifest.get("attempt")
    attempt = raw_attempt if isinstance(raw_attempt, int) else 1
    for existing in queue.jobs_for_shot(take.shot_id):
        if (
            existing.kind == "repair"
            and existing.attempt == attempt
            and existing.payload.get("kind") == plan.kind
        ):
            raise RaccordError(
                f"a {plan.kind} repair was already enqueued for attempt {attempt} "
                f"of shot {take.shot_id!r}; a repair that did not fix the fault must not loop"
            )
    snapshot = snapshot_for_take(store, take)
    shot = store.shot(take.shot_id)
    contract = build_contract(
        shot, snapshot, load_family_defaults(family), thresholds=manifest_thresholds(take)
    )
    if not by_kind[plan.kind].can_repair(verdict, contract):
        raise RaccordError(
            f"the {plan.kind} repairer refused take {take_id!r} (no intact donor material)"
        )
    payload: dict[str, JsonValue] = {
        "take_id": take_id,
        "kind": plan.kind,
        "spans": [[start, end] for start, end in plan.spans],
        "subjects": list(plan.subjects),
    }
    repair_job = queue.enqueue("repair", take.shot_id, attempt=attempt, payload=payload)
    verify_job = queue.enqueue("verify", take.shot_id, attempt=attempt, depends_on=[repair_job])
    return RepairRequest(repair_job_id=repair_job, verify_job_id=verify_job, kind=plan.kind)
