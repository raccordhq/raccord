"""Persistent job queue: durable state, dependency gating, cascade failure."""

from pathlib import Path

import pytest

from raccord.core.errors import NotFoundError, RaccordError
from raccord.orchestrate.queue import JobQueue
from raccord.world.store import WorldStore
from tests.world.fakes import character_descriptor


@pytest.fixture()
def shot_id(store: WorldStore) -> str:
    entity = store.create_entity("Elena", character_descriptor())
    return store.add_shot("1.1", [entity], "close")


def test_enqueue_round_trips_and_is_durable(
    store: WorldStore, shot_id: str, tmp_project: Path
) -> None:
    with JobQueue(tmp_project) as queue:
        generate = queue.enqueue("generate", shot_id, attempt=1, payload={"hardening": None})
        verify = queue.enqueue("verify", shot_id, attempt=1, depends_on=[generate])
        job = queue.job(verify)
        assert job.kind == "verify"
        assert job.shot_id == shot_id
        assert job.attempt == 1
        assert job.state == "queued"
        assert job.depends_on == (generate,)
    with JobQueue(tmp_project) as reopened:  # durable across connections
        assert reopened.job(generate).state == "queued"
        assert reopened.job(verify).depends_on == (generate,)


def test_runnable_gates_on_dependencies_and_filters_by_kind(
    store: WorldStore, shot_id: str, tmp_project: Path
) -> None:
    with JobQueue(tmp_project) as queue:
        generate = queue.enqueue("generate", shot_id, attempt=1)
        verify = queue.enqueue("verify", shot_id, attempt=1, depends_on=[generate])
        assert [j.job_id for j in queue.runnable()] == [generate]
        assert queue.runnable(kind="verify") == ()

        queue.mark_running(generate)
        assert queue.runnable() == ()  # running is not queued
        queue.mark_done(generate, gpu_seconds=30.0)
        assert [j.job_id for j in queue.runnable(kind="verify")] == [verify]


def test_repair_jobs_enqueue_and_gate_like_any_kind(
    store: WorldStore, shot_id: str, tmp_project: Path
) -> None:
    """M7: 'repair' is a first-class job kind in the durable queue."""
    with JobQueue(tmp_project) as queue:
        verify = queue.enqueue("verify", shot_id, attempt=1)
        repair = queue.enqueue(
            "repair", shot_id, attempt=1, depends_on=[verify], payload={"kind": "identity"}
        )
        job = queue.job(repair)
        assert job.kind == "repair"
        assert job.payload == {"kind": "identity"}
        assert queue.runnable(kind="repair") == ()  # gated on the verify
        queue.mark_running(verify)
        queue.mark_done(verify)
        assert [j.job_id for j in queue.runnable(kind="repair")] == [repair]


def test_state_transitions_are_enforced(store: WorldStore, shot_id: str, tmp_project: Path) -> None:
    with JobQueue(tmp_project) as queue:
        job_id = queue.enqueue("generate", shot_id, attempt=1)
        with pytest.raises(RaccordError, match="queued"):
            queue.mark_done(job_id)  # must run first
        queue.mark_running(job_id)
        with pytest.raises(RaccordError, match="running"):
            queue.mark_running(job_id)
        queue.mark_done(job_id)
        with pytest.raises(RaccordError, match="done"):
            queue.mark_failed(job_id, "too late")
        with pytest.raises(NotFoundError):
            queue.job("missing")


def test_enqueue_validates_shot_and_dependencies(
    store: WorldStore, shot_id: str, tmp_project: Path
) -> None:
    with JobQueue(tmp_project) as queue:
        with pytest.raises(NotFoundError):
            queue.enqueue("generate", "missing-shot", attempt=1)
        with pytest.raises(NotFoundError):
            queue.enqueue("verify", shot_id, attempt=1, depends_on=["missing-job"])


def test_cascade_failure_reaches_transitive_dependents(
    store: WorldStore, shot_id: str, tmp_project: Path
) -> None:
    with JobQueue(tmp_project) as queue:
        generate = queue.enqueue("generate", shot_id, attempt=1)
        verify = queue.enqueue("verify", shot_id, attempt=1, depends_on=[generate])
        child = queue.enqueue("generate", shot_id, attempt=1, depends_on=[verify])
        queue.mark_running(generate)
        queue.mark_failed(generate, "backend exploded")

        failed = queue.cascade_failures()
        assert set(failed) == {verify, child}
        assert queue.job(verify).state == "failed"
        assert "depends on failed job" in queue.job(child).outcome
        assert queue.runnable() == ()


def test_done_jobs_record_take_and_gpu_seconds(
    store: WorldStore, shot_id: str, tmp_project: Path
) -> None:
    take_id = store.record_take(shot_id, {"seed": 1}, b"video")
    with JobQueue(tmp_project) as queue:
        first = queue.enqueue("generate", shot_id, attempt=1)
        queue.mark_running(first)
        queue.mark_done(first, take_id=take_id, gpu_seconds=45.0)
        second = queue.enqueue("generate", shot_id, attempt=2)
        queue.mark_running(second)
        queue.mark_done(second, gpu_seconds=15.0)

        assert queue.job(first).take_id == take_id
        assert queue.shot_gpu_seconds(shot_id) == 60.0
        assert queue.shot_gpu_seconds("other") == 0.0
