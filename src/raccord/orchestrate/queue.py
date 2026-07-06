"""SQLite-backed persistent job queue (L3).

Jobs live in the project's ``world.db`` (schema v4, kinds widened in v6) so
a crash-interrupted batch resumes from durable state. The queue is deliberately dumb — state
transitions and dependency bookkeeping only; scheduling policy (phases,
ladder, budgets) lives in :mod:`raccord.orchestrate.scheduler`.
"""

import json
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Literal

from pydantic import JsonValue

from raccord.core.errors import NotFoundError, RaccordError
from raccord.core.hashing import canonical_json
from raccord.core.ids import new_ulid
from raccord.world.db import open_db

JobKind = Literal["generate", "verify", "repair"]
JobState = Literal["queued", "running", "done", "failed"]

JOB_KINDS: tuple[JobKind, ...] = ("generate", "verify", "repair")


@dataclass(frozen=True, slots=True)
class JobRecord:
    """One job as stored, with its dependency edges."""

    job_id: str
    kind: JobKind
    shot_id: str
    attempt: int
    state: JobState
    payload: dict[str, JsonValue]
    take_id: str | None
    gpu_seconds: float
    outcome: str
    depends_on: tuple[str, ...]


class JobQueue:
    """Durable generate/verify job queue over the project database.

    Args:
        project_root: Project directory (the store's ``.raccord`` root).
        id_factory: Row-id factory (tests/replays only); defaults to ULIDs.
    """

    def __init__(self, project_root: Path, *, id_factory: Callable[[], str] | None = None) -> None:
        self._conn = open_db(Path(project_root) / ".raccord" / "world.db")
        self._new_id = id_factory if id_factory is not None else new_ulid

    def close(self) -> None:
        """Close the underlying database connection."""
        self._conn.close()

    def __enter__(self) -> "JobQueue":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # -- writes ---------------------------------------------------------------

    def enqueue(
        self,
        kind: JobKind,
        shot_id: str,
        attempt: int,
        depends_on: Sequence[str] = (),
        payload: Mapping[str, JsonValue] | None = None,
    ) -> str:
        """Add a queued job; returns its id.

        Raises:
            NotFoundError: If the shot or any dependency does not exist.
            RaccordError: If ``kind`` is unknown.
        """
        if kind not in JOB_KINDS:
            raise RaccordError(f"unknown job kind {kind!r}; expected one of {list(JOB_KINDS)}")
        for dep in depends_on:
            self.job(dep)  # NotFoundError with the offending id
        job_id = self._new_id()
        payload_json = canonical_json(dict(payload) if payload else {}).decode("utf-8")
        try:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO jobs (id, kind, shot_id, attempt, state, payload) "
                    "VALUES (?, ?, ?, ?, 'queued', ?)",
                    (job_id, kind, shot_id, attempt, payload_json),
                )
                for dep in depends_on:
                    self._conn.execute(
                        "INSERT INTO job_deps (job_id, depends_on) VALUES (?, ?)", (job_id, dep)
                    )
        except sqlite3.IntegrityError as exc:
            raise NotFoundError(f"shot {shot_id!r}") from exc
        return job_id

    def mark_running(self, job_id: str) -> None:
        """queued → running.

        Raises:
            NotFoundError: If the job does not exist.
            RaccordError: If the job is not queued.
        """
        self._transition(job_id, from_states=("queued",), to_state="running")

    def mark_done(
        self,
        job_id: str,
        take_id: str | None = None,
        gpu_seconds: float = 0.0,
        outcome: str = "",
    ) -> None:
        """running → done, recording the produced take, GPU cost, and outcome.

        Raises:
            NotFoundError: If the job does not exist.
            RaccordError: If the job is not running.
        """
        self._transition(
            job_id,
            from_states=("running",),
            to_state="done",
            take_id=take_id,
            gpu_seconds=gpu_seconds,
            outcome=outcome or None,
        )

    def mark_failed(self, job_id: str, outcome: str) -> None:
        """queued/running → failed, with a reason.

        Raises:
            NotFoundError: If the job does not exist.
            RaccordError: If the job already reached a terminal state.
        """
        self._transition(
            job_id, from_states=("queued", "running"), to_state="failed", outcome=outcome
        )

    def repoint_dependencies(self, from_job: str, to_job: str) -> int:
        """Re-point queued jobs' dependency edges from one job to another.

        Used by the escalation ladder: when a verify job escalates into a
        retry, downstream jobs gated on the old verify must wait for the
        retry's verify instead — otherwise a chained child would run
        against a parent that has no passing take yet. Only queued
        dependents move; returns how many edges changed.

        Raises:
            NotFoundError: If either job does not exist.
        """
        self.job(from_job)
        self.job(to_job)
        with self._conn:
            cursor = self._conn.execute(
                "UPDATE job_deps SET depends_on = ? WHERE depends_on = ? AND job_id IN "
                "(SELECT id FROM jobs WHERE state = 'queued')",
                (to_job, from_job),
            )
        return int(cursor.rowcount)

    def requeue_running(self) -> tuple[str, ...]:
        """Return crash-stranded ``running`` jobs to the queue.

        A crash (or an in-flight exception) can leave jobs ``running`` in
        the durable database; nothing else ever moves them, so batches
        would wedge forever. Called at ``run_batch`` start — generation is
        deterministic, so re-running an interrupted job is safe.
        """
        rows = self._conn.execute(
            "SELECT id FROM jobs WHERE state = 'running' ORDER BY rowid"
        ).fetchall()
        requeued = tuple(row["id"] for row in rows)
        for job_id in requeued:
            self._transition(job_id, from_states=("running",), to_state="queued")
        return requeued

    def cascade_failures(self) -> tuple[str, ...]:
        """Fail every queued job depending (transitively) on a failed job.

        Returns the ids failed by this call, in deterministic order. The
        ladder never retries these silently — they surface in reports.
        """
        failed: list[str] = []
        while True:
            rows = self._conn.execute(
                "SELECT DISTINCT j.id, d.depends_on FROM jobs j "
                "JOIN job_deps d ON d.job_id = j.id "
                "JOIN jobs blocker ON blocker.id = d.depends_on "
                "WHERE j.state = 'queued' AND blocker.state = 'failed' "
                "ORDER BY j.rowid"
            ).fetchall()
            if not rows:
                return tuple(failed)
            seen: set[str] = set()
            for row in rows:
                if row["id"] in seen:
                    continue
                seen.add(row["id"])
                self.mark_failed(row["id"], f"depends on failed job {row['depends_on']}")
                failed.append(row["id"])

    # -- reads ----------------------------------------------------------------

    def job(self, job_id: str) -> JobRecord:
        """Load a job with its dependency edges.

        Raises:
            NotFoundError: If the job does not exist.
        """
        row = self._conn.execute(
            "SELECT id, kind, shot_id, attempt, state, payload, take_id, gpu_seconds, outcome "
            "FROM jobs WHERE id = ?",
            (job_id,),
        ).fetchone()
        if row is None:
            raise NotFoundError(f"job {job_id!r}")
        deps = self._conn.execute(
            "SELECT depends_on FROM job_deps WHERE job_id = ? ORDER BY rowid", (job_id,)
        ).fetchall()
        return _record(row, tuple(dep["depends_on"] for dep in deps))

    def runnable(
        self, kind: JobKind | None = None, limit: int | None = None
    ) -> tuple[JobRecord, ...]:
        """Queued jobs whose every dependency is done, in insertion order."""
        rows = self._conn.execute(
            "SELECT j.id FROM jobs j WHERE j.state = 'queued' AND NOT EXISTS ("
            "  SELECT 1 FROM job_deps d JOIN jobs dep ON dep.id = d.depends_on"
            "  WHERE d.job_id = j.id AND dep.state != 'done'"
            ") ORDER BY j.rowid",
        ).fetchall()
        jobs = [self.job(row["id"]) for row in rows]
        if kind is not None:
            jobs = [job for job in jobs if job.kind == kind]
        if limit is not None:
            jobs = jobs[:limit]
        return tuple(jobs)

    def jobs_for_shot(self, shot_id: str) -> tuple[JobRecord, ...]:
        """All jobs of a shot, in insertion order."""
        rows = self._conn.execute(
            "SELECT id FROM jobs WHERE shot_id = ? ORDER BY rowid", (shot_id,)
        ).fetchall()
        return tuple(self.job(row["id"]) for row in rows)

    def shot_gpu_seconds(self, shot_id: str) -> float:
        """Accumulated GPU seconds across a shot's jobs (budget input)."""
        row = self._conn.execute(
            "SELECT COALESCE(SUM(gpu_seconds), 0) AS total FROM jobs WHERE shot_id = ?",
            (shot_id,),
        ).fetchone()
        return float(row["total"])

    def pending(self) -> int:
        """Number of jobs not yet in a terminal state."""
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM jobs WHERE state IN ('queued', 'running')"
        ).fetchone()
        return int(row["n"])

    # -- internals --------------------------------------------------------------

    def _transition(
        self,
        job_id: str,
        from_states: tuple[str, ...],
        to_state: JobState,
        take_id: str | None = None,
        gpu_seconds: float | None = None,
        outcome: str | None = None,
    ) -> None:
        current = self.job(job_id)
        if current.state not in from_states:
            raise RaccordError(
                f"job {job_id!r} is {current.state}; "
                f"cannot move to {to_state} (needs {' or '.join(from_states)})"
            )
        sets = ["state = ?"]
        params: list[object] = [to_state]
        if take_id is not None:
            sets.append("take_id = ?")
            params.append(take_id)
        if gpu_seconds is not None:
            sets.append("gpu_seconds = ?")
            params.append(gpu_seconds)
        if outcome is not None:
            sets.append("outcome = ?")
            params.append(outcome)
        params.append(job_id)
        with self._conn:
            self._conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", params)


def _record(row: sqlite3.Row, depends_on: tuple[str, ...]) -> JobRecord:
    return JobRecord(
        job_id=row["id"],
        kind=row["kind"],
        shot_id=row["shot_id"],
        attempt=int(row["attempt"]),
        state=row["state"],
        payload=json.loads(row["payload"]),
        take_id=row["take_id"],
        gpu_seconds=float(row["gpu_seconds"]),
        outcome=row["outcome"],
        depends_on=depends_on,
    )
