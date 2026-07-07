"""The daemon's narrow seam to L3 (M9 acceptance 6).

This is the ONLY ui module that may import :mod:`raccord.orchestrate`
(asserted in tests/test_architecture.py). The server's action endpoints
reduce to three calls here — enqueue a render, enqueue a repair, and run
the background worker that drains the persistent queue — everything else
the UI does is a pure read.

The worker owns its own store/queue connections (SQLite connections are
per-thread); request handlers likewise open short-lived ones through the
enqueue methods. Backend wiring stays in the cli layer (I1): the facade
receives an orchestrator *factory*, never an adapter.
"""

import threading
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import JsonValue

from raccord.orchestrate.actions import enqueue_repair_for_take
from raccord.orchestrate.ladder import RepairPolicy
from raccord.orchestrate.ports import Repairer
from raccord.orchestrate.queue import JobQueue
from raccord.orchestrate.scheduler import Orchestrator
from raccord.ui.events import EventBus
from raccord.world.store import WorldStore

OnProgress = Callable[[str, dict[str, JsonValue]], None]
"""The scheduler's structured progress hook, re-exported for factories."""

OrchestratorFactory = Callable[[WorldStore, JobQueue, OnProgress], Orchestrator]
"""Builds an orchestrator over fresh per-thread store/queue connections."""


class OrchestratorFacade:
    """Enqueue actions and a background worker over the project's job queue.

    Args:
        project_root: The project directory (where ``.raccord`` lives).
        factory: Orchestrator builder; the cli layer wires the backend in.
        family: Model family repairs compile contracts for.
        repairers: Registered repair passes (ladder step 4 eligibility).
        repair_policy: Step 4 knobs; defaults match the scheduler's.
        bus: Event fan-out; a fresh one is created when omitted.
        poll_seconds: Worker wake-up interval between kicks.
    """

    def __init__(
        self,
        project_root: Path,
        factory: OrchestratorFactory,
        *,
        family: str,
        repairers: Sequence[Repairer] = (),
        repair_policy: RepairPolicy | None = None,
        bus: EventBus | None = None,
        poll_seconds: float = 0.5,
    ) -> None:
        self._root = Path(project_root)
        self._factory = factory
        self._family = family
        self._repairers = tuple(repairers)
        self._policy = repair_policy if repair_policy is not None else RepairPolicy()
        self._bus = bus if bus is not None else EventBus()
        self._poll_seconds = poll_seconds
        self._kick = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def bus(self) -> EventBus:
        """The event bus worker progress is published on."""
        return self._bus

    @property
    def family(self) -> str:
        """The model family the daemon serves."""
        return self._family

    # -- actions (the daemon's ONLY mutations besides feedback) --------------

    def enqueue_render(self, shot_id: str) -> dict[str, JsonValue]:
        """Plan attempt-1 generate+verify jobs for a shot; kick the worker.

        The ladder and budgets are honored downstream by the worker's
        ``run_batch`` exactly as in a CLI render.

        Raises:
            NotFoundError: If the shot does not exist.
            RaccordError: If planning refuses (e.g. unplanned chain parent).
        """
        with WorldStore(self._root) as store, JobQueue(self._root) as queue:
            orchestrator = self._factory(store, queue, self._publish_progress)
            verify_jobs = orchestrator.plan_shots([shot_id])
        self._bus.publish({"type": "enqueued", "action": "render", "shot_id": shot_id})
        self._kick.set()
        return {"shot_id": shot_id, "verify_job_id": verify_jobs[shot_id]}

    def enqueue_repair(self, take_id: str) -> dict[str, JsonValue]:
        """Enqueue a ladder-4 repair for a take, if eligible; kick the worker.

        Raises:
            NotFoundError: If the take does not exist.
            RaccordError: If an eligibility gate refuses (message says which).
        """
        with WorldStore(self._root) as store, JobQueue(self._root) as queue:
            request = enqueue_repair_for_take(
                store,
                queue,
                take_id,
                policy=self._policy,
                repairers=self._repairers,
                family=self._family,
            )
        self._bus.publish(
            {"type": "enqueued", "action": "repair", "take_id": take_id, "kind": request.kind}
        )
        self._kick.set()
        return {
            "take_id": take_id,
            "kind": request.kind,
            "repair_job_id": request.repair_job_id,
            "verify_job_id": request.verify_job_id,
        }

    # -- worker ----------------------------------------------------------------

    def start(self) -> None:
        """Start the background worker thread (idempotent)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._worker_loop, name="raccord-worker", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """Stop the worker and wait for the current batch to finish."""
        self._stop.set()
        self._kick.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def run_pending(self) -> None:
        """Drain the queue once, synchronously (the worker's inner step)."""
        with WorldStore(self._root) as store, JobQueue(self._root) as queue:
            if queue.pending() == 0:
                return
            orchestrator = self._factory(store, queue, self._publish_progress)
            orchestrator.run_batch()

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            self._kick.wait(timeout=self._poll_seconds)
            self._kick.clear()
            if self._stop.is_set():
                return
            try:
                self.run_pending()
            except Exception as exc:  # noqa: BLE001 - the daemon must survive a bad batch
                self._bus.publish({"type": "worker_error", "error": str(exc)})

    def _publish_progress(self, kind: str, payload: dict[str, JsonValue]) -> None:
        self._bus.publish({"type": kind, **payload})
