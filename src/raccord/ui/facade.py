"""The daemon's narrow seam to the engine: everything routes through raccord.api.

Since M10 the ui layer touches no engine layer directly — enqueue a render,
enqueue a repair, and drain the queue are all :mod:`raccord.api` calls
(asserted in tests/test_architecture.py). What remains here is the daemon
shape: a background worker thread over the persistent queue, kicked by the
action endpoints, publishing structured progress on an :class:`EventBus`.

The api functions open their own per-call store/queue connections (SQLite
connections are per-thread), so the worker and the request handlers never
share one. Tests may inject the three action callables to run the worker
over a custom pipeline; the defaults are the api functions themselves.
"""

import threading
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import JsonValue

from raccord import api
from raccord.api import OnProgress, Project, RepairRequest
from raccord.ui.events import EventBus

PlanRender = Callable[[Project, Sequence[str]], dict[str, str]]
"""Plans generate+verify jobs for explicit shot ids; returns shot → verify job."""

PlanRepair = Callable[[Project, str], RepairRequest]
"""Enqueues a ladder-4 repair for a take, if eligible."""

RunBatch = Callable[[Project, OnProgress], object]
"""Drains the job queue once, reporting progress through the hook."""


def _plan_render(project: Project, shot_ids: Sequence[str]) -> dict[str, str]:
    return api.enqueue_render(project, shot_ids=shot_ids)


def _run_batch(project: Project, on_progress: OnProgress) -> object:
    return api.run_pending(project, on_progress=on_progress)


class OrchestratorFacade:
    """Enqueue actions and a background worker over the project's job queue.

    Args:
        project: The opened project (backend already validated).
        bus: Event fan-out; a fresh one is created when omitted.
        poll_seconds: Worker wake-up interval between kicks.
        plan_render: Render planner override (tests); default is
            :func:`raccord.api.enqueue_render`.
        plan_repair: Repair planner override (tests); default is
            :func:`raccord.api.enqueue_repair`.
        run_batch: Queue drainer override (tests); default is
            :func:`raccord.api.run_pending`.
    """

    def __init__(
        self,
        project: Project,
        *,
        bus: EventBus | None = None,
        poll_seconds: float = 0.5,
        plan_render: PlanRender | None = None,
        plan_repair: PlanRepair | None = None,
        run_batch: RunBatch | None = None,
    ) -> None:
        self._project = project
        self._bus = bus if bus is not None else EventBus()
        self._poll_seconds = poll_seconds
        self._plan_render = plan_render if plan_render is not None else _plan_render
        self._plan_repair = plan_repair if plan_repair is not None else api.enqueue_repair
        self._run_batch = run_batch if run_batch is not None else _run_batch
        self._kick = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def bus(self) -> EventBus:
        """The event bus worker progress is published on."""
        return self._bus

    @property
    def project(self) -> Project:
        """The opened project the daemon serves."""
        return self._project

    @property
    def family(self) -> str:
        """The model family the daemon serves."""
        return self._project.family

    @property
    def root(self) -> Path:
        """The project directory (where ``.raccord`` lives)."""
        return self._project.root

    # -- actions (the daemon's ONLY mutations besides feedback) --------------

    def enqueue_render(self, shot_id: str) -> dict[str, JsonValue]:
        """Plan attempt-1 generate+verify jobs for a shot; kick the worker.

        The ladder and budgets are honored downstream by the worker's
        batch exactly as in a CLI render.

        Raises:
            NotFoundError: If the shot does not exist.
            RaccordError: If planning refuses (e.g. unplanned chain parent).
        """
        verify_jobs = self._plan_render(self._project, [shot_id])
        self._bus.publish({"type": "enqueued", "action": "render", "shot_id": shot_id})
        self._kick.set()
        return {"shot_id": shot_id, "verify_job_id": verify_jobs[shot_id]}

    def enqueue_repair(self, take_id: str) -> dict[str, JsonValue]:
        """Enqueue a ladder-4 repair for a take, if eligible; kick the worker.

        Raises:
            NotFoundError: If the take does not exist.
            RaccordError: If an eligibility gate refuses (message says which).
        """
        request = self._plan_repair(self._project, take_id)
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
        self._run_batch(self._project, self._publish_progress)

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
