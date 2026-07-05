"""Deterministic backend fakes (I5: no network, no GPU)."""

from collections.abc import Mapping, Sequence

from pydantic import JsonValue

from raccord.adapters.ports import JobStatus
from raccord.core.hashing import content_hash


class FakeComfyClient:
    """Records queued graphs; returns synthetic video bytes derived from them.

    ``statuses`` scripts the reported job lifecycle; default: instantly done.
    """

    def __init__(self, statuses: Sequence[JobStatus] = ("done",)) -> None:
        self.queued: list[dict[str, JsonValue]] = []
        self._outputs: dict[str, bytes] = {}
        self._statuses = list(statuses)
        self._cursor = 0

    def queue_prompt(self, graph: Mapping[str, JsonValue]) -> str:
        job_id = f"job-{len(self.queued)}"
        graph_dict = dict(graph)
        self.queued.append(graph_dict)
        self._outputs[job_id] = b"fake-wan-video:" + content_hash(graph_dict).encode("ascii")
        return job_id

    def status(self, job_id: str) -> JobStatus:
        status = self._statuses[min(self._cursor, len(self._statuses) - 1)]
        self._cursor += 1
        return status

    def fetch_output(self, job_id: str) -> bytes:
        return self._outputs[job_id]


class ManualClock:
    """Deterministic clock + sleep pair: sleeping advances the clock."""

    def __init__(self) -> None:
        self.now = 0.0

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
