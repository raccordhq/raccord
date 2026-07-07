"""Thread-safe event fan-out: worker progress → SSE subscribers (M9).

The bus keeps a bounded replay history: a new subscriber first receives
every retained past event, then live ones. SSE clients that connect (or
reconnect) after a batch ran still see what happened — the price is that a
reconnecting client may see events twice, which the localhost dashboard
tolerates (events drive refreshes, not state).
"""

import queue
import threading
from collections import deque
from types import TracebackType

from pydantic import JsonValue

Event = dict[str, JsonValue]

DEFAULT_HISTORY = 256


class Subscription:
    """One subscriber's view of the bus; use as a context manager."""

    def __init__(self, bus: "EventBus", channel: "queue.Queue[Event]") -> None:
        self._bus = bus
        self._channel = channel

    def get(self, timeout: float | None = None) -> Event | None:
        """Next event, or ``None`` when ``timeout`` elapses first."""
        try:
            return self._channel.get(timeout=timeout)
        except queue.Empty:
            return None

    def __enter__(self) -> "Subscription":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._bus._remove(self._channel)


class EventBus:
    """Publish/subscribe fan-out with bounded replay for late subscribers."""

    def __init__(self, history: int = DEFAULT_HISTORY) -> None:
        self._lock = threading.Lock()
        self._channels: list[queue.Queue[Event]] = []
        self._history: deque[Event] = deque(maxlen=history)

    def publish(self, event: Event) -> None:
        """Deliver an event to every subscriber and retain it for replay."""
        with self._lock:
            self._history.append(event)
            channels = list(self._channels)
        for channel in channels:
            channel.put(event)

    def subscribe(self) -> Subscription:
        """Open a subscription seeded with the replay history.

        Close it (context manager) to unsubscribe.
        """
        channel: queue.Queue[Event] = queue.Queue()
        with self._lock:
            for event in self._history:
                channel.put(event)
            self._channels.append(channel)
        return Subscription(self, channel)

    def _remove(self, channel: "queue.Queue[Event]") -> None:
        with self._lock:
            if channel in self._channels:
                self._channels.remove(channel)
