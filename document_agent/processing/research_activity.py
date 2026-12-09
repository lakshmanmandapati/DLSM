"""Optional cooperative cancellation and live progress for a research invocation."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from threading import Event


class ResearchCancelled(RuntimeError):
    """Stop dispatching new work after the run owner requests cancellation."""


ActivitySink = Callable[[str, datetime, str | None, int | None], None]
_current: ContextVar[tuple[Event, ActivitySink] | None] = ContextVar("research_activity", default=None)


@contextmanager
def research_activity(cancelled: Event, sink: ActivitySink) -> Iterator[None]:
    token = _current.set((cancelled, sink))
    try:
        yield
    finally:
        _current.reset(token)


def check_research_cancelled() -> None:
    control = _current.get()
    if control is not None and control[0].is_set():
        raise ResearchCancelled("Research was cancelled.")


def report_research_activity(
    kind: str, *, at: datetime | None = None, operation: str | None = None, count: int | None = None,
) -> None:
    control = _current.get()
    if control is not None:
        control[1](kind, at or datetime.now(timezone.utc), operation, count)
