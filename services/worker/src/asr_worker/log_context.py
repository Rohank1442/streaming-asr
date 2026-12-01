"""Log context inherited by worker event loop tasks."""

from contextvars import ContextVar

worker_instance_id: ContextVar[str | None] = ContextVar("worker_instance_id", default=None)
