"""Carry the worker instance ID across event loop and executor log calls.

Bootstrap sets this context so records from related worker operations can be
associated with the process that produced them.
"""

from contextvars import ContextVar

worker_instance_id: ContextVar[str | None] = ContextVar("worker_instance_id", default=None)
