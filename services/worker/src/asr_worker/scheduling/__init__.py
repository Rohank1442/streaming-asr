"""Scheduling primitives for native streams ready to decode.

The coordinator uses these modules to keep ready streams in FIFO order and
select bounded batches for the single inference executor.
"""
