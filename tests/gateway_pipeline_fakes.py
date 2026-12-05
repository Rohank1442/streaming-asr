"""Control native VAD probabilities and thread ownership in integrated gateway tests."""

import asyncio
import threading

from test_worker import FakeRecognizer


class PipelineVadModel:
    # Every native stream receives its own probability cursor and recurrent-state stand-in.
    def __init__(self, loop: asyncio.AbstractEventLoop, probabilities=None) -> None:
        self.loop, self.probabilities = loop, probabilities
        self.default = 0.9
        self.gate = threading.Event()
        self.gate.set()
        self.entered = asyncio.Event()
        self.streams = []
        self.frames = self.active = self.close_count = 0
        self.fail = False
        self.factory_thread = None
        self.lock = threading.Lock()

    # Record that model construction really ran on the coordinator's native executor.
    def load(self):
        self.factory_thread = threading.get_ident()
        return self

    # Create independent native session state on the dedicated executor.
    def open_stream(self):
        stream = PipelineVadStream(self)
        self.streams.append(stream)
        return stream

    # Closing shared state before an in-flight operation or stream exits is a test failure.
    def close(self) -> None:
        assert self.active == 0
        assert all(stream.closed for stream in self.streams)
        self.close_count += 1


class PipelineVadStream:
    # One cursor/session lets concurrent clients share a model without sharing mutable state.
    def __init__(self, model: PipelineVadModel) -> None:
        self.model = model
        self.values = iter(model.probabilities) if model.probabilities is not None else None
        self.closed = False

    # Deliberately block/fail native execution only when a test controls the matching gate.
    def probability(self, samples) -> float:
        assert not self.closed and samples.shape == (512,)
        with self.model.lock:
            self.model.active += 1
        self.model.loop.call_soon_threadsafe(self.model.entered.set)
        try:
            self.model.gate.wait()
            if self.model.fail:
                raise RuntimeError("test native VAD failure")
            self.model.frames += 1
            return (
                next(self.values, self.model.default)
                if self.values is not None
                else self.model.default
            )
        finally:
            with self.model.lock:
                self.model.active -= 1

    # Stream closure occurs only after its final gated native operation has returned.
    def close(self) -> None:
        assert self.model.active == 0 or not self.closed
        self.closed = True


class GatedFinalRecognizer(FakeRecognizer):
    # Long test-only native gates isolate overlap from Windows scheduling and short drain deadlines.
    def decode_batch(self, streams):
        if any(stream.input_finished for stream in streams):
            self.tail_started.set()
            if not self.allow_tail.wait(10):
                raise RuntimeError("overlap test did not release finalization gate")
        return super().decode_batch(streams)
