"""Coordinate bounded native VAD while keeping asyncio ownership responsive.

At most max_jobs executor operations are queued/running, including open/close.
Each session accepts one ordered frame at a time. Shield native futures: caller
cancellation closes the logical stream but retains its job/frame until native
completion, then destroys state. Shutdown waits; it cannot terminate a thread.
"""

import asyncio
import logging
import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import current_thread
from time import monotonic, thread_time
from typing import TypeVar

from asr_gateway.application.audio_pipeline import VadFrame
from asr_gateway.domain.errors import GatewayOverloaded, GatewayUnavailable, InvalidTransition
from asr_gateway.metrics import GatewayMetrics
from asr_gateway.ports.vad import NativeVadModel, NativeVadStream
from asr_gateway.profiling import LatencyProfiler

logger = logging.getLogger(__name__)
T = TypeVar("T")


# Retrieve detached owner-task failures so cancellation never leaves an unobserved exception.
def observe(task: asyncio.Future[T]) -> None:
    if not task.cancelled() and (error := task.exception()) is not None:
        logger.error(
            "VAD owner operation failed",
            exc_info=(type(error), error, error.__traceback__),
            extra={"event": "vad_owner_failed"},
        )


class VadCoordinator:
    # Keep the executor and every native/session/job reference under one event-loop owner.
    def __init__(
        self,
        workers: int = 2,
        max_jobs: int = 32,
        max_sessions: int = 32,
        *,
        instance_id: str | None = None,
        metrics: GatewayMetrics | None = None,
        profiler: LatencyProfiler | None = None,
    ) -> None:
        if any(type(n) is not int or n <= 0 for n in (workers, max_jobs, max_sessions)):
            raise ValueError("VAD executor/session/job limits must be positive integers")
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="asr-vad")
        self.max_jobs, self.max_sessions, self.instance_id = max_jobs, max_sessions, instance_id
        self._jobs = 0
        self.metrics = metrics
        self.profiler = profiler if profiler is not None else LatencyProfiler()
        self._timings: dict[asyncio.Future, list[float]] = {}
        self._capacity = asyncio.Event()
        self._sessions: dict[str, CoordinatedVadSession] = {}
        self._model: NativeVadModel | None = None
        self._startup: asyncio.Task[None] | None = None
        self._closing = False
        self._shutdown: asyncio.Task[None] | None = None

    # Load/validate/warm the actual model off-loop; startup cancellation retains a cleanup owner.
    @classmethod
    async def create(
        cls,
        factory: Callable[[], NativeVadModel],
        *,
        workers: int = 2,
        max_jobs: int = 32,
        max_sessions: int = 32,
        instance_id: str | None = None,
        metrics: GatewayMetrics | None = None,
        profiler: LatencyProfiler | None = None,
    ) -> "VadCoordinator":
        owner = cls(
            workers,
            max_jobs,
            max_sessions,
            instance_id=instance_id,
            metrics=metrics,
            profiler=profiler,
        )

        # Retain startup as owned work even if the create caller abandons its wait.
        async def load() -> None:
            owner._model = await owner._control(factory)

        owner._startup = asyncio.create_task(load(), name="vad-startup")
        try:
            await asyncio.shield(owner._startup)
        except BaseException as exc:
            owner._begin_close()
            if not isinstance(exc, asyncio.CancelledError):
                await owner.aclose()
            raise
        owner.log("vad_model_ready")
        return owner

    # Count queued and running operations, not merely ThreadPoolExecutor worker threads.
    @property
    def outstanding_jobs(self) -> int:
        return self._jobs

    # Include opening/closing sessions until their native state is safely released.
    @property
    def session_count(self) -> int:
        return len(self._sessions)

    # Atomically reserve a bounded unique session before any await or native stream creation.
    async def open_session(self, session_id: str) -> "CoordinatedVadSession":
        self.profiler.entry("VadCoordinator", "open_session", session_id=session_id)
        if self._closing or self._model is None:
            raise GatewayUnavailable("VAD coordinator is not available")
        if not session_id or session_id in self._sessions:
            raise InvalidTransition("VAD session ID must be nonempty and unique")
        if self.session_count >= self.max_sessions:
            raise GatewayOverloaded("VAD session capacity exceeded")
        session = CoordinatedVadSession(self, session_id)
        self._sessions[session_id] = session
        session._opening = asyncio.create_task(session._open(), name="vad-session-open")
        try:
            await asyncio.shield(session._opening)
            if self._closing or session._closing:
                raise GatewayUnavailable("VAD session closed during opening")
            return session
        except BaseException:
            session._begin_close()
            raise

    # Submit only after a synchronous permit reservation; completion always returns it on the loop.
    def _submit(
        self, operation: Callable[[], T], frame: VadFrame | None = None
    ) -> asyncio.Future[T]:
        if self._jobs >= self.max_jobs:
            logger.warning(
                "VAD submission exceeds queued/running job capacity",
                extra={
                    "event": "vad_capacity_exhausted",
                    "session_id": frame.raw.account.session_id if frame is not None else None,
                    "vad_jobs": self._jobs,
                    "max_vad_jobs": self.max_jobs,
                },
            )
            raise GatewayOverloaded("VAD queued/running job capacity exceeded")
        self._jobs += 1
        timing = [monotonic(), 0.0, 0.0, 0.0, 0.0]
        native_ns = [self.profiler.now(), 0, 0]
        native_thread = [""]
        context: dict[str, str | int] = {}
        if self.profiler.enabled and frame is not None:
            position = frame.raw.sample_range
            context = dict(
                session_id=frame.raw.account.session_id,
                sample_start=position.start,
                sample_end=position.end,
                frame_sequence=position.start // frame.analysis_samples,
            )
            self.profiler.record("vad_submitted", at_ns=native_ns[0], context=context)

        # Native code writes only this job-local timing handoff; loop completion owns aggregation.
        def timed_operation() -> T:
            if self.profiler.mode == "trace":
                native_thread[0] = current_thread().name
            timing[1] = monotonic()
            native_ns[1] = self.profiler.now()
            if self.profiler.vad_diagnostics.enabled and frame is not None:
                timing[3] = thread_time()
            try:
                return operation()
            finally:
                timing[2] = monotonic()
                native_ns[2] = self.profiler.now()
                if self.profiler.vad_diagnostics.enabled and frame is not None:
                    timing[4] = thread_time()

        try:
            future = asyncio.get_running_loop().run_in_executor(self._executor, timed_operation)
        except BaseException:
            self._jobs -= 1
            self._capacity.set()
            raise
        self._timings[future] = timing

        # Native completion, not cancellation of an awaiting caller, ends frame/permit ownership.
        def finish_job(done: asyncio.Future[T]) -> None:
            if context:
                outcome = "error" if done.cancelled() or done.exception() else "ok"
                self.profiler.record(
                    "vad_execution_started",
                    at_ns=native_ns[1],
                    stage="vad_queue",
                    started_ns=native_ns[0],
                    context=context,
                    component="VadExecutor",
                    operation="infer",
                    thread_name=native_thread[0],
                )
                self.profiler.record(
                    "vad_execution_completed",
                    at_ns=native_ns[2],
                    stage="vad_execution",
                    started_ns=native_ns[1],
                    write_outcome=outcome,
                    context=context,
                )
                self.profiler.record("vad_result_returned", context=context)
            if frame is not None:
                frame.close()
            self._jobs -= 1
            self._capacity.set()
            self._timings.pop(done, None)
            if self.metrics is not None:
                self.metrics.observe("vad_queue_wait_seconds", max(0, timing[1] - timing[0]))
                self.metrics.observe("vad_execution_seconds", max(0, timing[2] - timing[1]))
                self.metrics.inc(
                    "vad_jobs", "error" if done.cancelled() or done.exception() else "ok"
                )
            if not done.cancelled():
                done.exception()
            self.log("vad_job_completed", frame.raw.account.session_id if frame else None)

        def completed(done: asyncio.Future[T]) -> None:
            with self.profiler.loop_diagnostics.measure("VadCoordinator.completed"):
                finish_job(done)

        future.add_done_callback(completed)
        self.log("vad_job_submitted", frame.raw.account.session_id if frame else None)
        return future

    # Timing handoffs are diagnostic snapshots only and never participate in admission policy.
    def resource_counts(self) -> dict[str, float]:
        now = monotonic()
        return {
            "vad_queue_jobs": sum(timing[1] == 0 for timing in self._timings.values()),
            "vad_in_flight_jobs": sum(
                timing[1] > 0 and timing[2] == 0 for timing in self._timings.values()
            ),
            "vad_queue_oldest_seconds": max(
                (now - timing[0] for timing in self._timings.values() if timing[1] == 0), default=0
            ),
        }

    # Lifecycle callers may wait for capacity; inference fails fast instead of queuing coroutines.
    async def _control(self, operation: Callable[[], T]) -> T:
        while self._jobs >= self.max_jobs:
            self._capacity.clear()
            await self._capacity.wait()
        return await asyncio.shield(self._submit(operation))

    # Repeated shutdown callers await the same non-cancelled owner task.
    async def aclose(self) -> None:
        await asyncio.shield(self._begin_close())

    # Disable new work immediately, even if the caller subsequently cancels its shutdown wait.
    def _begin_close(self) -> asyncio.Task[None]:
        self._closing = True
        if self._shutdown is None:
            self._shutdown = asyncio.create_task(self._close(), name="vad-shutdown")
            self._shutdown.add_done_callback(observe)
        return self._shutdown

    # Drain native owners before releasing the model and joining executor threads off-loop.
    async def _close(self) -> None:
        try:
            if self._startup is not None:
                await asyncio.gather(self._startup, return_exceptions=True)
            results = await asyncio.gather(
                *(s.aclose() for s in tuple(self._sessions.values())), return_exceptions=True
            )
            if self._model is not None:
                await self._control(self._model.close)
                self._model = None
            for result in results:
                if isinstance(result, BaseException):
                    raise result
        finally:
            await asyncio.to_thread(self._executor.shutdown, wait=True, cancel_futures=False)
            self.log("vad_coordinator_closed")

    # Correlate job pressure with gateway/session ownership without inspecting native state on-loop.
    def log(self, event: str, session_id: str | None = None) -> None:
        logger.debug(
            event,
            extra={
                "event": event,
                "gateway_instance_id": self.instance_id,
                "session_id": session_id,
                "vad_jobs": self._jobs,
            },
        )


class CoordinatedVadSession:
    # The event loop owns lifetime/ordering; only executor operations access the native stream.
    def __init__(self, owner: VadCoordinator, session_id: str) -> None:
        self.owner, self.session_id = owner, session_id
        self._stream: NativeVadStream | None = None
        self._opening: asyncio.Task[None] | None = None
        self._busy: asyncio.Future[float] | None = None
        self._requesting = False
        self._closing = False
        self._cleanup: asyncio.Task[None] | None = None
        self.next_sample = 0

    # Opening is tracked separately so abandoned startup still closes any stream it creates.
    async def _open(self) -> None:
        assert self.owner._model is not None
        self._stream = await self.owner._control(self.owner._model.open_stream)
        self.owner.log("vad_session_opened", self.session_id)

    # Accept one contiguous real frame and hold a private raw fork through native completion.
    async def probability(self, frame: VadFrame) -> float:
        diagnostics = self.owner.profiler.loop_diagnostics
        with diagnostics.measure("CoordinatedVadSession.prepare"):
            self.owner.profiler.entry(
                "CoordinatedVadSession",
                "probability",
                session_id=self.session_id,
                sample_start=frame.raw.sample_range.start,
                sample_end=frame.raw.sample_range.end,
            )
            if self._closing or self.owner._closing or self._stream is None:
                raise GatewayUnavailable("VAD session is closed")
            if self._requesting or self._busy is not None:
                raise InvalidTransition("only one VAD operation per session is permitted")
            if (
                frame.analysis_samples != 512
                or frame.raw.sample_range.start != self.next_sample
                or frame.raw.account.session_id != self.session_id
                or not 1 <= frame.raw.sample_range.samples <= 512
            ):
                raise InvalidTransition("VAD frames must follow this session's real sample order")
            held = VadFrame(frame.raw.fork(), frame.analysis_samples)
            stream = self._stream

        # Normalize only after a job permit was reserved; no native operation mutates loop state.
        def infer() -> float:
            probability = stream.probability(held.normalized())
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise RuntimeError("VAD adapter returned invalid probability")
            logger.debug(
                "vad_probability",
                extra={
                    "event": "vad_probability",
                    "gateway_instance_id": self.owner.instance_id,
                    "session_id": self.session_id,
                    "sample_start": held.raw.sample_range.start,
                    "sample_end": held.raw.sample_range.end,
                    "speech_probability": probability,
                    "thread_name": current_thread().name,
                },
            )
            return probability

        try:
            with diagnostics.measure("VadCoordinator.submit"):
                self._busy = self.owner._submit(infer, held)
        except BaseException:
            held.close()
            raise
        self._requesting = True
        try:
            timing = self.owner._timings.get(self._busy)
            result = await asyncio.shield(self._busy)
            with diagnostics.measure("CoordinatedVadSession.resume"):
                if timing is not None and self.owner.profiler.vad_diagnostics.enabled:
                    self.owner.profiler.vad_diagnostics.observe(timing, monotonic())
                if self._closing:
                    raise GatewayUnavailable("VAD session closed during native execution")
                self.next_sample = frame.raw.sample_range.end
            return result
        except BaseException:
            self._begin_close()
            raise
        finally:
            self._requesting = False
            if self._busy.done():
                self._busy = None

    # Cancellation of this await leaves the cleanup task and any native operation owned.
    async def aclose(self) -> None:
        await asyncio.shield(self._begin_close())

    # Ensure exactly one cleanup task for failure, caller cancellation and explicit session close.
    def _begin_close(self) -> asyncio.Task[None]:
        self._closing = True
        if self._cleanup is None:
            self._cleanup = asyncio.create_task(self._close(), name="vad-session-close")
            self._cleanup.add_done_callback(observe)
        return self._cleanup

    # Wait for native completion before stream destruction; release the session registry entry last.
    async def _close(self) -> None:
        try:
            if self._opening is not None:
                await asyncio.gather(self._opening, return_exceptions=True)
            if self._busy is not None:
                await asyncio.gather(self._busy, return_exceptions=True)
            if self._stream is not None:
                await self.owner._control(self._stream.close)
                self._stream = None
        finally:
            self.owner._sessions.pop(self.session_id, None)
            self.owner.log("vad_session_closed", self.session_id)
