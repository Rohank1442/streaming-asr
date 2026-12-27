"""Control utterance admission, capacity reservations, and cleanup.

Reserve a slot and open a native stream through InferenceCoordinator before
the application accepts audio. Forward audio and finish operations to the
coordinator, then close the stream and release its slot exactly once.
"""

import asyncio
import logging
from dataclasses import dataclass

from asr_contracts.allocation_diagnostics import current_allocation

from asr_worker.domain.errors import StreamCreationFailed, WorkerFull, WorkerUnavailable
from asr_worker.domain.lifecycle import WorkerLifecycle, WorkerState
from asr_worker.inference_coordinator import InferenceCoordinator, NativeUtterance

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class WorkerStatus:
    state: WorkerState
    capacity: int
    occupied_slots: int
    pending_audio_bytes: int
    ready_queue_depth: int
    active_batch_size: int


class InferenceWorker:
    """Own admission, reservations, and cleanup on the event loop."""

    # Connect the inference coordinator to process lifecycle and initialize reservation accounting
    # and worker-owned cleanup tasks.
    def __init__(
        self,
        coordinator: InferenceCoordinator,
        capacity: int,
        lifecycle: WorkerLifecycle,
    ) -> None:
        self._coordinator = coordinator
        self._capacity = capacity
        self._lifecycle = lifecycle
        self._active = 0
        self._cleanup: set[asyncio.Task[None]] = set()

    # Combine lifecycle, capacity, buffered audio, and scheduling load into the snapshot used by the
    # application and status RPC.
    def status(self, *, pending_audio_bytes: int) -> WorkerStatus:
        return WorkerStatus(
            state=self._lifecycle.state,
            capacity=self._capacity,
            occupied_slots=self._active,
            pending_audio_bytes=pending_audio_bytes,
            ready_queue_depth=self._coordinator.ready_queue_depth,
            active_batch_size=self._coordinator.active_batch_size,
        )

    # Check readiness and reserve a slot atomically before awaiting native stream creation. Return
    # ownership only when the application can send acceptance.
    async def allocate(self, utterance_id: str) -> NativeUtterance:
        """Reserve capacity and open native state before handing ownership to the caller."""
        trace = current_allocation.get()
        if trace is not None:
            trace.mark("admission_started")
            trace.details.update(
                occupied_slots=self._active,
                capacity=self._capacity,
                ready_queue_depth=self._coordinator.ready_queue_depth,
                active_batch_size=self._coordinator.active_batch_size,
            )
        try:
            self._lifecycle.require_ready()
        except WorkerUnavailable:
            logger.warning(
                "allocation rejected because worker is %s",
                self._lifecycle.state.name,
                extra={
                    "event": "allocation_rejected",
                    "utterance_id": utterance_id,
                    "state": self._lifecycle.state.name,
                    "reason": "worker_unavailable",
                },
            )
            raise
        if self._active >= self._capacity:
            logger.warning(
                "allocation rejected because all capacity is reserved",
                extra={
                    "event": "allocation_rejected",
                    "utterance_id": utterance_id,
                    "occupied_slots": self._active,
                    "capacity": self._capacity,
                    "reason": "worker_full",
                },
            )
            raise WorkerFull("worker has no available recognition slots")
        utterance = NativeUtterance(utterance_id)
        self._active += 1
        if trace is not None:
            trace.mark("capacity_reserved")
            utterance.allocation_trace = trace
        logger.info(
            "worker capacity reserved",
            extra={
                "event": "allocation_reserved",
                "utterance_id": utterance_id,
                "occupied_slots": self._active,
                "capacity": self._capacity,
            },
        )
        try:
            await self._coordinator.open(utterance)
        except asyncio.CancelledError:
            self.start_cleanup(utterance, utterance_id)
            raise
        except Exception as exc:
            logger.exception(
                "native stream creation failed; scheduling cleanup of the reservation",
                extra={"event": "native_stream_open_failed", "utterance_id": utterance_id},
            )
            self.start_cleanup(utterance, utterance_id)
            raise StreamCreationFailed("could not open native recognition stream") from exc
        return utterance

    # Pass one consumed PCM chunk to the coordinator and await its recognition snapshot for partial
    # output.
    async def accept_audio(self, utterance: NativeUtterance, pcm: bytes) -> str:
        return await self._coordinator.accept_audio(utterance, pcm)

    # Ask the coordinator to finish native input and drain tail work for the application's final
    # transcript.
    async def finish(self, utterance: NativeUtterance) -> str:
        return await self._coordinator.finish(utterance)

    # Reuse or create one worker-owned cleanup task per reservation, removing queued decode work
    # before closing native state.
    def start_cleanup(self, utterance: NativeUtterance, utterance_id: str) -> asyncio.Task[None]:
        if utterance.cleanup_task is not None:
            return utterance.cleanup_task
        self._coordinator.discard(utterance)
        task = asyncio.create_task(self._close_and_release(utterance, utterance_id))
        utterance.cleanup_task = task
        self._cleanup.add(task)
        task.add_done_callback(self._cleanup.discard)
        return task

    # Close native state behind active executor work and release the capacity reservation exactly
    # once, even if closure reports an error.
    async def _close_and_release(self, utterance: NativeUtterance, utterance_id: str) -> None:
        try:
            await self._coordinator.close(utterance)
        except Exception:
            logger.exception(
                "recognizer cleanup failed",
                extra={"event": "cleanup_failed", "utterance_id": utterance_id},
            )
        finally:
            self._active -= 1
            if utterance.allocation_trace is not None:
                utterance.allocation_trace.mark("capacity_released")
                utterance.allocation_trace.emit(logger, "allocation_worker_released")
            logger.info(
                "worker capacity released",
                extra={
                    "event": "capacity_released",
                    "utterance_id": utterance_id,
                    "occupied_slots": self._active,
                },
            )

    # Wait for all worker-owned cleanup tasks during runtime drain, shielding them from cancellation
    # of the waiting caller.
    async def wait_for_cleanup(self) -> None:
        while self._cleanup:
            await asyncio.gather(*(asyncio.shield(task) for task in self._cleanup))
