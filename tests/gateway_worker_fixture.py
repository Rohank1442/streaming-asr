"""Start the unchanged worker server and inject one known endpoint for G6 tests.

This deliberately has no membership, scheduling or retry policy. Gateway source
imports only shared contracts; only integration fixtures import worker internals.
"""

from pathlib import Path

from asr_gateway.domain.allocation_budget import AllocationBudget
from asr_gateway.domain.session import AudioFormat
from asr_gateway.domain.worker_snapshot import WorkerEndpoint
from asr_gateway.ports.allocation import AcceptedUtterance
from asr_worker.bootstrap import make_server
from asr_worker.config import WorkerSettings
from asr_worker.domain.lifecycle import WorkerLifecycle
from asr_worker.inference_coordinator import InferenceCoordinator
from asr_worker.inference_executor import InferenceExecutor
from asr_worker.metrics import WorkerMetrics
from asr_worker.recognition_session import RecognitionApplication
from asr_worker.worker import InferenceWorker
from test_worker import FakeRecognizer


class WorkerFixture:
    # Use deterministic native operations while keeping real worker application/transport code.
    def __init__(
        self,
        capacity: int = 2,
        *,
        recognizer=None,
        finalization_seconds: float = 2,
        allocation_diagnostics: bool = False,
    ) -> None:
        self.fake = recognizer if recognizer is not None else FakeRecognizer()
        self.settings = WorkerSettings(
            Path("."),
            capacity=capacity,
            inactivity_seconds=2,
            finalization_seconds=finalization_seconds,
            allocation_diagnostics=allocation_diagnostics,
        )

    # Bind loopback dynamically so integration tests run without external services.
    async def start(self) -> "WorkerFixture":
        self.executor = await InferenceExecutor().__aenter__()
        self.lifecycle = WorkerLifecycle()
        self.metrics = WorkerMetrics()
        self.coordinator = InferenceCoordinator(
            self.fake, self.executor, self.settings.batch_policy, self.metrics
        )
        self.worker = InferenceWorker(self.coordinator, self.settings.capacity, self.lifecycle)
        application = RecognitionApplication(self.worker, self.settings, self.metrics)
        self.server = make_server(application, self.settings, self.metrics)
        port = self.server.add_insecure_port("127.0.0.1:0")
        self.endpoint = WorkerEndpoint("integration-worker", f"127.0.0.1:{port}")
        await self.server.start()
        self.lifecycle.mark_ready()
        return self

    # Wait for native cleanup before releasing the executor which owns its state.
    async def aclose(self) -> None:
        self.fake.allow_open.set()
        self.fake.unblock.set()
        self.fake.allow_tail.set()
        await self.server.stop(0)
        await self.worker.wait_for_cleanup()
        await self.coordinator.wait_for_idle()
        await self.executor.__aexit__(None, None, None)


class InjectedEndpointAllocator:
    # Provide G5 with one real adapter assignment, without introducing a production scheduler.
    def __init__(self, client, endpoint) -> None:
        self.client, self.endpoint = client, endpoint

    # Consume acceptance from the same iterator later read by UtteranceFlow.
    async def allocate(
        self,
        utterance_id: str,
        audio_format: AudioFormat,
        *,
        budget: AllocationBudget,
        rpc_timeout_seconds: float,
    ) -> AcceptedUtterance:
        # The manager owns the overall timer; the fake checks the same policy budget.
        if budget.expired():
            raise TimeoutError("allocation budget expired")
        call = await self.client.allocate(
            self.endpoint, utterance_id, audio_format, rpc_timeout_seconds
        )
        try:
            events = call.events()
            accepted = await anext(events)
            assert accepted.kind == "accepted"
            if budget.expired():
                raise TimeoutError("allocation budget expired")
            return AcceptedUtterance(
                utterance_id, f"test-{utterance_id}", self.endpoint, call, events
            )
        except BaseException:
            call.cancel()
            raise
