"""Compose real gateway dependencies and retain their owners through startup and shutdown.

This composition resource owner sits beside bootstrap; session pipelines use
one shared audio budget, native VAD coordinator, channel pool and G7 allocator.
Only explicit constructor injection supplies test adapters; production has no
fake worker or static-endpoint fallback.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from functools import partial
from threading import get_native_id
from time import monotonic, process_time

import httpx

from asr_gateway.application.audio_buffer import AudioBudget
from asr_gateway.application.lifecycle import DependencyReadiness, GatewayLifecycle
from asr_gateway.application.speech_pipeline import SpeechPipeline, SpeechPipelineFactory
from asr_gateway.application.vad_coordinator import VadCoordinator
from asr_gateway.application.worker_allocator import WorkerAllocator
from asr_gateway.application.worker_directory import WorkerDirectory
from asr_gateway.application.worker_monitor import WorkerMonitor
from asr_gateway.config import GatewaySettings
from asr_gateway.domain.protocol import Event, SessionError
from asr_gateway.domain.session import Session
from asr_gateway.infrastructure.process_stats import resident_bytes
from asr_gateway.infrastructure.vad.silero import SileroModel
from asr_gateway.infrastructure.worker.channels import WorkerChannelPool
from asr_gateway.infrastructure.worker.etcd_discovery import EtcdDiscovery
from asr_gateway.infrastructure.worker.grpc_client import GrpcWorkerClient
from asr_gateway.metrics import GatewayMetrics
from asr_gateway.ports.discovery import Discovery
from asr_gateway.ports.session_pipeline import EventSink
from asr_gateway.ports.vad import NativeVadModel
from asr_gateway.profiling import LatencyProfiler

logger = logging.getLogger(__name__)


class ObservedPipeline:
    # Keep event timing and cleanup metadata bounded to this session's outstanding utterances.
    def __init__(self, runtime: "GatewayRuntime", session: Session, emit: EventSink) -> None:
        self.runtime, self.session, self.sink = runtime, session, emit
        self.pipeline: SpeechPipeline | None = None
        self._turns: dict[str, tuple[float, float | None, bool]] = {}
        self._cleanup: asyncio.Task[None] | None = None

    # Count outcomes only after the event is accepted by the bounded output writer.
    def emit(self, event: Event) -> None:
        self.runtime.profiler.entry(
            "ObservedPipeline",
            "emit",
            session_id=self.session.session_id,
            utterance_id=str(event.get("utterance_id", "")),
            event_kind=str(event.get("type", "")),
        )
        self.sink(event)
        now, metrics = monotonic(), self.runtime.metrics
        identity, kind = str(event.get("utterance_id", "")), event.get("type")
        if kind == "speech_started":
            self._turns[identity] = (now, None, False)
        elif identity in self._turns:
            started, ended, partial = self._turns[identity]
            if kind == "speech_ended":
                self._turns[identity] = (started, now, partial)
            elif kind == "partial" and not partial:
                metrics.observe("first_partial_seconds", now - started)
                self._turns[identity] = (started, ended, True)
            elif kind in ("final", "error"):
                if kind == "final" and ended is not None:
                    metrics.observe("endpoint_to_final_seconds", now - ended)
                outcome = (
                    "final"
                    if kind == "final"
                    else ("cancelled" if event.get("code") == "CANCELLED" else "error")
                )
                metrics.inc("utterances", outcome)
                self._turns.pop(identity)

    # Delegate ordered input; the inner G3/G5 owners enforce all PCM and utterance bounds.
    async def receive_audio(self, pcm: bytes) -> None:
        assert self.pipeline is not None
        await self.pipeline.receive_audio(pcm)

    # Keep cancellation semantics and suppression policy in the existing utterance manager.
    async def cancel_utterance(self, utterance_id: str) -> bool:
        assert self.pipeline is not None
        return await self.pipeline.cancel_utterance(utterance_id)

    # Final event timing is observed above; successful finish still requires final plus OK.
    async def finish(self) -> None:
        assert self.pipeline is not None
        await self.pipeline.finish()

    # Preserve the existing asynchronous failure supervisor without polling the pipeline.
    async def wait_failure(self) -> None:
        assert self.pipeline is not None
        await self.pipeline.wait_failure()

    # Count remaining turns as cancelled and mute their producers before socket teardown.
    def abort(self) -> None:
        for _ in self._turns:
            self.runtime.metrics.inc("utterances", "cancelled")
        self._turns.clear()
        if self.pipeline is not None:
            self.pipeline.abort()

    # A cancelled close waiter must not discard an inner pipeline that still owns native work.
    async def aclose(self) -> None:
        if self._cleanup is None:
            self.abort()
            self._cleanup = asyncio.create_task(
                self._close(), name="gateway-observed-pipeline-close"
            )
            self._cleanup.add_done_callback(self.runtime.observe)
        await asyncio.shield(self._cleanup)

    # Retire timing/session ownership only after the real pipeline's physical cleanup finishes.
    async def _close(self) -> None:
        try:
            if self.pipeline is not None:
                await self.pipeline.aclose()
        finally:
            self._turns.clear()
            self.runtime.pipelines.pop(self.session.session_id, None)


class GatewayRuntime:
    # Assemble inert handles; the lifespan starts native/network work only after app creation.
    def __init__(
        self,
        settings: GatewaySettings,
        lifecycle: GatewayLifecycle,
        metrics: GatewayMetrics,
        *,
        native_vad_factory: Callable[[], NativeVadModel] | None = None,
        discovery: Discovery | None = None,
    ) -> None:
        if native_vad_factory is None:
            if settings.vad_model_path is None:
                raise ValueError("vad_model_path is required for the production gateway")
            native_vad_factory = partial(
                SileroModel,
                settings.vad_model_path,
                intra_threads=settings.vad_intra_op_threads,
                inter_threads=settings.vad_inter_op_threads,
            )
        self.settings, self.lifecycle, self.metrics = settings, lifecycle, metrics
        self.profiler = LatencyProfiler(
            settings.profiling_mode, metrics, settings.profiling_max_events
        )
        self.native_vad_factory, self.discovery = native_vad_factory, discovery
        self.budget = AudioBudget(
            settings.max_session_audio_bytes,
            settings.max_pending_audio_bytes,
            instance_id=lifecycle.instance_id,
            profiler=self.profiler,
        )
        self.channels = WorkerChannelPool(settings.max_worker_channels)
        self.client = GrpcWorkerClient(
            self.channels, clock=monotonic, metrics=metrics, profiler=self.profiler
        )
        self.directory = WorkerDirectory(settings, monotonic, self.channels.retire, metrics=metrics)
        self.allocator = WorkerAllocator(
            self.directory, self.client, settings, metrics=metrics, profiler=self.profiler
        )
        self.vad: VadCoordinator | None = None
        self.http: httpx.AsyncClient | None = None
        self.monitor: WorkerMonitor | None = None
        self.pipelines: dict[str, ObservedPipeline] = {}
        self._factory: SpeechPipelineFactory | None = None
        self._vad_task: asyncio.Task[VadCoordinator] | None = None
        self._sampling: asyncio.Task[None] | None = None
        self._cleanup: asyncio.Task[None] | None = None
        self._closing = False
        self._started = False
        self._process: dict[str, float] = {}

    # Retain VAD startup separately so lifespan cancellation cannot orphan a model-loading thread.
    async def start(self) -> None:
        if self._started:
            raise RuntimeError("gateway resources can start only once")
        self._started = True
        self._vad_task = asyncio.create_task(
            VadCoordinator.create(
                self.native_vad_factory,
                workers=self.settings.vad_threads,
                max_jobs=self.settings.max_vad_jobs,
                max_sessions=self.settings.max_sessions,
                batch_size=self.settings.vad_batch_size,
                instance_id=self.lifecycle.instance_id,
                metrics=self.metrics,
                profiler=self.profiler,
            ),
            name="gateway-native-startup",
        )
        self.vad = await asyncio.shield(self._vad_task)
        self.http = httpx.AsyncClient(
            base_url=self.settings.etcd_endpoint,
            trust_env=False,
            limits=httpx.Limits(max_connections=2),
        )
        discovery = (
            self.discovery
            if self.discovery is not None
            else EtcdDiscovery(self.http, self.settings, self.metrics)
        )
        self.monitor = WorkerMonitor(
            self.directory, discovery, self.client, self.settings, metrics=self.metrics
        )
        await self.monitor.__aenter__()
        self._factory = SpeechPipelineFactory(self.settings, self.budget, self.vad, self.allocator)
        self._sampling = asyncio.create_task(self._sample(), name="gateway-runtime-sampler")
        self._sampling.add_done_callback(self.observe)
        logger.info(
            "gateway native VAD and worker dependencies started",
            extra={
                "event": "gateway_resources_started",
                "gateway_instance_id": self.lifecycle.instance_id,
                "event_loop_thread_id": get_native_id(),
            },
        )

    # Compute readiness from local time/cache so expired status cannot authorize admission.
    def readiness(self) -> DependencyReadiness:
        return DependencyReadiness(
            self.vad is not None and not self._closing,
            self.directory.synchronized and not self._closing,
            len(self.directory.eligible()) if not self._closing else 0,
        )

    # Share bounded process owners while creating independent session pipelines.
    async def open(self, session: Session, emit: EventSink) -> ObservedPipeline:
        if self._factory is None or self._closing:
            raise SessionError("UNAVAILABLE", "gateway pipeline is not available", retryable=True)
        observed = ObservedPipeline(self, session, emit)
        observed.pipeline = await self._factory.open(session, observed.emit)
        self.pipelines[session.session_id] = observed
        return observed

    # Scrape live ownership rather than duplicating worker/session capacity reservation counters.
    def gauges(self) -> dict[str, float]:
        values: dict[str, float] = {
            "ready": float(self.lifecycle.status().ready),
            "audio_pending_bytes": self.budget.used_bytes,
            "audio_accounts": self.budget.account_count,
            "audio_oldest_seconds": self.budget.oldest_age_seconds,
            "vad_sessions": self.vad.session_count if self.vad is not None else 0,
            "vad_jobs": self.vad.outstanding_jobs if self.vad is not None else 0,
            "worker_channels": self.channels.channel_count,
            "worker_rpc_references": self.channels.active_calls,
            "allocation_jobs": self.allocator.pending_jobs,
            "discovered_workers": len(self.directory.members),
            "eligible_workers": len(self.directory.eligible()),
            "status_polls": self.monitor.poll_count if self.monitor is not None else 0,
            "discovery_synchronized": float(self.directory.synchronized),
            "outbound_pending_messages": self.metrics.outbound_messages,
            "outbound_pending_bytes": self.metrics.outbound_bytes,
        }
        values.update(self.directory.resource_counts())
        values.update(self._process)
        if self.vad is not None:
            values.update(self.vad.resource_counts())
        for observed in self.pipelines.values():
            assert observed.pipeline is not None
            for key, value in observed.pipeline.manager.resource_counts().items():
                values[key] = values.get(key, 0) + value
        for state in ("owned", "allocating", "active", "finalizing"):
            values.setdefault(f"utterances_{state}", 0)
        return values

    # Keep bounded event-loop lag observations without creating a task for each frame or utterance.
    async def _sample(self) -> None:
        interval = self.settings.observability_interval_seconds
        previous_at, previous_cpu = monotonic(), process_time()
        diagnostics = self.profiler.vad_diagnostics
        diagnostics.enabled = self.settings.vad_diagnostics
        loop_diagnostics = self.profiler.loop_diagnostics
        if self.settings.loop_diagnostics:
            loop_diagnostics.start()
        last_diagnostic = previous_at
        lag_max = 0.0
        previous_status = None
        while True:
            expected = monotonic() + interval
            await asyncio.sleep(interval)
            lag = max(0, monotonic() - expected)
            self.metrics.observe("event_loop_lag_seconds", lag)
            lag_max = max(lag_max, lag)
            status = self.lifecycle.status()
            if (status.ready, status.reasons) != previous_status:
                logger.info(
                    "gateway dependency readiness changed",
                    extra={
                        "event": "gateway_readiness_changed",
                        "gateway_instance_id": status.instance_id,
                        "ready": status.ready,
                        "reasons": status.reasons,
                    },
                )
                previous_status = status.ready, status.reasons
            rss = await asyncio.to_thread(resident_bytes)
            now, cpu = monotonic(), process_time()
            self._process = {
                "process_cpu_seconds_total": cpu,
                "process_cpu_percent": (cpu - previous_cpu) / max(now - previous_at, 1e-9) * 100,
                "process_rss_available": float(rss is not None),
            }
            if rss is not None:
                self._process["process_rss_bytes"] = rss
            previous_at, previous_cpu = now, cpu
            if loop_diagnostics.enabled and now - last_diagnostic >= 1:
                logger.info(
                    "gateway event-loop diagnostic window",
                    extra={
                        "event": "gateway_loop_diagnostics",
                        "loop_diagnostic": loop_diagnostics.take(),
                    },
                )
            if diagnostics.enabled and now - last_diagnostic >= 1:
                window = diagnostics.take()
                seconds = now - last_diagnostic
                sessions = []
                for observed in self.pipelines.values():
                    pipeline = observed.pipeline
                    if pipeline is None:
                        continue
                    audio = pipeline.audio
                    sessions.append({
                        "session_id": audio.account.session_id,
                        "received_samples": audio.next_sample,
                        "vad_completed_samples": pipeline.vad_completed_samples,
                        "vad_backlog_ms": (
                            audio.next_sample - pipeline.vad_completed_samples
                        ) / 16,
                        "retained_audio_bytes": audio.account.used_bytes,
                    })
                logger.info(
                    "VAD processing diagnostic window",
                    extra={
                        "event": "gateway_vad_diagnostics",
                        "vad_diagnostic": {
                            **window,
                            "window_seconds": seconds,
                            "completed_frames_per_second": window["completed_frames"] / seconds,
                            "event_loop_lag_max_ms": lag_max * 1000,
                            "sessions": sessions,
                        },
                    },
                )
            if now - last_diagnostic >= 1:
                last_diagnostic, lag_max = now, 0.0

    # Join physical cleanup after the caller has drained or cancelled session owners.
    async def aclose(self) -> None:
        if self._cleanup is None:
            self._closing = True
            self._cleanup = asyncio.create_task(self._close(), name="gateway-resources-close")
            self._cleanup.add_done_callback(self.observe)
        await asyncio.shield(self._cleanup)

    # Preserve native references until running operations finish, including abandoned startup.
    async def _close(self) -> None:
        if self._sampling is not None:
            self._sampling.cancel()
            await asyncio.gather(self._sampling, return_exceptions=True)
        if self._vad_task is not None:
            (result,) = await asyncio.gather(self._vad_task, return_exceptions=True)
            if isinstance(result, VadCoordinator):
                self.vad = result
        errors: list[Exception] = []
        results = await asyncio.gather(
            *(pipeline.aclose() for pipeline in tuple(self.pipelines.values())),
            return_exceptions=True,
        )
        errors.extend(result for result in results if isinstance(result, Exception))
        actions: list[Callable[[], Awaitable[None]]] = [self.allocator.aclose]
        if self.monitor is not None:
            actions.append(self.monitor.aclose)
        actions.append(self.channels.aclose)
        if self.http is not None:
            actions.append(self.http.aclose)
        if self.vad is not None:
            actions.append(self.vad.aclose)
        for action in actions:
            try:
                await action()
            except Exception as exc:
                errors.append(exc)
        if not errors:
            self.vad = None
        logger.info(
            "gateway native and transport resources closed",
            extra={
                "event": "gateway_resources_closed",
                "gateway_instance_id": self.lifecycle.instance_id,
                "channel_count": self.channels.channel_count,
                "aggregate_audio_bytes": self.budget.used_bytes,
            },
        )
        if errors:
            raise ExceptionGroup("gateway resource cleanup failed", errors)

    # Observe detached owners while leaving their exception available to shutdown awaiters.
    @staticmethod
    def observe(task: asyncio.Task) -> None:
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error(
                "gateway resource owner failed",
                exc_info=error,
                extra={"event": "gateway_resource_failed"},
            )
