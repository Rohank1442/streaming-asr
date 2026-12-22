"""Check timing boundaries, bounded traces and serving equivalence without benchmarks."""

import asyncio
import json
import logging
from types import SimpleNamespace

import pytest
from asr_gateway.application.audio_buffer import AudioBudget
from asr_gateway.application.audio_pipeline import AudioPipeline
from asr_gateway.application.speech_pipeline import SpeechPipeline
from asr_gateway.application.vad_coordinator import VadCoordinator
from asr_gateway.config import GatewaySettings, load_settings
from asr_gateway.domain.protocol import ClientDisconnected
from asr_gateway.domain.session import AudioFormat
from asr_gateway.infrastructure.worker.channels import WorkerChannelPool
from asr_gateway.infrastructure.worker.grpc_client import GrpcWorkerClient
from asr_gateway.main import JsonFormatter
from asr_gateway.metrics import GatewayMetrics
from asr_gateway.ports.worker_client import WorkerEvent
from asr_gateway.profiling import LatencyProfiler
from asr_gateway.transport.outbound import OutboundWriter
from asr_gateway.transport.websocket import WebSocketSession
from gateway_pipeline_fakes import PipelineVadModel
from gateway_utterance_fakes import FakeAllocator, ScriptedVad, eventually
from gateway_worker_fixture import WorkerFixture


# Read exact histogram observations without interpreting approximate bucket percentiles.
def observations(metrics, stage):
    histogram = metrics._histograms[f"profile_{stage}_seconds"]
    return sum(histogram.counts), histogram.total


@pytest.mark.parametrize("mode", ["off", "summary"])
def test_entry_events_do_not_read_clock_outside_trace(mode, caplog):
    """Walkthrough entries must leave ordinary serving and summary timing untouched."""

    def forbidden():
        raise AssertionError("entry tracing read the clock")

    profile = LatencyProfiler(mode, clock=forbidden)
    with caplog.at_level(logging.INFO):
        profile.entry("SessionManager", "start", session_id="session-1")
    assert not caplog.records


def test_entry_events_preserve_context_and_share_trace_cap(caplog):
    """Entry events retain component identity and obey the existing global ceiling."""
    profile = LatencyProfiler("trace", max_events=1, clock=lambda: 900)
    with caplog.at_level(logging.INFO):
        profile.entry("SessionManager", "start", session_id="session-1")
        profile.entry("AudioPipeline", "push", session_id="session-1")
    event = json.loads(JsonFormatter().format(caplog.records[0]))
    assert event["component"] == "SessionManager"
    assert event["operation"] == "start"
    assert event["session_id"] == "session-1"
    assert event["profile_event"] == "component_entered"
    assert (profile.emitted, profile.dropped) == (1, 1)
    assert caplog.records[-1].event == "profiling_trace_truncated"


def test_off_mode_does_not_read_clock_or_emit(caplog):
    """Disabled profiling does not timestamp or publish observations."""

    def forbidden():
        raise AssertionError("disabled profiler read a clock")

    metrics = GatewayMetrics()
    profile = LatencyProfiler(metrics=metrics, clock=forbidden)
    with caplog.at_level(logging.INFO):
        assert profile.now() == 0
        profile.record("unused", stage="audio_queue", started_ns=0)
    assert not caplog.records
    assert observations(metrics, "audio_queue") == (0, 0)


def test_summary_and_capped_trace_keep_fixed_metric_names(caplog):
    """Tracing caps logs while continuing aggregation and counting omitted records."""
    metrics = GatewayMetrics()
    summary = LatencyProfiler("summary", metrics, clock=lambda: 900)
    with caplog.at_level(logging.INFO):
        summary.record("queued", stage="audio_queue", started_ns=100, session_id="private")
    assert not caplog.records
    trace = LatencyProfiler("trace", metrics, max_events=2, clock=lambda: 900)
    with caplog.at_level(logging.INFO):
        for _ in range(5):
            trace.record("queued", stage="audio_queue", started_ns=100, session_id="private")
    assert (trace.emitted, trace.dropped) == (2, 3)
    assert len(caplog.records) == 3  # Two events and one explicit truncation warning.
    assert observations(metrics, "audio_queue")[0] == 6
    assert "private" not in metrics.render({})
    event = json.loads(JsonFormatter().format(caplog.records[0]))
    assert event["duration_ns"] == 800
    assert event["profile_time_ns"] == 900
    assert event["clock_domain"] == trace.clock_domain
    assert event["session_id"] == "private"


def test_invalid_settings_and_clock_boundaries(tmp_path):
    """Configuration rejects invalid modes/limits; duration errors cannot become zero samples."""
    for values in ({"profiling_mode": "yes"}, {"profiling_max_events": 0}):
        with pytest.raises(ValueError):
            GatewaySettings(**values)
    path = tmp_path / "gateway.yaml"
    path.write_text('profiling_mode: "off"\nprofiling_max_events: 5\n')
    assert load_settings(path).profiling_mode == "off"
    profile = LatencyProfiler("summary", clock=lambda: 100)
    for stage, started in (("unknown", 0), ("audio_queue", 101)):
        with pytest.raises(ValueError):
            profile.record("bad", stage=stage, started_ns=started)


def test_frame_collection_separates_assembly_from_ready_backlog():
    """Frame timing distinguishes waiting for more input from waiting after input arrived."""
    now = [100]
    metrics = GatewayMetrics()
    profile = LatencyProfiler("summary", metrics, clock=lambda: now[0])
    budget = AudioBudget(32000, 32000, profiler=profile)
    audio = AudioPipeline(budget.open_session("s"))
    audio.push(b"ab" * 320)
    now[0] = 200
    audio.push(b"cd" * 320)
    now[0] = 250
    frame = audio.pop_frame()
    assert frame is not None
    assert observations(metrics, "frame_assembly") == (1, 150 / 1e9)
    assert observations(metrics, "frame_backlog") == (1, 50 / 1e9)
    assert frame.raw.sample_range.samples == 512
    frame.close()
    audio.close()
    assert budget.used_bytes == budget.account_count == 0


@pytest.mark.asyncio
async def test_output_queue_wait_is_separate_from_send(caplog):
    """A controlled send measures queue residence separately and preserves client JSON."""
    now, sent = [100], []
    metrics = GatewayMetrics()
    profile = LatencyProfiler("trace", metrics, clock=lambda: now[0])

    async def send(text):
        sent.append(json.loads(text))
        now[0] = 700

    writer = OutboundWriter(send, 2, 4096, 1, metrics=metrics, profiler=profile)
    event = {
        "type": "partial",
        "session_id": "s",
        "utterance_id": "u",
        "result_sequence": 0,
        "text": "hello",
    }
    with caplog.at_level(logging.INFO):
        writer.publish(event)
        now[0] = 400
        task = asyncio.create_task(writer.run())
        try:
            await writer.flush()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert sent == [event]
    assert observations(metrics, "output_queue") == (1, 300 / 1e9)
    assert observations(metrics, "output_write") == (1, 300 / 1e9)
    assert writer.pending_bytes == writer.pending_messages == 0
    delivered = [
        r for r in caplog.records if getattr(r, "profile_event", "") == "output_send_completed"
    ]
    assert delivered[0].write_outcome == "ok"
    assert delivered[0].result_sequence == 0


@pytest.mark.asyncio
async def test_cancelled_output_does_not_claim_delivery(caplog):
    """Cancellation records a failed send and releases queued/in-flight output accounting."""
    entered = asyncio.Event()
    metrics = GatewayMetrics()
    profile = LatencyProfiler("trace", metrics)

    async def send(_text):
        entered.set()
        await asyncio.Event().wait()

    writer = OutboundWriter(send, 2, 4096, 1, metrics=metrics, profiler=profile)
    with caplog.at_level(logging.INFO):
        writer.publish({"type": "final", "text": "done"})
        task = asyncio.create_task(writer.run())
        await entered.wait()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    records = [
        r for r in caplog.records if getattr(r, "profile_event", "") == "output_send_completed"
    ]
    assert records[0].write_outcome == "error"
    assert writer.pending_bytes == writer.pending_messages == 0


@pytest.mark.asyncio
async def test_profile_modes_preserve_pcm_protocol_and_flush_frontiers(caplog):
    """The same turn has identical audio, sequence numbers and external events in every mode."""
    results = []
    with caplog.at_level(logging.INFO):
        for mode in ("off", "summary", "trace"):
            metrics, events = GatewayMetrics(), []
            profile = LatencyProfiler(mode, metrics)
            budget = AudioBudget(32000, 32000, profiler=profile)
            audio = AudioPipeline(budget.open_session("s"))
            allocator = FakeAllocator()
            allocator.gate.clear()
            pipeline = SpeechPipeline(
                audio, ScriptedVad([0.9, 0.9]), GatewaySettings(), allocator, events.append
            )
            pipeline.manager._id_factory = lambda: "u"
            try:
                await pipeline.receive_audio(b"ab" * 512)
                await eventually(lambda: "u" in allocator.calls)
                await pipeline.receive_audio(b"cd" * 512)
                await eventually(lambda: audio.analyzed_sample == 1024)
                allocator.gate.set()
                call = allocator.calls["u"]
                await eventually(lambda: len(call.writes) == 4)
                call.queue.put_nowait(WorkerEvent("u", "partial", "hello"))
                await eventually(lambda: any(e["type"] == "partial" for e in events))
                await pipeline.finish()
                results.append((events, call.writes, call.finish_count))
                if mode != "off":
                    assert observations(metrics, "audio_queue")[0] == 4
                    assert observations(metrics, "preroll_flush")[0] == 1
                    assert observations(metrics, "buffered_flush")[0] == 1
                    assert observations(metrics, "onset_to_partial")[0] == 1
            finally:
                allocator.gate.set()
                await pipeline.aclose()
            assert budget.used_bytes == budget.account_count == 0
    assert results[0] == results[1] == results[2]
    assert b"".join(pcm for _, pcm in results[0][1]) == b"ab" * 512 + b"cd" * 512
    records = [
        r for r in caplog.records if getattr(r, "profile_event", "") == "buffered_flush_completed"
    ]
    assert len(records) == 1 and records[0].sample_end == 1024
    preroll = next(
        r for r in caplog.records if getattr(r, "profile_event", "") == "preroll_flush_completed"
    )
    assert preroll.sample_end == 512
    assert not any(getattr(r, "profile_event", "") == "endpoint_detected" for r in caplog.records)
    assert any(getattr(r, "profile_event", "") == "utterance_input_sealed" for r in caplog.records)


@pytest.mark.asyncio
async def test_acoustic_endpoint_is_distinct_from_session_sealing(caplog):
    """VAD endpoint records use the final real sample boundary, unlike end_session sealing."""
    metrics, events = GatewayMetrics(), []
    profile = LatencyProfiler("trace", metrics)
    budget = AudioBudget(32000, 32000, profiler=profile)
    audio = AudioPipeline(budget.open_session("s"))
    pipeline = SpeechPipeline(
        audio,
        ScriptedVad([0.9, 0.1]),
        GatewaySettings(endpoint_silence_ms=32),
        FakeAllocator(),
        events.append,
    )
    try:
        with caplog.at_level(logging.INFO):
            await pipeline.receive_audio(b"ab" * 1024)
            await pipeline.finish()
        endpoints = [
            r for r in caplog.records if getattr(r, "profile_event", "") == "endpoint_detected"
        ]
        assert len(endpoints) == 1
        assert endpoints[0].sample_end == 1024
        assert endpoints[0].boundary_reason == "vad"
        assert observations(metrics, "endpoint_to_final")[0] == 1
        assert observations(metrics, "sealed_to_final")[0] == 0
    finally:
        await pipeline.aclose()
    assert budget.used_bytes == budget.account_count == 0


@pytest.mark.asyncio
async def test_native_vad_timestamps_survive_waiter_cancellation(caplog):
    """Native completion still records its timings after a session waiter is cancelled."""
    metrics = GatewayMetrics()
    profile = LatencyProfiler("trace", metrics)
    model = PipelineVadModel(asyncio.get_running_loop())
    owner = await VadCoordinator.create(model.load, profiler=profile)
    budget = AudioBudget(32000, 32000, profiler=profile)
    audio = AudioPipeline(budget.open_session("s"))
    session = await owner.open_session("s")
    audio.push(b"ab" * 512)
    frame = audio.pop_frame()
    model.gate.clear()
    try:
        with caplog.at_level(logging.INFO):
            task = asyncio.create_task(session.probability(frame))
            await model.entered.wait()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            model.gate.set()
            await session.aclose()
        records = {r.profile_event: r for r in caplog.records if hasattr(r, "profile_event")}
        assert (
            records["vad_submitted"].profile_time_ns
            <= records["vad_execution_started"].profile_time_ns
        )
        assert (
            records["vad_execution_started"].profile_time_ns
            <= records["vad_execution_completed"].profile_time_ns
        )
        assert records["vad_execution_completed"].frame_sequence == 0
        assert observations(metrics, "vad_queue")[0] == 1
        assert observations(metrics, "vad_execution")[0] == 1
    finally:
        model.gate.set()
        frame.close()
        await owner.aclose()
        audio.close()
    assert budget.used_bytes == budget.account_count == owner.outstanding_jobs == 0


@pytest.mark.asyncio
async def test_websocket_receipt_uses_source_offsets(caplog):
    """Receipt timestamps describe application socket reads, before frame assembly."""
    messages = iter(
        [
            {"type": "websocket.receive", "bytes": b"ab" * 320},
            {"type": "websocket.receive", "bytes": b"cd" * 192},
            {"type": "websocket.disconnect"},
        ]
    )

    async def receive():
        return next(messages)

    async def send(_text):
        pass

    profile = LatencyProfiler("trace")
    manager = SimpleNamespace(settings=GatewaySettings(), metrics=None, profiler=profile)
    connection = WebSocketSession(SimpleNamespace(receive=receive, send_text=send), manager)
    connection.identity = "session"
    with caplog.at_level(logging.INFO):
        await connection.next_message()
        await connection.next_message()
        with pytest.raises(ClientDisconnected):
            await connection.next_message()
    records = [
        r for r in caplog.records if getattr(r, "profile_event", "") == "websocket_audio_received"
    ]
    assert [(r.sample_start, r.sample_end) for r in records] == [(0, 320), (320, 512)]
    assert all(r.session_id == "session" for r in records)


@pytest.mark.asyncio
async def test_grpc_acceptance_and_transcript_boundaries(caplog):
    """Real loopback gRPC retains protocol order while recording allocation and responses."""
    server = await WorkerFixture().start()
    pool = WorkerChannelPool(2)
    metrics = GatewayMetrics()
    profile = LatencyProfiler("trace", metrics)
    client = GrpcWorkerClient(pool, profiler=profile)
    try:
        with caplog.at_level(logging.INFO):
            call = await client.allocate(server.endpoint, "u", AudioFormat(), 4)
            events = call.events()
            assert (await anext(events)).kind == "accepted"
            await call.send_audio(0, b"\0\0" * 320)
            assert (await anext(events)).kind == "partial"
            await call.finish(1)
            assert [event.kind async for event in events] == ["final"]
        records = [r for r in caplog.records if hasattr(r, "profile_event")]
        assert [r.profile_event for r in records] == [
            "allocate_write_started",
            "allocate_write_completed",
            "acceptance_received",
            "worker_partial_received",
            "worker_final_received",
        ]
        assert all(r.utterance_id == "u" for r in records)
        assert observations(metrics, "allocate_write")[0] == 1
        assert observations(metrics, "acceptance_wait")[0] == 1
    finally:
        await pool.aclose()
        await server.aclose()


@pytest.mark.asyncio
async def test_failed_audio_write_never_records_flush_completion(caplog):
    """A rejected write cannot masquerade as a successfully drained pre-roll buffer."""
    metrics, events = GatewayMetrics(), []
    profile = LatencyProfiler("trace", metrics)
    budget = AudioBudget(32000, 32000, profiler=profile)
    audio = AudioPipeline(budget.open_session("s"))
    allocator = FakeAllocator()

    def reject(call):
        call.write_error = RuntimeError("write failed")

    allocator.configure = reject
    pipeline = SpeechPipeline(
        audio, ScriptedVad([0.9]), GatewaySettings(), allocator, events.append
    )
    try:
        with caplog.at_level(logging.INFO):
            await pipeline.receive_audio(b"ab" * 512)
            await eventually(lambda: any(event["type"] == "error" for event in events))
            await pipeline.finish()
        assert observations(metrics, "preroll_flush")[0] == 0
        assert observations(metrics, "buffered_flush")[0] == 0
        assert any(getattr(r, "profile_event", "") == "utterance_failed" for r in caplog.records)
        assert next(iter(allocator.calls.values())).writes == []
    finally:
        await pipeline.aclose()
    assert budget.used_bytes == budget.account_count == 0
