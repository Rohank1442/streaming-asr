"""Check benchmark timing math, evidence validity, protocol failures and deployed loopback flow."""

import asyncio
import json
import os
import sys
import tempfile
import threading
import unittest
import wave
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import grpc
from asr_contracts.v1 import recognition_pb2 as pb
from gateway_network_fixture import NetworkGateway
from websockets.asyncio.server import serve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from benchmark_gateway import Settings, run, summarize  # noqa: E402
from gateway_benchmark.clients import Measurement, direct_session, gateway_session  # noqa: E402
from gateway_benchmark.observations import (  # noqa: E402
    Gauge,
    counter_delta,
    histograms,
    parse_metrics,
    process_sample,
)
from gateway_benchmark.workload import (  # noqa: E402
    Clip,
    Program,
    load_clip,
    pace,
    percentiles,
    word_errors,
)


# Make a tiny real WAV so integration exercises container parsing and tail sample preservation.
def write_clip(path: Path) -> bytes:
    pcm = b"ab" * 717
    with wave.open(str(path), "wb") as source:
        source.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        source.writeframes(pcm)
    (path.parent / "trans.txt").write_text(path.name + " hello world\n")
    return pcm


class BenchmarkMathTests(unittest.TestCase):
    # Shared PCM and generated silence must preserve every real sample and short tail.
    def test_exact_program_samples_and_offsets(self) -> None:
        clip = Clip(Path("fixture.wav"), b"ab" * 717, "hash", None)
        program = Program(clip, cycles=2, leading_seconds=0.003, silence_seconds=0.004)
        chunks = list(program.chunks())
        reconstructed = b"".join(pcm for _, pcm in chunks)
        self.assertEqual(reconstructed, bytes(96) + (clip.pcm + bytes(128)) * 2)
        self.assertEqual(len(reconstructed) // 2, program.samples)
        for index, (offset, pcm) in enumerate(chunks):
            self.assertEqual(offset, sum(len(p) // 2 for _, p in chunks[:index]))
            self.assertLessEqual(len(pcm), 640)

    def test_32ms_program_preserves_pcm_and_reduces_message_count(self) -> None:
        clip = Clip(Path("wav"), b"ab" * 1717, "hash", None)
        baseline = Program(clip, cycles=2, leading_seconds=0.025, silence_seconds=0.03)
        candidate = replace(baseline, chunk_samples=512)
        old, new = list(baseline.chunks()), list(candidate.chunks())
        self.assertEqual(b"".join(p for _, p in old), b"".join(p for _, p in new))
        self.assertEqual(baseline.seconds, candidate.seconds)
        self.assertLess(len(new), len(old))
        cursor = 0
        for offset, pcm in new:
            self.assertEqual(offset, cursor)
            self.assertLessEqual(len(pcm), 1024)
            cursor += len(pcm) // 2
        self.assertEqual(cursor, candidate.samples)
        for bad in (0, 640, True, 512.0):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replace(candidate, chunk_samples=bad)

    def test_96ms_program_preserves_every_sample_and_short_segment_boundaries(self) -> None:
        clip = Clip(Path("wav"), b"ab" * 1717, "hash", None)
        baseline = Program(
            clip, cycles=2, leading_seconds=0.025, silence_seconds=0.03, chunk_samples=512
        )
        candidate = replace(baseline, chunk_samples=1536)
        old, new = list(baseline.chunks()), list(candidate.chunks())
        self.assertEqual(b"".join(p for _, p in old), b"".join(p for _, p in new))
        self.assertEqual(baseline.seconds, candidate.seconds)
        self.assertLess(len(new), len(old))
        cursor = 0
        for offset, pcm in new:
            self.assertEqual(offset, cursor)
            self.assertLessEqual(len(pcm), 3072)
            cursor += len(pcm) // 2
        self.assertEqual(cursor, candidate.samples)

    # Ground truth must be explicit and internally valid, including NaN rejection.
    def test_wav_reference_and_annotation_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.wav"
            pcm = write_clip(path)
            clip = load_clip(path, 0.001, 0.04)
            self.assertEqual(clip.pcm, pcm)
            self.assertEqual(clip.reference, "hello world")
            self.assertEqual(Program(clip, leading_seconds=0.25).annotated_onset, 0.251)
            self.assertIsNone(Program(replace(clip, speech_start=None)).annotated_onset)
            for start, end in ((0.01, None), (0.05, 0.01), (0, 10), (float("nan"), 0.04)):
                with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                    load_clip(path, start, end)

    # Empty percentiles stay absent; exact session quantiles use documented interpolation.
    def test_percentiles_and_weighted_word_errors(self) -> None:
        self.assertEqual(percentiles([]), {"count": 0})
        self.assertEqual(percentiles([1, 3])["p50"], 2)
        self.assertEqual(word_errors("one two", "one three four"), (2, 2))
        rows = [
            {
                "code": "ok",
                "input_seconds": 1,
                "finals": [],
                "word_errors": errors,
                "reference_words": words,
                "pacing_lag_max_seconds": 0,
                "pacing_lag_over_20ms": 0,
                "endpoint_to_final_seconds": [],
            }
            for errors, words in ((1, 1), (0, 9))
        ]
        self.assertEqual(summarize(rows, 2)["wer"], 0.1)

    # Do not turn a missing/restarted counter into negative work or difference a gauge.
    def test_counter_reset_and_missing_samples_are_invalid(self) -> None:
        before = parse_metrics(
            "# TYPE asr_worker_jobs_total counter\nasr_worker_jobs_total 5\n"
            "# TYPE asr_worker_depth gauge\nasr_worker_depth 4\n"
        )
        after = parse_metrics("# TYPE asr_worker_jobs_total counter\nasr_worker_jobs_total 1\n")
        delta, invalid = counter_delta(before, after)
        self.assertEqual(delta, {})
        self.assertEqual(invalid, ["asr_worker_jobs_total"])

    # Tail bounds must remain buckets; overflow/reset families cannot invent finite quantiles.
    def test_histogram_bounds_and_overflow(self) -> None:
        values = {
            "asr_worker_wait_count": 2,
            "asr_worker_wait_sum": 4,
            'asr_worker_wait_bucket{le="1"}': 1,
            'asr_worker_wait_bucket{le="+Inf"}': 2,
        }
        result = histograms(values)["asr_worker_wait"]
        self.assertEqual(result["p50_bucket_upper"], 1)
        self.assertIsNone(result["p95_bucket_upper"])
        del values["asr_worker_wait_sum"]
        self.assertEqual(histograms(values), {})

    # Online moments describe backlog growth without retaining one object per scrape.
    def test_backlog_slope(self) -> None:
        gauge = Gauge()
        for at in range(5):
            gauge.observe(at, 3 + 2 * at)
        self.assertEqual(gauge.result()["slope_per_second"], 2)
        self.assertEqual(gauge.result()["peak"], 11)

    # Reject accidental unlimited plans or silently inferred infrastructure evidence.
    def test_settings_bounds(self) -> None:
        deployment = {
            "evidence_kind": "deterministic_adapters",
            "workers": [{"address": "127.0.0.1:50051"}],
        }
        settings = Settings(Path("wav"), Path("output"), deployment, transport="direct")
        self.assertEqual(settings.chunk_samples, 320)
        self.assertEqual(
            replace(
                settings,
                deployment={**deployment, "gateway": {"settings": {"client_chunk_samples": 512}}},
            ).chunk_samples,
            512,
        )
        self.assertEqual(
            replace(
                settings,
                deployment={**deployment, "gateway": {"settings": {"client_chunk_samples": 1536}}},
                capture_paced=True,
            ).chunk_samples,
            1536,
        )
        with self.assertRaises(ValueError):
            replace(
                settings,
                deployment={**deployment, "gateway": {"settings": {"client_chunk_samples": 640}}},
            )
        # Count actual attempts, including warm-up, rather than always assuming comparison mode.
        self.assertEqual(
            replace(settings, levels=(10000,), scenarios=("burst",), warmup=0, waves=1).levels,
            (10000,),
        )
        for change in (
            {"levels": (2, 1)},
            {"levels": (0,)},
            {"waves": 0},
            {"sample_seconds": float("inf")},
            {"deployment": {}},
            {"levels": (10000,), "waves": 2},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(settings, **change)


class BenchmarkFlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_capture_pacing_waits_for_each_real_packet_end_not_nominal_full_size(
        self,
    ) -> None:
        clip = Clip(Path("wav"), b"ab" * 1663, "hash", None)
        for capture, expected in ((False, (0.0, 0.096)), (True, (0.096, 1663 / 16000))):
            program = Program(
                clip,
                leading_seconds=0,
                silence_seconds=0,
                chunk_samples=1536,
                capture_paced=capture,
            )
            measurement = Measurement(program)
            measurement.clock = lambda: 100.0
            deadlines, writes = [], []

            async def record_pace(due, clock):
                deadlines.append(due - 100.0)
                return 0.0

            async def write(pcm, sequence):
                writes.append((pcm, sequence))

            with patch("gateway_benchmark.clients.pace", record_pace):
                await measurement.send(write)
            self.assertEqual([sequence for _, sequence in writes], [0, 1])
            self.assertEqual(b"".join(pcm for pcm, _ in writes), clip.pcm)
            self.assertEqual(measurement.row["samples_sent"], 1663)
            self.assertEqual(len(deadlines), 3)
            for actual, due in zip(deadlines, (*expected, program.seconds), strict=True):
                self.assertAlmostEqual(actual, due)

    # A final hypothesis followed by non-OK must remain a failed request in benchmark results.
    async def test_direct_final_followed_by_error_is_not_success(self) -> None:
        # Serve the real wire contract with an intentionally unsuccessful terminal status.
        async def recognize(requests, context):
            allocated = await anext(requests)
            identity = allocated.allocate.utterance_id
            yield pb.RecognizeEvent(utterance_id=identity, accepted=pb.UtteranceAccepted())
            async for request in requests:
                if request.HasField("finish"):
                    break
            yield pb.RecognizeEvent(utterance_id=identity, final=pb.Transcript(text="hello"))
            await context.abort(grpc.StatusCode.INTERNAL, "test failure after final")

        server = grpc.aio.server()
        server.add_generic_rpc_handlers(
            (
                grpc.method_handlers_generic_handler(
                    "streaming_asr.worker.v1.RecognitionWorker",
                    {
                        "Recognize": grpc.stream_stream_rpc_method_handler(
                            recognize,
                            request_deserializer=pb.RecognizeRequest.FromString,
                            response_serializer=pb.RecognizeEvent.SerializeToString,
                        )
                    },
                ),
            )
        )
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        try:
            program = Program(
                Clip(Path("wav"), b"ab" * 32, "hash", "hello"), leading_seconds=0, silence_seconds=0
            )
            result = await direct_session(f"127.0.0.1:{port}", program, 2)
            self.assertEqual(result["code"], "INTERNAL")
            self.assertNotIn("word_errors", result)
        finally:
            await server.stop(0)

    # Cancellation must join a running OS query before the sampler can close its handle.
    async def test_process_probe_cancellation_retains_owner(self) -> None:
        started, release = threading.Event(), threading.Event()

        # Simulate a blocked OS query without inspecting another process.
        class Probe:
            def sample(self):
                started.set()
                release.wait(2)
                return (1.0, 32)

        task = asyncio.create_task(process_sample(Probe()))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            task.cancel()
            await asyncio.sleep(0)
            self.assertFalse(task.done())
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)

    # An earlier late wakeup must not shift the next absolute deadline by the same amount.
    async def test_pacing_does_not_accumulate_drift(self) -> None:
        now, requested = [0.0], []

        # Introduce a fixed scheduling delay to expose relative-sleep drift.
        async def sleep(seconds):
            requested.append(seconds)
            now[0] += seconds + 0.005

        await pace(0.02, lambda: now[0], sleep)
        await pace(0.04, lambda: now[0], sleep)
        self.assertAlmostEqual(requested[1], 0.015)
        self.assertAlmostEqual(now[0], 0.045)

    # A premature/foreign terminal response fails rather than counting a successful transcription.
    async def test_gateway_protocol_failure_is_recorded(self) -> None:
        # Serve an intentionally mismatched session ID through a real WebSocket.
        async def invalid(socket):
            await socket.recv()
            await socket.send(json.dumps({"type": "session_started", "session_id": "a"}))
            await socket.send(json.dumps({"type": "session_ended", "session_id": "b"}))
            await socket.wait_closed()

        async with serve(invalid, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            program = Program(
                Clip(Path("wav"), b"ab" * 320, "hash", None), leading_seconds=0, silence_seconds=0
            )
            row = await gateway_session(f"ws://127.0.0.1:{port}", program, 2)
            self.assertEqual(row["code"], "protocol_error")

    # Exercise all profiles and comparison transports against actual serving/network components.
    async def test_profiles_compare_and_cleanup(self) -> None:
        # This network workload uses normal runtime loop settings, not asyncio debug tracing.
        # Deadline policies have independent deterministic G7 checks.
        loop = asyncio.get_running_loop()
        previous_debug = loop.get_debug()
        loop.set_debug(False)
        gateway = await NetworkGateway().start()
        try:
            with tempfile.TemporaryDirectory() as directory:
                path, output = Path(directory) / "fixture.wav", Path(directory) / "report.json"
                write_clip(path)
                deployment = {
                    "evidence_kind": "deterministic_adapters",
                    "gateway": {
                        "url": gateway.url,
                        "metrics_url": f"http://127.0.0.1:{gateway.port}/metrics",
                        "pid": os.getpid(),
                        "settings": {"client_chunk_samples": 512},
                    },
                    "workers": [{"address": gateway.worker.endpoint.address}],
                }
                report = await run(
                    Settings(
                        path,
                        output,
                        deployment,
                        levels=(1, 2),
                        waves=2,
                        warmup=0,
                        leading_seconds=0,
                        silence_seconds=0,
                        soak_seconds=0.06,
                        sample_seconds=0.1,
                        timeout_seconds=8,
                        capture_paced=True,
                    )
                )
                self.assertEqual(report["status"], "completed", report.get("error"))
                self.assertEqual(len(report["cohorts"]), 20)
                self.assertEqual(report["workload"]["chunk_samples"], 512)
                self.assertEqual(report["workload"]["packet_pacing"], "capture_complete")
                # A successful 717-sample burst sends 512 + 205, not three 20 ms chunks.
                successful_burst = [
                    row
                    for c in report["cohorts"]
                    if c["scenario"] == "burst"
                    for row in c["sessions"]
                    if row["code"] == "ok"
                ]
                self.assertTrue(successful_burst)
                self.assertTrue(
                    all(
                        row["chunks_sent"] == 2 and row["samples_sent"] == 717
                        for row in successful_burst
                    )
                )
                self.assertTrue(all(c["cleanup"]["idle"] for c in report["cohorts"]))
                failed = [
                    (c["transport"], c["scenario"], row["code"], row.get("error"))
                    for c in report["cohorts"]
                    for row in c["sessions"]
                    if row["code"] != "ok"
                ]
                # Admission/discovery failures are valid benchmark observations, especially
                # under asyncio debug scheduling; client/protocol failures are not.
                self.assertTrue(
                    all(row[2] in ("UNAVAILABLE", "utterance_error") for row in failed), failed
                )
                for transport in ("direct", "gateway"):
                    self.assertTrue(
                        any(
                            c["transport"] == transport and c["summary"]["successful_sessions"]
                            for c in report["cohorts"]
                        )
                    )
                for c in report["cohorts"]:
                    failures = sum(c["summary"]["failures_by_code"].values())
                    self.assertEqual(
                        c["summary"]["successful_sessions"] + failures, len(c["sessions"])
                    )
                self.assertEqual(json.loads(output.read_text())["status"], "completed")
                self.assertTrue(
                    any(
                        "share a PID" in warning
                        for c in report["cohorts"]
                        for warning in c["warnings"]
                    )
                )
        finally:
            await gateway.aclose()
            loop.set_debug(previous_debug)

    # Unreachable infrastructure must leave a failure report and no invented successful baseline.
    async def test_failed_preflight_is_checkpointed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path, output = Path(directory) / "fixture.wav", Path(directory) / "report.json"
            write_clip(path)
            deployment = {
                "evidence_kind": "live_etcd",
                "etcd_endpoint": "http://127.0.0.1:1",
                "workers": [{"address": "127.0.0.1:1"}],
            }
            report = await run(Settings(path, output, deployment, transport="direct"))
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["cohorts"], [])
            self.assertEqual(json.loads(output.read_text())["status"], "failed")
