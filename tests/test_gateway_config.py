"""Check gateway configuration precedence and resource/deadline invariants."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from asr_gateway.config import GatewaySettings, load_settings
from pydantic import ValidationError


class GatewayConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(patch.dict(os.environ, {}, clear=True))

    def test_adopted_defaults_and_immutability(self) -> None:
        settings = GatewaySettings()
        self.assertEqual((settings.vad_threads, settings.vad_frame_samples), (2, 512))
        self.assertEqual(settings.vad_batch_size, 1)
        self.assertEqual(
            (settings.client_chunk_samples, settings.worker_packet_max_samples), (320, 320)
        )
        self.assertEqual(settings.max_outstanding_utterances_per_session, 2)
        self.assertEqual(settings.max_session_audio_bytes, 32000)
        self.assertEqual(settings.max_pending_audio_bytes, 1024000)
        self.assertEqual(
            (settings.max_allocation_retries, settings.allocation_timeout_ms), (2, 200)
        )
        self.assertIsNone(settings.vad_model_path)
        self.assertEqual(GatewaySettings(host="::1").host, "::1")
        with self.assertRaises(ValidationError):
            settings.port = 9000

    def test_environment_overrides_yaml_and_defaults(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "gateway.yaml"
            path.write_text("port: 8100\nvad_threads: 3\n", encoding="utf-8")
            os.environ["ASR_GATEWAY_PORT"] = "8200"
            settings = load_settings(path)
        self.assertEqual(settings.port, 8200)
        self.assertEqual(settings.vad_threads, 3)
        self.assertEqual(settings.max_vad_jobs, 32)

    def test_vad_diagnostics_accepts_boolean_without_weakening_numeric_validation(self) -> None:
        self.assertFalse(GatewaySettings().vad_diagnostics)
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                self.assertEqual(GatewaySettings(vad_diagnostics=enabled).vad_diagnostics, enabled)
                with TemporaryDirectory() as directory:
                    path = Path(directory) / "gateway.yaml"
                    path.write_text(f"vad_diagnostics: {str(enabled).lower()}\n", encoding="utf-8")
                    self.assertEqual(load_settings(path).vad_diagnostics, enabled)
        with patch.dict(os.environ, {"ASR_GATEWAY_VAD_DIAGNOSTICS": "true"}):
            self.assertTrue(GatewaySettings().vad_diagnostics)
        with self.assertRaises(ValidationError):
            GatewaySettings(vad_diagnostics=True, vad_threads=True)

    def test_vad_batch_size_is_bounded_and_independent_of_analysis_frame(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "gateway.yaml"
            path.write_text("vad_batch_size: 2\n", encoding="utf-8")
            self.assertEqual(load_settings(path).vad_batch_size, 2)
            with patch.dict(os.environ, {"ASR_GATEWAY_VAD_BATCH_SIZE": "4"}):
                settings = load_settings(path)
                self.assertEqual(settings.vad_batch_size, 4)
                self.assertEqual((settings.vad_frame_samples, settings.max_vad_jobs), (512, 32))
        for value in (0, -1, 5, True, 1.5, "invalid"):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                GatewaySettings(vad_batch_size=value)

    def test_loop_diagnostics_is_opt_in_and_accepts_yaml_booleans(self) -> None:
        self.assertFalse(GatewaySettings().loop_diagnostics)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "gateway.yaml"
            for enabled in (False, True):
                path.write_text(f"loop_diagnostics: {str(enabled).lower()}\n", encoding="utf-8")
                self.assertEqual(load_settings(path).loop_diagnostics, enabled)
        with self.assertRaises(ValidationError):
            GatewaySettings(loop_diagnostics=True, vad_threads=True)

    def test_allocation_diagnostics_is_opt_in(self) -> None:
        self.assertFalse(GatewaySettings().allocation_diagnostics)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "gateway.yaml"
            path.write_text("allocation_diagnostics: true\n", encoding="utf-8")
            self.assertTrue(load_settings(path).allocation_diagnostics)
        with patch.dict(os.environ, {"ASR_GATEWAY_ALLOCATION_DIAGNOSTICS": "true"}):
            self.assertTrue(GatewaySettings().allocation_diagnostics)
        with self.assertRaises(ValidationError):
            GatewaySettings(allocation_diagnostics=True, vad_threads=True)

    # The packet cap is independent of both ingress and VAD framing, including YAML/env overrides.
    def test_worker_packet_cap_can_be_overridden_independently(self) -> None:
        for cap in (1, 320, 512, 1536, 1600):
            with self.subTest(cap=cap):
                settings = GatewaySettings(worker_packet_max_samples=cap)
                self.assertEqual(settings.worker_packet_max_samples, cap)
                self.assertEqual(
                    (settings.client_chunk_samples, settings.vad_frame_samples), (320, 512)
                )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "gateway.yaml"
            path.write_text("worker_packet_max_samples: 512\n", encoding="utf-8")
            self.assertEqual(load_settings(path).worker_packet_max_samples, 512)
            os.environ["ASR_GATEWAY_WORKER_PACKET_MAX_SAMPLES"] = "1600"
            self.assertEqual(load_settings(path).worker_packet_max_samples, 1600)

    def test_client_chunk_override_keeps_worker_and_vad_settings_independent(self) -> None:
        settings = GatewaySettings(client_chunk_samples=512, worker_packet_max_samples=1536)
        self.assertEqual(
            (
                settings.client_chunk_samples,
                settings.worker_packet_max_samples,
                settings.vad_frame_samples,
            ),
            (512, 1536, 512),
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "gateway.yaml"
            path.write_text("client_chunk_samples: 512\n", encoding="utf-8")
            self.assertEqual(load_settings(path).client_chunk_samples, 512)
            os.environ["ASR_GATEWAY_CLIENT_CHUNK_SAMPLES"] = "320"
            self.assertEqual(load_settings(path).client_chunk_samples, 320)
        os.environ.pop("ASR_GATEWAY_CLIENT_CHUNK_SAMPLES")
        for value in (0, -1, 640, 1600, True, 512.5, "invalid"):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                GatewaySettings(client_chunk_samples=value)

    def test_96ms_ingress_keeps_32ms_analysis_and_independent_egress_cap(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "gateway.yaml"
            path.write_text(
                "client_chunk_samples: 1536\nworker_packet_max_samples: 512\n", encoding="utf-8"
            )
            settings = load_settings(path)
            self.assertEqual(
                (
                    settings.client_chunk_samples,
                    settings.vad_frame_samples,
                    settings.worker_packet_max_samples,
                ),
                (1536, 512, 512),
            )
        with patch.dict(os.environ, {"ASR_GATEWAY_CLIENT_CHUNK_SAMPLES": "1536"}):
            settings = GatewaySettings()
            self.assertEqual(settings.client_chunk_samples, 1536)
            self.assertEqual(settings.worker_packet_max_samples, 320)

    def test_invalid_worker_packet_caps_are_rejected(self) -> None:
        for cap in (0, -1, 1601, True, 512.5, "invalid"):
            with self.subTest(cap=cap), self.assertRaises(ValidationError):
                GatewaySettings(worker_packet_max_samples=cap)

    def test_invalid_limits_addresses_and_deadlines(self) -> None:
        cases = [
            {"port": 0},
            {"port": True},
            {"max_sessions": 1.5},
            {"max_terminal_utterances": 0},
            {"max_allocation_jobs": 0},
            {"observability_interval_seconds": 0},
            {"discovery_request_seconds": 0},
            {"discovery_watch_seconds": float("inf")},
            {"discovery_retry_seconds": -1},
            {"max_discovery_response_bytes": 0},
            {"worker_write_seconds": 0},
            {"vad_intra_op_threads": 0},
            {"vad_inter_op_threads": True},
            {"sample_rate_hz": 8000},
            {"vad_frame_samples": 320},
            {"max_vad_operations_per_session": 2},
            {"max_allocation_retries": -1},
            {"max_session_audio_bytes": 32001},
            {"max_session_audio_bytes": 1000},
            {"max_pending_audio_bytes": 100},
            {"shutdown_grace_seconds": float("nan")},
            {"finalization_seconds": float("inf")},
            {"inactivity_seconds": 0},
            {"offset_probability": 0.7},
            {"onset_probability": float("nan")},
            {"acceptance_timeout_ms": 300},
            {"status_max_age_ms": 100},
            {"etcd_endpoint": "http://localhost"},
            {"etcd_endpoint": "http://user:pass@localhost:2379"},
            {"etcd_endpoint": "http://localhost:2379/unexpected"},
            {"etcd_endpoint": "http://localhost:99999"},
            {"discovery_prefix": "workers"},
            {"host": "bad host"},
            {"host": "localhost:8000"},
            {"host": "http://localhost"},
            {"vad_model_path": Path("does-not-exist.onnx")},
        ]
        for values in cases:
            with self.subTest(values=values), self.assertRaises(ValidationError):
                GatewaySettings(**values)

    def test_unknown_yaml_bad_shape_missing_file_and_parse_error(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "gateway.yaml"
            with self.assertRaises(ValueError):
                load_settings(path)
            for text in ("port_typo: 9000", "[8000, 9000]", "port: [", "port: false", "1: 2"):
                path.write_text(text, encoding="utf-8")
                with self.subTest(text=text), self.assertRaises(ValueError):
                    load_settings(path)
            path.write_text("", encoding="utf-8")
            self.assertEqual(load_settings(path), GatewaySettings())

    def test_invalid_environment_does_not_fall_back_to_valid_yaml(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "gateway.yaml"
            path.write_text("port: 8100", encoding="utf-8")
            os.environ["ASR_GATEWAY_PORT"] = "not-a-port"
            with self.assertRaises(ValidationError):
                load_settings(path)

    def test_baseline_audio_values_can_be_supplied_by_environment(self) -> None:
        os.environ.update(
            ASR_GATEWAY_SAMPLE_RATE_HZ="16000",
            ASR_GATEWAY_CHANNELS="1",
            ASR_GATEWAY_CLIENT_CHUNK_SAMPLES="320",
            ASR_GATEWAY_VAD_FRAME_SAMPLES="512",
            ASR_GATEWAY_MAX_VAD_OPERATIONS_PER_SESSION="1",
        )
        self.assertEqual(load_settings(), GatewaySettings())
        os.environ["ASR_GATEWAY_VAD_FRAME_SAMPLES"] = "320"
        with self.assertRaises(ValidationError):
            load_settings()
