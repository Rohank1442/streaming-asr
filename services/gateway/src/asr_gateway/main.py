"""Start the gateway lifecycle and WebSocket session protocol from validated settings.

Read explicit YAML plus ASR_GATEWAY_ overrides, configure structured logs and
start Uvicorn with the real native VAD, registry, scheduler and worker pipeline.
Model prerequisites fail clearly; discovery/status determine live readiness.
"""

import argparse
import json
import logging
import math
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import uvicorn

from asr_gateway.bootstrap import create_production_app
from asr_gateway.config import load_settings
from asr_gateway.infrastructure.vad.silero import MODEL_REVISION, MODEL_SHA256
from asr_gateway.server import GatewayServer


class JsonFormatter(logging.Formatter):
    # Render process identity and state transitions without dumping request/audio data.
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "monotonic_seconds": perf_counter(),
            "process_id": record.process,
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for name in (
            "event",
            "gateway_instance_id",
            "state",
            "ready",
            "reasons",
            "session_id",
            "utterance_id",
            "active_sessions",
            "error_code",
            "audio_bytes",
            "audio_pressure",
            "vad_diagnostic",
            "loop_diagnostic",
            "allocation_diagnostic",
            "event_loop_thread_id",
            "sample_start",
            "profile_event",
            "profile_time_ns",
            "clock_domain",
            "duration_ns",
            "profile_stage",
            "profile_limit",
            "frame_sequence",
            "result_sequence",
            "queue_samples",
            "write_outcome",
            "event_kind",
            "boundary_reason",
            "sample_end",
            "retained_audio_bytes",
            "aggregate_audio_bytes",
            "requested_audio_bytes",
            "session_audio_limit_bytes",
            "aggregate_audio_limit_bytes",
            "vad_jobs",
            "max_vad_jobs",
            "speech_probability",
            "thread_name",
            "component",
            "operation",
            "attempt_id",
            "worker_instance_id",
            "finish_pending",
            "sequence",
            "silence_samples",
            "suppressed",
            "owned_utterances",
            "worker_address",
            "channel_count",
            "channel_references",
            "forwarded_chunks",
            "grpc_status",
            "discovery_revision",
            "discovery_synchronized",
            "worker_count",
            "reason",
            "poll_generation",
            "poll_serial",
            "status_applied",
            "status_age_ms",
            "occupied_slots",
            "capacity",
            "attempt_number",
            "allocation_remaining_ms",
            "attempt_elapsed_ms",
            "allocation_elapsed_ms",
            "allocation_jobs",
            "eligible_workers",
            "audio_forwarded",
            "configuration",
            "versions",
            "vad_model_revision",
            "vad_model_sha256",
        ):
            if hasattr(record, name):
                payload[name] = getattr(record, name)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


# Provide one process entry point for editable installs, uv run and direct python -m use.
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="explicit gateway YAML configuration")
    args = parser.parse_args()
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    try:
        settings = load_settings(args.config)
        logging.getLogger().setLevel(settings.log_level)
        logging.getLogger(__name__).info(
            "validated gateway configuration and installed versions",
            extra={
                "event": "gateway_configuration",
                "configuration": settings.model_dump(mode="json"),
                "vad_model_revision": MODEL_REVISION,
                "vad_model_sha256": MODEL_SHA256,
                "versions": {
                    "python": platform.python_version(),
                    **{
                        package: version(package)
                        for package in (
                            "asr-gateway",
                            "fastapi",
                            "uvicorn",
                            "grpcio",
                            "protobuf",
                            "onnxruntime",
                            "numpy",
                            "httpx",
                            "websockets",
                        )
                    },
                },
            },
        )
        app = create_production_app(settings)
        config = uvicorn.Config(
            app,
            host=settings.host,
            port=settings.port,
            log_config=None,
            access_log=False,
            timeout_graceful_shutdown=math.ceil(settings.shutdown_grace_seconds),
            ws="websockets",
            ws_max_size=max(3200, settings.max_control_bytes),
            ws_max_queue=settings.max_inbound_messages,
            ws_per_message_deflate=False,
        )
        GatewayServer(config, app).run()
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        logging.getLogger(__name__).error(
            "gateway startup failed: %s", exc, extra={"event": "gateway_startup_failed"}
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
