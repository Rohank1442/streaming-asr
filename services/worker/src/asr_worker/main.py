"""Parse worker command-line options and start the standalone process.

Configure structured logging and WorkerSettings, then hand startup and
shutdown to bootstrap.serve().
"""

import argparse
import asyncio
import json
import logging
from pathlib import Path
from time import perf_counter

from asr_worker.bootstrap import serve
from asr_worker.config import (
    DEFAULT_BATCH_POLICY,
    DEFAULT_MAX_PENDING_AUDIO_MS,
    DEFAULT_SHUTDOWN_GRACE_SECONDS,
    WorkerSettings,
)
from asr_worker.log_context import worker_instance_id
from asr_worker.model_profiles import (
    DEFAULT_WORKER_MODEL_DIR,
    DEFAULT_WORKER_MODEL_PROFILE,
    MODEL_PROFILES,
)
from asr_worker.scheduling.batch_policy import FifoBatchPolicy


class JsonFormatter(logging.Formatter):
    # Render one log record as JSON with source, thread, worker identity, and flow-specific fields
    # so a request can be traced across worker modules.
    def format(self, record: logging.LogRecord) -> str:
        values = {
            "monotonic_seconds": perf_counter(),
            "process_id": record.process,
            "timestamp": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "source": f"{record.module}.{record.funcName}:{record.lineno}",
            "thread": record.threadName,
            "message": record.getMessage(),
        }
        instance_id = getattr(record, "instance_id", worker_instance_id.get())
        if instance_id is not None:
            values["instance_id"] = instance_id
        for field in (
            "model_profile",
            "model_directory",
            "model_files",
            "event",
            "allocation_diagnostic",
            "utterance_id",
            "utterance_ids",
            "chunk_sequence",
            "expected_chunk_count",
            "pending_audio_bytes",
            "ready_queue_depth",
            "batch_size",
            "active_batch_size",
            "execution_seconds",
            "occupied_slots",
            "outcome",
            "operation",
            "ready",
            "text_length",
            "audio_bytes",
            "chunk_count",
            "state",
            "capacity",
            "max_batch_size",
            "batch_wait_ms",
            "max_pending_audio_ms",
            "status_code",
            "reason",
            "lease_id",
            "ttl_seconds",
        ):
            if hasattr(record, field):
                values[field] = getattr(record, field)
        if record.exc_info:
            values["exception"] = self.formatException(record.exc_info)
        return json.dumps(values)


# Parse worker CLI options, configure structured logging, validate settings, and launch bootstrap.
# Return an exit code for startup failure or shutdown.
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument(
        "--model-profile", choices=tuple(MODEL_PROFILES), default=DEFAULT_WORKER_MODEL_PROFILE
    )
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--bind-host", default=argparse.SUPPRESS)
    parser.add_argument("--advertise-address", default=argparse.SUPPRESS)
    parser.add_argument("--capacity", type=int, default=1)
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=DEFAULT_BATCH_POLICY.max_batch_size,
        help="maximum ready streams per decode call (default: %(default)s)",
    )
    parser.add_argument(
        "--batch-wait-ms",
        type=float,
        default=DEFAULT_BATCH_POLICY.batch_wait_ms,
        help="maximum intentional wait to form a batch in milliseconds (default: %(default)s)",
    )
    parser.add_argument("--max-audio-seconds", type=int, default=60)
    parser.add_argument(
        "--max-pending-audio-ms",
        type=int,
        default=DEFAULT_MAX_PENDING_AUDIO_MS,
        help="maximum queued audio per utterance in milliseconds (default: %(default)s)",
    )
    parser.add_argument("--inactivity-seconds", type=float, default=5.0)
    parser.add_argument("--finalization-seconds", type=float, default=2.0)
    parser.add_argument(
        "--shutdown-grace-seconds", type=float, default=DEFAULT_SHUTDOWN_GRACE_SECONDS
    )
    parser.add_argument(
        "--etcd-endpoint",
        default=argparse.SUPPRESS,
        help="etcd v3 HTTP(S) endpoint, for example http://127.0.0.1:2379",
    )
    parser.add_argument("--etcd-lease-ttl-seconds", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--etcd-renew-interval-seconds", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--etcd-request-timeout-seconds", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--watchdog-interval-seconds", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--inference-stall-seconds", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--metrics-port", type=int, help="enable loopback HTTP /metrics")
    parser.add_argument("--allocation-diagnostics", action="store_true")
    parser.add_argument(
        "--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO"
    )
    args = vars(parser.parse_args())
    if args["model_dir"] is None:
        args["model_dir"] = (
            DEFAULT_WORKER_MODEL_DIR.parent / MODEL_PROFILES[args["model_profile"]].directory
        )
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=args.pop("log_level"), handlers=[handler])
    try:
        batch_policy = FifoBatchPolicy(args.pop("max_batch_size"), args.pop("batch_wait_ms"))
        asyncio.run(serve(WorkerSettings(**args, batch_policy=batch_policy)))
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        logging.getLogger(__name__).error(
            "worker failed: %s", exc, extra={"event": "worker_startup_failed"}
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
