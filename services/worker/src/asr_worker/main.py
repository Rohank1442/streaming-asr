"""Worker entry point for local development."""

import argparse
import asyncio
import json
import logging
from pathlib import Path

from asr_worker.bootstrap import serve
from asr_worker.config import DEFAULT_MAX_PENDING_AUDIO_MS, WorkerSettings


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        values = {
            "timestamp": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "utterance_id"):
            values["utterance_id"] = record.utterance_id
        for field in ("chunk_sequence", "expected_chunk_count"):
            if hasattr(record, field):
                values[field] = getattr(record, field)
        if record.exc_info:
            values["exception"] = self.formatException(record.exc_info)
        return json.dumps(values)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--capacity", type=int, default=1)
    parser.add_argument("--max-audio-seconds", type=int, default=60)
    parser.add_argument(
        "--max-pending-audio-ms",
        type=int,
        default=DEFAULT_MAX_PENDING_AUDIO_MS,
        help="maximum queued audio per utterance in milliseconds (default: %(default)s)",
    )
    parser.add_argument("--inactivity-seconds", type=float, default=5.0)
    parser.add_argument("--finalization-seconds", type=float, default=2.0)
    parser.add_argument("--shutdown-grace-seconds", type=float, default=10.0)
    args = parser.parse_args()
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler])
    try:
        asyncio.run(serve(WorkerSettings(**vars(args))))
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        logging.getLogger(__name__).error("worker startup failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
