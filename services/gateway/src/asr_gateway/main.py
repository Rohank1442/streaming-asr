"""Start the gateway health/lifecycle foundation from validated configuration.

Read explicit YAML plus ASR_GATEWAY_ overrides, configure structured logs and
start Uvicorn. G1 deliberately reports not ready until later dependency adapters
are integrated; it has no recognition WebSocket route yet.
"""

import argparse
import json
import logging
import math
from pathlib import Path

import uvicorn

from asr_gateway.bootstrap import create_app
from asr_gateway.config import load_settings


class JsonFormatter(logging.Formatter):
    # Render process identity and state transitions without dumping request/audio data.
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for name in ("event", "gateway_instance_id", "state", "ready", "reasons"):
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
        uvicorn.run(
            create_app(settings),
            host=settings.host,
            port=settings.port,
            log_config=None,
            access_log=False,
            timeout_graceful_shutdown=math.ceil(settings.shutdown_grace_seconds),
        )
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
