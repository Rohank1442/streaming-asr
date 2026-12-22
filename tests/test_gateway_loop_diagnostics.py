"""Verify opt-in loop timings with deterministic clocks and structured logging."""

import json
import logging
from threading import get_native_id

import pytest
from asr_gateway.loop_diagnostics import LoopDiagnostics
from asr_gateway.main import JsonFormatter


def test_disabled_diagnostics_do_not_read_clocks() -> None:
    def forbidden() -> int:
        raise AssertionError("disabled diagnostics read a clock")

    diagnostics = LoopDiagnostics(wall_clock=forbidden, cpu_clock=forbidden)
    with diagnostics.measure("unused"):
        pass


def test_window_totals_nested_spans_exceptions_and_reset() -> None:
    wall, cpu = 0, 0
    diagnostics = LoopDiagnostics(wall_clock=lambda: wall, cpu_clock=lambda: cpu)
    diagnostics.start()
    assert diagnostics.thread_id == get_native_id()
    with diagnostics.measure("audio"):
        wall += 20_000_000
        cpu += 10_000_000
        with diagnostics.measure("nested"):
            wall += 10_000_000
            cpu += 5_000_000
    with pytest.raises(ValueError), diagnostics.measure("audio"):
        wall += 10_000_000
        cpu += 5_000_000
        raise ValueError("failed operation still counts")
    # Simulate work outside measured spans and then idle time.
    wall, cpu = 1_000_000_000, 100_000_000
    window = diagnostics.take()
    assert window["window_seconds"] == 1
    assert window["event_loop_cpu_ms"] == 100
    assert window["event_loop_cpu_percent"] == 10
    assert window["unattributed_cpu_ms"] == 80
    assert window["operations"] == {
        "audio": {
            "calls": 2, "calls_per_second": 2,
            "wall_total_ms": 40, "wall_mean_ms": 20, "wall_max_ms": 30,
            "cpu_total_ms": 20, "cpu_mean_ms": 10, "cpu_max_ms": 15,
        }
    }
    wall += 1_000_000_000
    assert diagnostics.take()["operations"] == {}


def test_formatter_preserves_loop_diagnostics() -> None:
    record = logging.makeLogRecord({
        "msg": "loop timings",
        "event": "gateway_loop_diagnostics",
        "event_loop_thread_id": 123,
        "loop_diagnostic": {"operations": {}},
    })
    payload = json.loads(JsonFormatter().format(record))
    assert payload["event_loop_thread_id"] == 123
    assert payload["loop_diagnostic"] == {"operations": {}}
