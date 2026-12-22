"""Check VAD interval arithmetic and bounded aggregation without native models."""

import pytest

from asr_gateway.vad_diagnostics import VadDiagnostics


def test_disabled_diagnostics_do_not_accumulate() -> None:
    diagnostics = VadDiagnostics()
    diagnostics.observe([1, 2, 3, 4, 5], 6)
    assert diagnostics.take()["completed_frames"] == 0


def test_diagnostics_split_queue_wall_cpu_and_resume_and_reset() -> None:
    diagnostics = VadDiagnostics()
    diagnostics.enabled = True
    # Submission/start/end are wall timestamps; the final two values are thread CPU timestamps.
    diagnostics.observe([1.0, 1.02, 1.03, 7.0, 7.002], 1.034)
    window = diagnostics.take()
    assert window["completed_frames"] == 1
    assert window["executor_wait_mean_ms"] == pytest.approx(20)
    assert window["execution_wall_mean_ms"] == pytest.approx(10)
    assert window["thread_cpu_mean_ms"] == pytest.approx(2)
    assert window["resume_mean_ms"] == pytest.approx(4)
    assert diagnostics.take()["completed_frames"] == 0


def test_diagnostics_keep_window_maxima_separate_from_means() -> None:
    diagnostics = VadDiagnostics()
    diagnostics.enabled = True
    diagnostics.observe([0, 0.01, 0.012, 0, 0.001], 0.014)
    diagnostics.observe([1, 1.03, 1.034, 0, 0.002], 1.04)
    window = diagnostics.take()
    assert window["executor_wait_mean_ms"] == pytest.approx(20)
    assert window["executor_wait_max_ms"] == pytest.approx(30)
    assert window["resume_mean_ms"] == pytest.approx(4)
