"""Check the diagnostic matrix, metrics, artifact gate and process safety without ASR."""

from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import pytest

from tools import diagnose_nemotron_accuracy as diagnostic
from tools import nemotron_runtime as runtime


def test_matrix_changes_one_factor_at_a_time() -> None:
    cases = {case.name: case for case in diagnostic.CASES}
    assert cases["B"] == diagnostic.Case("B", diagnostic.CANDIDATE_VERSION)
    assert cases["C"].gain == cases["D"].gain == 1.8
    assert cases["E"].trailing_ms == 800 and cases["E"].leading_ms == 0
    assert cases["F"].trailing_ms == 660 and cases["F"].leading_ms == 160
    assert [case.name for case in diagnostic.cases_for(diagnostic.PIN)] == ["A", "C"]
    assert [case.name for case in diagnostic.cases_for(diagnostic.CANDIDATE_VERSION)] == [
        "B",
        "D",
        "E",
        "F",
    ]


def test_word_edits_normalization_and_empty_result() -> None:
    assert diagnostic.word_edits("After, early!", "after early") == (0, 2)
    assert diagnostic.word_edits("after early nightfall", "afterly nightfall") == (2, 3)
    assert diagnostic.word_edits("after early", "") == (2, 2)


def test_corpus_wer_is_weighted_and_missing_cases_are_not_zero() -> None:
    summary = diagnostic.aggregate(
        [
            {"case": "A", "word_edits": 1, "reference_words": 2},
            {"case": "A", "word_edits": 0, "reference_words": 8},
        ]
    )
    assert summary["A"]["corpus_wer"] == 0.1
    assert summary["A"]["completed_recordings"] == 2
    assert summary["B"]["corpus_wer"] is None


def test_gain_rejects_clipping_without_altering_input() -> None:
    samples = np.array([0.5, -0.3], dtype=np.float32)
    scaled, peak = diagnostic.gain_checked(samples, 1.8)
    assert peak == pytest.approx(0.9)
    np.testing.assert_allclose(scaled, [0.9, -0.54])
    np.testing.assert_allclose(samples, [0.5, -0.3])
    with pytest.raises(ValueError, match="range"):
        diagnostic.gain_checked(samples, 2.1)


class FakeStream:
    def __init__(self) -> None:
        self.ready = False
        self.lengths: list[int] = []
        self.decoded = 0
        self.finished = False

    def accept_waveform(self, sample_rate: int, samples: Any) -> None:
        assert sample_rate == 16000
        self.lengths.append(len(samples))
        self.ready = True

    def input_finished(self) -> None:
        self.finished = True


class FakeRecognizer:
    def __init__(self) -> None:
        self.streams: list[FakeStream] = []

    def create_stream(self) -> FakeStream:
        stream = FakeStream()
        self.streams.append(stream)
        return stream

    def is_ready(self, stream: FakeStream) -> bool:
        return stream.ready

    def decode_stream(self, stream: FakeStream) -> None:
        stream.decoded += 1
        stream.ready = False

    def get_result(self, stream: FakeStream) -> str:
        return "After" if stream.decoded >= 2 else ""


def test_source_audio_counter_excludes_padding_and_streams_are_independent() -> None:
    recognizer = FakeRecognizer()
    samples = np.zeros(425, dtype=np.float32)
    case = diagnostic.Case("F", diagnostic.CANDIDATE_VERSION, leading_ms=160)
    result = diagnostic.recognize(recognizer, samples, case, "after")
    assert result["first_nonempty_result"]["source_samples_fed"] == 400
    assert result["first_nonempty_result"]["phase"] == "source_audio"
    assert result["wer"] == 0
    assert recognizer.streams[0].lengths == [2560, 400, 25, 10560]
    assert recognizer.streams[0].finished
    diagnostic.recognize(recognizer, samples, case, "after")
    assert len(recognizer.streams) == 2
    assert recognizer.streams[0] is not recognizer.streams[1]


def test_preflight_blocks_launch(tmp_path: Path) -> None:
    with (
        patch.object(runtime, "available_system_memory_bytes", return_value=512 * 2**20),
        patch.object(runtime.subprocess, "Popen") as launch,
        pytest.raises(ValueError, match="2560 MiB"),
    ):
        diagnostic.supervise(Path("python.exe"), diagnostic.PIN, tmp_path / "run")
    launch.assert_not_called()


def test_observer_uses_announced_native_pid_before_authorizing_load(tmp_path: Path) -> None:
    output = tmp_path / "run"
    launcher = Mock(pid=111)
    launcher.poll.side_effect = [None, 0, 0]
    launcher.returncode = 0
    observer = Mock()
    observer.memory_snapshot.return_value = {"peak_working_set_bytes": 123}

    def launch(*args: Any, **kwargs: Any) -> Mock:
        diagnostic.write_json(output / "pid.json", {"pid": 222})
        assert not (output / "start").exists()
        return launcher

    with (
        patch.object(runtime, "available_system_memory_bytes", return_value=3 * 2**30),
        patch.object(runtime.subprocess, "Popen", side_effect=launch),
        patch.object(runtime, "WindowsProcess", return_value=observer) as open_process,
        patch.object(runtime.time, "sleep"),
    ):
        report = diagnostic.supervise(Path("python.exe"), diagnostic.PIN, output)
    open_process.assert_called_once_with(222, can_terminate=True)
    assert (output / "start").exists()
    assert report["launcher_pid"] == 111 and report["native_pid"] == 222
    assert report["sampled_native_memory_max"] == {"peak_working_set_bytes": 123}
    observer.close.assert_called_once()


def test_low_memory_stop_terminates_native_process(tmp_path: Path) -> None:
    output = tmp_path / "run"
    output.mkdir()
    launcher = Mock(pid=111, returncode=0)
    launcher.poll.side_effect = [None, None, None, None]
    observer = Mock()
    observer.memory_snapshot.return_value = {"peak_working_set_bytes": 123}

    def launch(*args: Any, **kwargs: Any) -> Mock:
        runtime.write_json(output / "pid.json", {"pid": 222})
        return launcher

    with (
        patch.object(
            runtime,
            "available_system_memory_bytes",
            side_effect=[3 * 2**30, 3 * 2**30, 200 * 2**20],
        ),
        patch.object(runtime.subprocess, "Popen", side_effect=launch),
        patch.object(runtime, "WindowsProcess", return_value=observer),
        patch.object(runtime.time, "sleep"),
    ):
        report = runtime.supervise_native(["python.exe"], output, tmp_path, log_name="test.log")
    assert report["stopped"] == "low physical memory"
    assert report["native_pid"] == 222
    observer.terminate.assert_called_once()
    launcher.terminate.assert_called_once()
    observer.close.assert_called_once()
