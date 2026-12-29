"""Benchmark isolation, fresh-stream tracing and aggregation without native weights."""

import json
import sys
import wave
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from tools import benchmark_nemotron_models as suite
from tools import run_sherpa_baseline as baseline


class FakeStream:
    def __init__(self) -> None:
        self.ready = False
        self.fed: list[int] = []
        self.finished = False
        self.text = ""

    def accept_waveform(self, sample_rate: int, samples: Any) -> None:
        assert sample_rate == 16000
        self.fed.append(len(samples))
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
        stream.ready = False
        stream.text = "Yellow lamps."

    def get_result(self, stream: FakeStream) -> str:
        return stream.text


def test_fresh_stream_preserves_trace_and_short_final_chunk(tmp_path: Path) -> None:
    path = tmp_path / "0.wav"
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(850))
    (tmp_path / "trans.txt").write_text("0.wav YELLOW LAMPS\n")
    recognizer = FakeRecognizer()
    for _ in range(2):
        report: dict[str, Any] = baseline.run_stream(
            recognizer,
            tmp_path,
            path,
            25,
            False,
            "int8",
            model_profile="nemotron-en-0.6b-80ms",
            model_load_seconds=2.0,
            quiet=True,
        )
        trial = suite.compact_trial(report, suite.CLIPS[0], 1, 0.1)
        assert trial["source_audio_before_first_text_ms"] == 25
        assert trial["speech_onset_to_first_partial_ms"] is None
        assert trial["word_edits"] == 0
        assert trial["live_partial"]
        assert report["model_load_seconds"] == 2.0
        assert report["native_timing"]["audio_samples_fed_before_finalization"] == 425
    assert len(recognizer.streams) == 2
    assert recognizer.streams[0] is not recognizer.streams[1]
    assert recognizer.streams[0].fed == [400, 25, 10560]


def fake_report(paced: bool = True, phase: str = "source_audio") -> dict[str, Any]:
    first = {
        "decode_index": 0,
        "wall_elapsed_ms": 800.0,
        "source_audio_fed_ms": 750.0,
        "phase": phase,
        "text": "After",
    }
    return {
        "paced": paced,
        "native_timing": {
            "first_nonempty_decode_result": first,
            "first_decode": first,
            "first_ready": first,
        },
        "native_trace": {
            "feeds": [{"pacing_slip_ms": 5 if paced else None}],
            "decodes": [{"text": "After", "decode_elapsed_ms": 10.0}],
        },
        "audio_duration_seconds": 1.0,
        "total_seconds": 1.1,
        "real_time_factor": 1.1,
        "stream_open_seconds": 0.001,
        "finalization_seconds": 0.1,
        "reference_transcript": "AFTER EARLY",
        "final_transcript": "After, early!",
    }


def test_paced_latency_has_valid_onset_only_and_final_only_not_live() -> None:
    trial = suite.compact_trial(fake_report(), suite.CLIPS[0], 1, 0.1)
    assert trial["speech_onset_to_first_partial_ms"] == 420.0
    assert (
        suite.compact_trial(fake_report(), suite.CLIPS[1], 1, 0.1)[
            "speech_onset_to_first_partial_ms"
        ]
        is None
    )
    assert (
        suite.compact_trial(fake_report(False), suite.CLIPS[0], 1, 0.1)[
            "speech_onset_to_first_partial_ms"
        ]
        is None
    )
    final = suite.compact_trial(fake_report(True, "finalization"), suite.CLIPS[0], 1, 0.1)
    assert not final["live_partial"]
    assert final["speech_onset_to_first_partial_ms"] is None


def test_matrix_balanced_and_weighted_wer() -> None:
    assert len(suite.schedule(5)) == 20
    assert len({(r, p, c.name) for r, p, c in suite.schedule(5)}) == 20
    assert suite.percentile([1.0, 3.0], 0.95) == pytest.approx(2.9)
    assert suite.percentile([], 0.95) is None
    a = suite.compact_trial(fake_report(), suite.CLIPS[0], 1, 0.1)
    b = suite.compact_trial(fake_report(), suite.CLIPS[1], 1, 0.1)
    a.update(word_edits=1, reference_words=2)
    b.update(word_edits=0, reference_words=8)
    summary = suite.aggregate([a, b], 2)
    assert summary["paced"]["corpus_wer_first_repetition"]["wer"] == 0.1
    assert summary["paced"]["corpus_wer_by_repetition"][1]["wer"] is None
    assert summary["paced"]["onset_to_first_partial_ms"]["count"] == 1
    assert summary["unpaced"]["weighted_rtf"] is None


def test_child_loads_once_and_excludes_warmup(tmp_path: Path) -> None:
    observer = Mock()
    observer.sample.return_value = (1.0, 123)
    observer.memory_snapshot.return_value = {"peak_working_set_bytes": 123}
    with (
        patch.object(suite, "await_supervisor"),
        patch.object(suite, "runtime_versions", return_value={}),
        patch.object(suite, "loaded_ort", return_value={"version": "test"}),
        patch.object(suite, "WindowsProcess", return_value=observer),
        patch.object(baseline, "load_recognizer") as load,
        patch.object(
            baseline, "run_stream", side_effect=lambda *args, **kwargs: fake_report(args[4])
        ) as run,
    ):
        suite.run_child(suite.GROUPS[0], tmp_path, 1)
    load.assert_called_once()
    assert run.call_count == 5  # one warmup plus four measured trials
    result = json.loads((tmp_path / "results.json").read_text())
    assert result["status"] == "completed"
    assert result["warmup_completed"]
    assert len(result["results"]) == 4
    assert len(list(tmp_path.glob("r*-*.json"))) == 4


def test_resume_skips_only_complete_groups_and_preserves_attempts(tmp_path: Path) -> None:
    entry: dict[str, Any] = {
        "group": {"name": "A"},
        "runtime": {"status": "completed"},
        "process": {"exit_code": 0, "stopped": None, "observer_error": None},
        "metrics": {"paced": {"completed": 2}, "unpaced": {"completed": 2}},
    }
    summary = {"groups": [entry]}
    assert suite.completed_groups(summary, 1) == {"A"}
    assert suite.completed_groups(summary, 5) == set()
    entry["process"]["stopped"] = "low physical memory"
    assert suite.completed_groups(summary, 1) == set()
    original = suite.fresh_group_directory(tmp_path, "A")
    (original / "evidence.json").write_text("{}")
    assert suite.fresh_group_directory(tmp_path, "A").name == "A-attempt-2"
    assert (original / "evidence.json").exists()


def test_x_asr_comparison_matrix_and_normalization() -> None:
    assert len(suite.X_ASR_GROUPS) * len(suite.schedule(3)) == 24
    assert {g.version for g in suite.X_ASR_GROUPS} == {suite.PIN}
    raw = fake_report()
    raw["final_transcript"] = "After early \u4e2d\u6587"
    result = suite.compact_trial(raw, suite.CLIPS[0], 1, 0.1, normalizer=suite.normalize_unicode)
    assert result["word_edits"] == 1
    assert result["wer"] == 0.5
    assert "\u4e2d\u6587" in result["normalized_hypothesis"]
    modes = suite.aggregate([result], 3)
    assert modes["paced"]["source_audio_before_first_ready_ms"]["p50"] == 750.0
    assert modes["paced"]["by_clip_source_audio_before_first_text_ms"]["0.wav"]["p50"] == 750.0


def test_x_asr_parent_runs_only_two_pinned_groups_and_records_policy(tmp_path: Path) -> None:
    output = tmp_path / "comparison"
    commands: list[list[str]] = []

    def execute(command: list[str], directory: Path, cwd: Path, **kwargs: Any) -> dict:
        commands.append(command)
        assert command[0] == sys.executable
        assert "tools.benchmark_x_asr_models" in command
        assert kwargs["minimum_available_bytes"] == suite.X_ASR_REDUCED_PREFLIGHT_BYTES
        rows = [
            suite.compact_trial(fake_report(paced), clip, repeat, 0.1)
            for repeat, paced, clip in suite.schedule(3)
        ]
        suite.write_json(directory / "results.json", {"status": "completed", "results": rows})
        return {"exit_code": 0, "stopped": None, "observer_error": None}

    with (
        patch(
            "sys.argv",
            ["benchmark", "--output-directory", str(output), "--reduced-memory-preflight"],
        ),
        patch.object(suite, "runtime_versions"),
        patch.object(suite, "input_manifest", return_value={}) as manifest,
        patch.object(suite, "supervise_native", side_effect=execute),
    ):
        assert suite.main(x_asr=True) == 0
    manifest.assert_called_once_with(
        3, x_asr=True, minimum_available_bytes=suite.X_ASR_REDUCED_PREFLIGHT_BYTES
    )
    assert len(commands) == 2
    observed_groups = [command[command.index("--child-group") + 1] for command in commands]
    assert observed_groups == [group.name for group in suite.X_ASR_GROUPS]
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "completed"
    assert (
        sum(
            entry["metrics"][mode]["completed"]
            for entry in summary["groups"]
            for mode in ("paced", "unpaced")
        )
        == 24
    )


def test_x_asr_child_uses_unicode_normalizer_and_pinned_profile(tmp_path: Path) -> None:
    group = suite.X_ASR_GROUPS[1]
    with (
        patch(
            "sys.argv",
            ["benchmark", "--output-directory", str(tmp_path), "--child-group", group.name],
        ),
        patch.object(suite, "run_child") as child,
    ):
        assert suite.main(x_asr=True) == 0
    child.assert_called_once_with(group, tmp_path.resolve(), 3, normalizer=suite.normalize_unicode)
