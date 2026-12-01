"""Exercise Sherpa adapter calls without loading a model."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

import numpy as np
import sherpa_onnx

from asr_worker.recognizer import BatchRecognizer
from asr_worker.sherpa import MODEL_FILES, TAIL_PADDING_SAMPLES, SherpaRecognizer, SherpaStream

PCM = b"\x00\x80\x00\x00\x00\x40"


class SherpaAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        model_dir = Path(directory.name)
        for name in MODEL_FILES:
            (model_dir / name).write_bytes(b"model fixture")

        self.native = Mock(spec=sherpa_onnx.OnlineRecognizer)
        with patch.object(
            sherpa_onnx.OnlineRecognizer, "from_transducer", return_value=self.native
        ):
            self.adapter: BatchRecognizer = SherpaRecognizer(model_dir)

    def test_separate_stream_operations(self) -> None:
        native_stream = Mock(spec=sherpa_onnx.OnlineStream)
        self.native.create_stream.return_value = native_stream
        self.native.is_ready.return_value = True
        self.native.get_result.return_value = " hello "
        calls = Mock()
        calls.attach_mock(self.native, "recognizer")
        calls.attach_mock(native_stream, "stream")

        stream = self.adapter.open_stream()
        stream.feed_audio(PCM)
        self.assertTrue(stream.is_ready())
        self.adapter.decode_batch([stream])
        self.assertEqual(stream.get_result(), "hello")
        stream.finish_input()

        self.assertEqual(
            [name for name, _, _ in calls.mock_calls],
            [
                "recognizer.create_stream",
                "stream.accept_waveform",
                "recognizer.is_ready",
                "recognizer.decode_streams",
                "recognizer.get_result",
                "stream.accept_waveform",
                "stream.input_finished",
            ],
        )
        (audio_rate, samples), (padding_rate, padding) = (
            item.args for item in native_stream.accept_waveform.call_args_list
        )
        self.assertEqual((audio_rate, padding_rate), (16_000, 16_000))
        np.testing.assert_array_equal(samples, np.array([-1.0, 0.0, 0.5], dtype=np.float32))
        np.testing.assert_array_equal(padding, np.zeros(TAIL_PADDING_SAMPLES, dtype=np.float32))
        self.assertEqual(samples.dtype, np.float32)
        self.assertEqual(padding.dtype, np.float32)

        stream.close()
        stream.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            stream.get_result()

    def test_batch_calls_native_decode_once_for_four_streams(self) -> None:
        native_streams = [Mock(spec=sherpa_onnx.OnlineStream) for _ in range(4)]
        self.native.create_stream.side_effect = native_streams
        self.native.is_ready.return_value = True
        texts = dict(zip(native_streams, ("one", "two", "three", "four"), strict=True))
        self.native.get_result.side_effect = texts.__getitem__

        streams = [self.adapter.open_stream() for _ in native_streams]
        self.assertTrue(all(stream.is_ready() for stream in streams))
        self.adapter.decode_batch(streams)

        self.native.decode_streams.assert_called_once_with(native_streams)
        self.native.decode_stream.assert_not_called()
        self.assertEqual([stream.get_result() for stream in streams], list(texts.values()))

    def test_invalid_batch_never_reaches_native_decode(self) -> None:
        stream = self.adapter.open_stream()
        foreign = SherpaStream(Mock(spec=sherpa_onnx.OnlineRecognizer))
        for batch in ([], [stream, stream], [stream, foreign]):
            with self.subTest(size=len(batch)), self.assertRaises(ValueError):
                self.adapter.decode_batch(batch)

        stream.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.adapter.decode_batch([stream])
        self.native.decode_streams.assert_not_called()

    def test_single_stream_methods_still_drain_before_returning_text(self) -> None:
        native_stream = self.native.create_stream.return_value
        self.native.is_ready.side_effect = [True, False, True, True, False]
        self.native.get_result.side_effect = ["hello", "hello world"]
        stream = self.adapter.open_stream()

        self.assertEqual(stream.accept_audio(PCM), "hello")
        self.assertEqual(stream.finish(), "hello world")
        self.assertEqual(self.native.decode_stream.call_args_list, [call(native_stream)] * 3)
        native_stream.input_finished.assert_called_once_with()
        self.native.decode_streams.assert_not_called()
