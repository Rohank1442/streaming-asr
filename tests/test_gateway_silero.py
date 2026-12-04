"""Validate Silero's explicit context/state contract and optionally exercise the real CPU graph."""

import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from asr_gateway.infrastructure.vad.silero import SileroModel, SileroStream


class FakeOrt:
    def __init__(self) -> None:
        self.inputs = []
        self.bad = False

    def run(self, names, inputs):
        self.inputs.append({key: value.copy() for key, value in inputs.items()})
        return (
            np.array([[float("nan") if self.bad else 0.75]], dtype=np.float32),
            inputs["state"] + 1,
        )


class GatewaySileroTests(unittest.TestCase):
    def test_context_and_recurrent_state_are_private_and_advance_per_stream(self) -> None:
        runtime = FakeOrt()
        one, two = SileroStream(runtime), SileroStream(runtime)
        samples = np.arange(512, dtype=np.float32) / 512
        self.assertEqual(one.probability(samples), 0.75)
        self.assertEqual(runtime.inputs[0]["input"].shape, (1, 576))
        np.testing.assert_array_equal(runtime.inputs[0]["input"][0, :64], np.zeros(64))
        self.assertEqual(runtime.inputs[0]["sr"].dtype, np.int64)
        one.probability(np.zeros(512, dtype=np.float32))
        np.testing.assert_array_equal(runtime.inputs[1]["input"][0, :64], samples[-64:])
        np.testing.assert_array_equal(runtime.inputs[1]["state"], np.ones((2, 1, 128)))
        two.probability(np.zeros(512, dtype=np.float32))
        np.testing.assert_array_equal(runtime.inputs[2]["state"], np.zeros((2, 1, 128)))
        one.close()
        one.close()
        two.close()
        with self.assertRaises(RuntimeError):
            one.probability(samples)

    def test_invalid_input_and_native_probability_fail_clearly(self) -> None:
        runtime = FakeOrt()
        stream = SileroStream(runtime)
        for samples in (
            np.zeros(511, dtype=np.float32),
            np.zeros(512, dtype=np.float64),
            np.full(512, np.nan, dtype=np.float32),
            np.full(512, 1.01, dtype=np.float32),
        ):
            with self.assertRaises(ValueError):
                stream.probability(samples)
        self.assertEqual(runtime.inputs, [])
        runtime.bad = True
        with self.assertRaises(RuntimeError):
            stream.probability(np.zeros(512, dtype=np.float32))
        stream.close()

    def test_wrong_model_is_rejected_before_native_load(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "wrong.onnx"
            path.write_bytes(b"not the pinned model")
            with self.assertRaisesRegex(ValueError, "checksum"):
                SileroModel(path)
            with self.assertRaises(ValueError):
                SileroModel(path, intra_threads=0)

    @unittest.skipUnless(
        os.environ.get("ASR_TEST_SILERO_MODEL"), "set ASR_TEST_SILERO_MODEL for native VAD"
    )
    def test_real_shared_model_parallel_sequences_match_isolated_reference(self) -> None:
        model = SileroModel(Path(os.environ["ASR_TEST_SILERO_MODEL"]))
        self.addCleanup(model.close)
        rng = np.random.default_rng(35)
        frames = [rng.uniform(-0.1, 0.1, 512).astype(np.float32) for _ in range(12)]

        def run(sequence, barrier=None):
            stream = model.open_stream()
            try:
                result = []
                for frame in sequence:
                    if barrier:
                        barrier.wait(timeout=5)
                    result.append(stream.probability(frame))
                return result
            finally:
                stream.close()

        first, second = frames, [np.zeros(512, dtype=np.float32) for _ in frames]
        reference = [run(first), run(second)]
        barrier = threading.Barrier(2)
        with ThreadPoolExecutor(max_workers=2) as executor:
            jobs = [executor.submit(run, sequence, barrier) for sequence in (first, second)]
            results = [job.result(timeout=10) for job in jobs]
        np.testing.assert_allclose(results, reference, rtol=0, atol=1e-7)
        self.assertTrue(np.isfinite(results).all())
