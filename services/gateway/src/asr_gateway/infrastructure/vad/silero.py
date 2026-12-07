"""Run pinned Silero v5.1.2 FP32 through one shared CPU ONNX Runtime session.

Each stream owns (2,1,128) recurrent state and 64 context samples. The executor
serializes each stream while permitting different streams to call shared Run.
No Torch wrapper, quantization, inference batching or state shared across users.
"""

import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

MODEL_REVISION = "6478567951ae5c9979ad7b234185b5515f4be7a1"
MODEL_SHA256 = "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f"
MODEL_BYTES = 2327524
MODEL_URL = f"https://raw.githubusercontent.com/snakers4/silero-vad/{MODEL_REVISION}/src/silero_vad/data/silero_vad.onnx"

# test vad number of threads too only 1 at this point
class SileroModel:
    # Called by coordinator startup on its executor, before readiness can be published.
    def __init__(self, path: Path, *, intra_threads: int = 1, inter_threads: int = 1) -> None:
        if any(type(n) is not int or n <= 0 for n in (intra_threads, inter_threads)):
            raise ValueError("ONNX thread counts must be positive integers")
        with path.open("rb") as source:
            data = source.read(MODEL_BYTES + 1)
        if len(data) != MODEL_BYTES or hashlib.sha256(data).hexdigest() != MODEL_SHA256:
            raise ValueError("Silero model checksum differs from pinned v5.1.2 artifact")
        options = ort.SessionOptions()
        options.intra_op_num_threads = intra_threads
        options.inter_op_num_threads = inter_threads
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self._session: ort.InferenceSession | None = ort.InferenceSession(
            data, sess_options=options, providers=["CPUExecutionProvider"]
        )
        try:
            inputs = {item.name: item.type for item in self._session.get_inputs()}
            outputs = {item.name: item.type for item in self._session.get_outputs()}
            if inputs != {
                "input": "tensor(float)",
                "state": "tensor(float)",
                "sr": "tensor(int64)",
            }:
                raise ValueError("unsupported Silero input contract")
            if outputs != {"output": "tensor(float)", "stateN": "tensor(float)"}:
                raise ValueError("unsupported Silero output contract")
            probe = self.open_stream()
            try:
                probe.probability(np.zeros(512, dtype=np.float32))
            finally:
                probe.close()
        except BaseException:
            self.close()
            raise

    # Create fresh state for a client without altering shared model/session configuration.
    def open_stream(self) -> "SileroStream":
        if self._session is None:
            raise RuntimeError("Silero model is closed")
        return SileroStream(self._session)

    # Coordinator guarantees no stream/native operation still references the model at this point.
    def close(self) -> None:
        self._session = None


class SileroStream:
    # Fresh recurrent and context arrays belong exclusively to this stream's executor operations.
    def __init__(self, session: ort.InferenceSession) -> None:
        self._session: ort.InferenceSession | None = session
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)

    # Prepend real model context to each analysis frame; only commit validated native output.
    def probability(self, samples: NDArray[np.float32]) -> float:
        if self._session is None:
            raise RuntimeError("Silero stream is closed")
        if samples.shape != (512,) or samples.dtype != np.float32:
            raise ValueError("Silero requires one 512-sample float32 frame")
        if not np.isfinite(samples).all() or np.max(np.abs(samples)) > 1:
            raise ValueError("Silero samples must be finite normalized audio")
        audio = np.concatenate((self._context, samples.reshape(1, 512)), axis=1)
        output, state = self._session.run(
            ["output", "stateN"],
            {
                "input": audio,
                "state": self._state,
                "sr": np.array(16000, dtype=np.int64),
            },
        )
        if (
            output.shape != (1, 1)
            or output.dtype != np.float32
            or state.shape != (2, 1, 128)
            or state.dtype != np.float32
            or not np.isfinite(state).all()
        ):
            raise RuntimeError("invalid Silero probability/recurrent state output")
        probability = float(output[0, 0])
        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise RuntimeError("Silero returned invalid probability")
        self._state = state
        self._context = samples[-64:].reshape(1, 64).copy()
        return probability

    # Drop runtime/state references only after the coordinator has waited for inference completion.
    def close(self) -> None:
        self._session = None
        self._state = np.empty((0,), dtype=np.float32)
        self._context = np.empty((0,), dtype=np.float32)
