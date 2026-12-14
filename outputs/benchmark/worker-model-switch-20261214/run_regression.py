"""Run the regression suite with native models and an owned real-etcd peer."""

import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests"))
from gateway_live_etcd import local_etcd


# Keep registry lifecycle outside pytest and join the owned child on all exits.
async def main() -> int:
    output = Path(__file__).resolve().parent
    worker_model = ROOT / "models/sherpa-onnx-streaming-zipformer-en-2023-06-26"
    vad_model = ROOT / "models/silero-vad-v5.1.2/silero_vad.onnx"
    async with local_etcd(Path("C:/workspace/asr-etcd-3.5.21/etcd.exe")) as (endpoint, versions):
        env = dict(os.environ)
        env.update(
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
            ASR_TEST_ETCD_ENDPOINT=endpoint,
            ASR_TEST_WORKER_MODEL=str(worker_model),
            ASR_TEST_SILERO_MODEL=str(vad_model),
            ASR_TEST_GATEWAY_REPORT=str(output / "gateway-native-regression.json"),
        )
        command = [sys.executable, "-m", "pytest", "-p", "pytest_asyncio.plugin", "-q",
                   "--junitxml=" + str(output / "regression.xml")]
        with (output / "regression.log").open("wb") as log:
            child = await asyncio.create_subprocess_exec(*command, cwd=ROOT, env=env,
                                                        stdout=log, stderr=log)
            try:
                code = await asyncio.wait_for(child.wait(), timeout=600)
            finally:
                if child.returncode is None:
                    child.terminate()
                    await child.wait()
        (output / "regression-status.json").write_text(json.dumps({
            "exit_code": code, "etcd_versions": versions, "registry": "real etcd; private loopback",
            "worker_model": str(worker_model), "vad_model": str(vad_model), "command": command,
        }, indent=2) + "\n", encoding="utf-8")
        print("Regression exit:", code, flush=True)
        print((output / "regression.log").read_text(errors="replace")[-5000:])
        return code


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
