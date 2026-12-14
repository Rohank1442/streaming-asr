"""Compare both model profiles on identical audio, with no artificial prefix."""
import contextlib
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools import run_sherpa_baseline as baseline

out = Path(__file__).resolve().parent
inputs = out / 'input-16khz'
inputs.mkdir(exist_ok=False)
source_dir = baseline.DEFAULT_WAV.parent
(inputs / 'trans.txt').write_bytes((source_dir / 'trans.txt').read_bytes())
shutil.copyfile(source_dir / '1.wav', inputs / '1.wav')
ffmpeg = shutil.which('ffmpeg')
assert ffmpeg is not None
subprocess.run([ffmpeg, '-nostdin', '-loglevel', 'error', '-i', str(source_dir / '8k.wav'), '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le', str(inputs / '8k.wav')], check=True)
provenance = {
    'python': sys.version, 'platform': platform.platform(), 'processor': platform.processor(),
    'versions': {p: version(p) for p in ('sherpa-onnx', 'onnxruntime', 'numpy')},
    'registry': 'none; direct native inference', 'pacing': '20 ms real-time-paced, no debugger',
    'prefix_ms': 0, 'warmup': 'none; fresh recognizer and stream per run',
    'cleanup': 'local native references released after run returns; process exits after cohort',
    'resampling': '8k.wav converted once using FFmpeg to mono 16kHz PCM16; same bytes for both profiles',
    'ffmpeg': subprocess.run([ffmpeg, '-version'], check=True, capture_output=True, text=True).stdout.splitlines()[0],
    'sha256': {},
}
for profile, spec in baseline.MODEL_PROFILES.items():
    for filename in baseline.model_files('int8-encoder', profile).values():
        p = baseline.MODEL_ROOT / spec.directory / filename
        provenance['sha256'][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
for name in ('1.wav', '8k.wav'):
    for p in (source_dir / name, inputs / name):
        provenance['sha256'][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
(out / 'environment.json').write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
results = []
for name in ('1.wav', '8k.wav'):
    for profile, spec in baseline.MODEL_PROFILES.items():
        label = f'{Path(name).stem}-{profile}'
        with (out / (label + '.log')).open('x', encoding='utf-8') as log:
            with contextlib.redirect_stdout(log):
                report = baseline.run(baseline.MODEL_ROOT / spec.directory, inputs / name, 20, True, 'int8-encoder', model_profile=profile)
        report['experiment'] = provenance
        (out / (label + '.json')).write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        summary = {'clip': name, 'profile': profile}
        summary.update({k: report[k] for k in ('final_transcript', 'reference_transcript', 'word_error_rate', 'first_partial_seconds')})
        summary['native_decode_seconds'] = round(sum(e['decode_elapsed_ms'] for e in report['native_trace']['decodes']) / 1000, 6)
        summary['empty_decode_count'] = report['native_timing']['empty_decode_count_before_finalization']
        results.append(summary)
        (out / 'comparison.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(summary), flush=True)
