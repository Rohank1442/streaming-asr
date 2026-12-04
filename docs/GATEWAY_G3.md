# G3: Audio framing, pre-roll and exact PCM ownership

G3 implements independently testable audio components for the upcoming native VAD/utterance pipeline. It preserves raw mono 16 kHz PCM16, produces 512-sample analysis frames, retains rolling pre-roll, and reframes exact real sample ranges into worker packets. It does not run a VAD model, select utterances or call gRPC. The default G2 WebSocket still returns UNAVAILABLE until the later services are integrated; G3 does not install a fake speech pipeline in production.

## Files and responsibilities

| File | Role |
|---|---|
| services/gateway/src/asr_gateway/domain/audio.py | Half-open real sample ranges [start, end); byte counts are samples times two |
| application/audio_buffer.py | Shared process budget, session accounts, immutable backing blocks, owned leases and contiguous multi-block spans |
| application/audio_pipeline.py | Ordered assembly, pending remainder, processed-audio pre-roll, clipped snapshots and independent normalized VAD arrays |
| application/audio_forwarding.py | One turn's contiguous pending samples, cursor/sequence validation and separately accounted worker packet payloads |
| main.py | Include sample ranges and session/global retained bytes in structured logs |
| tools/check_gateway_audio.py | Read a real WAV and verify normalization, exact packet reconstruction and cleanup without a model/network |
| tests/test_gateway_audio_buffer.py | Shared references, copies, atomic ceilings, concurrent reservations and cleanup |
| tests/test_gateway_audio_pipeline.py | Arbitrary boundaries, normalization, tail padding, pre-roll expiry/clipping and pending-audio preservation |
| tests/test_gateway_audio_forwarding.py | Onset continuation, late onset after rollover, overlapping turn ownership, packet boundaries and in-flight retention |

The application paths above are under services/gateway/src/asr_gateway. NumPy 1.26.1 is now declared directly by the gateway, matching the worker's existing pin; no worker dependency or source changed.

## Ownership and byte accounting

Construct one AudioBudget per gateway process from max_session_audio_bytes and max_pending_audio_bytes, then open one account for each session. All that session's pre-roll, assembly, allocating/finalizing turns and in-flight worker packets must use that same account. The current defaults remain 32,000 bytes/session and 1,024,000 bytes/process. Constructor composition of these components belongs to later pipeline integration; this slice validates them independently and through the diagnostic tool.

AudioPipeline.push adopts immutable bytes and reserves both limits synchronously before changing offsets. AudioSpan/PcmLease forks refer to the same backing block, so shared references incur no second raw-storage charge. Leases are explicitly closed by their owners; garbage collection is not a capacity-release mechanism. Read-only memoryviews and packet bytes are borrowed: keep their owning handle alive for the complete use. A retained raw copy must use the account's copy operation rather than an untracked bytes conversion.

A partial view retains the original Python bytes object, so accounting charges that entire backing block until its final handle closes. Logical pre-roll may cover exactly 3,200 samples while physical retained PCM is larger by pinned boundary blocks. This conservative accounting prevents underreporting; it does not claim heap allocation equals logical range length. Repeated references count once; distinct copied blocks count separately. Python object metadata, normalized float arrays, transport/protobuf buffers and native model state require separate bounds/measurement.

WorkerAudioBuffer.pop_packet reserves a contiguous copy while its source remains charged. If either byte ceiling would be exceeded, GatewayOverloaded leaves pending source audio, next_unsent_sample and packet_count unchanged. No active audio is trimmed. Copies need transient headroom inside the configured ceiling, so a nearly full account may explicitly fail instead of producing another packet. G5 will map overload to the documented utterance failure and turn-suppression policy; G3 does not decide session error scope.

Closing a frame/turn/pipeline releases only its own handles. Closing an account rejects new storage, but keeps its entry and byte charges until the final externally held frame or in-flight packet closes. A new account cannot reuse that session ID while old storage remains charged. G4 must retain ownership and its VAD permit until native completion; cancelling an await does not stop native work. No native permit guarantee is claimed by this slice.

## Framing and pre-roll flow

1. push takes 2-3,200 aligned bytes and assigns a real sample range at next_sample. Four normal 640-byte chunks contain 1,280 samples.
2. pop_frame consumes 512 real samples at a time. Four normal input chunks yield two frames and 256 pending samples. Popped frames hold their raw spans independently of the queue.
3. Process one frame/result in order before popping the next for real VAD. Pre-roll advances with popped analysis frames, never with future received input. This preserves onset history while pending input waits.
4. normalized creates a separate read-only float32 array, interpreting raw samples explicitly as little-endian int16 and dividing by 32768. Its allocation/lifetime must fall within G4's bounded job ownership.
5. At onset, capture_pre_roll(previous_end) snapshots the processed rolling window and clips its start to the previous turn's sealed real endpoint. The default is 3,200 samples/200 ms including the current onset frame. If configured below a frame, retain at least that onset frame rather than losing part of it.
6. Append the snapshot once to a WorkerAudioBuffer, then append only later frame ranges. The buffer rejects gaps, overlaps, foreign-session spans and appends after seal. Independent turn buffers allow previous finalization without sharing mutable cursors.
7. After finish_input, pop_frame exposes one final short real tail. Only normalized pads its analysis array to 512; raw.sample_range and worker packet bytes remain real audio only. Empty input or an exact-frame end adds no artificial tail.
8. Seal the turn at the real endpoint and drain packets in order. Default packet size is at most 320 samples/640 bytes; shorter boundaries are emitted immediately. Sizes up to 1,600 samples/3,200 bytes are supported.

The buffer creates local packet sequences starting at zero. G5/G6 must wait for worker acceptance before consuming packets for RPC forwarding, retain each payload through its write and count the writes actually completed for Finish. Popping is neither a write acknowledgment nor permission to retry. No worker RPC/admission/finish behavior changed.

## Manual check and logs

From the repository root, synchronize the updated gateway dependency declaration and run:

```powershell
& .\.venv\Scripts\uv.exe sync --all-packages --locked --inexact
& .\.venv\Scripts\python.exe tools/check_gateway_audio.py models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/test_wavs/0.wav --config services/gateway/config.example.yaml
```

The diagnostic reads normal chunks, handles one frame/normalized array at a time, simulates one turn from sample zero, drains packets and compares SHA-256 digests of real input/output PCM. It asserts sample/sequence continuity and zero retained storage/accounts after cleanup. It is not a paced benchmark, VAD decision test or ASR inference run.

For runtime flow logs:

```powershell
$env:ASR_GATEWAY_LOG_LEVEL = 'DEBUG'
& .\.venv\Scripts\python.exe tools/check_gateway_audio.py models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/test_wavs/0.wav --config services/gateway/config.example.yaml
```

Follow session_id, sample_start/sample_end, retained_audio_bytes and aggregate_audio_bytes. Events include audio_storage_reserved/released, audio_budget_exhausted, audio_buffered, audio_frame_ready, audio_pre_roll_captured, worker_audio_packet_ready, audio_input_finished and audio_pipeline_closed. A pipeline_closed event may still show retained bytes if an external owner is legitimately holding a frame/packet; final release must bring the counter to zero. No raw PCM is logged. Supply instance_id when constructing the shared budget during later gateway composition for process correlation.

## Debugger exercise

Select .venv/Scripts/python.exe in VS Code and launch program tools/check_gateway_audio.py with the WAV path as its argument and repository root as cwd. This synchronous, model-free check has no audio/RPC/watchdog deadlines, making it useful for slow stepping.

1. Break in AudioPipeline.push. Inspect next_sample before/after 640 input bytes: it advances by 320 samples.
2. Break in pop_frame after a second chunk. Inspect a frame at [0, 512), then pending_samples = 128. One input backing block may be shared by frame and pending remainder, while charged once.
3. Inspect frame.normalized(): shape (512,), dtype float32, writeable false. At EOF inspect a short raw range next to a full analysis array; only the analysis tail contains padding.
4. Break in WorkerAudioBuffer.pop_packet before account.copy and after it. Compare account.used_bytes and next_unsent_sample. The copied payload is additional storage until closed; failed reservation must not advance that cursor.
5. Step through the cleanup finally block in the tool. Both budget.used_bytes and budget.account_count must become zero.

For onset/pre-roll debugging, launch module pytest with args -q -s tests/test_gateway_audio_forwarding.py::GatewayAudioForwardingTests::test_late_onset_after_pre_roll_wrap_has_no_duplicate_onset_frame. Inspect snapshot [1920, 5120), the next frame starting at 5120 and packet ranges. This directly shows where the snapshot ends and continuation begins.

## Verification recorded 2026-12-04

| Check | Actual result |
|---|---|
| New G3 tests | 22 passed across ownership, framing and forwarding files |
| Full gateway/worker suite | 122 passed, one live-etcd test skipped |
| Ruff lint/format | Passed for gateway sources, new tests and diagnostic tool |
| mypy | Passed for 27 gateway modules plus the tool (28 source files) |
| Locked setup | uv lock/sync succeeded; 52 packages, unchanged NumPy 1.26.1 runtime |
| WAV input | 0.wav, 332 chunks, 106,000 real samples |
| Analysis | 208 frames; 496 padded samples used only for final VAD analysis |
| Reconstructed worker payloads | 415 packets; identical real PCM SHA-256 |
| Observed retained PCM in this check | Peak 8,320 bytes; zero bytes/accounts after cleanup |

Reconstructed SHA-256: 2aa0a48c7e229970380a3b20853b34373fbd3067f1135a12fbbfadeddb003b9e. Peak is an observation for this sequential diagnostic workload, not a selected capacity or model/heap measurement. Tests include random aligned chunk boundaries, rollover, clipped subsequent onset, pending samples surviving idle-history expiry, active/finalizing turn references, copy failure rollback and in-flight ownership after session close. No model, inference, throughput or latency improvement is claimed.

As in G2, verification used process-local PowerShell telemetry suppression and an isolated Python test subprocess with proxy variables removed, plugin autoload disabled and external socket connections denied. No machine-wide settings changed. Real etcd and native integration are not part of this slice; worker sources/contracts were unchanged.

## Four suggested commits

No commits were created automatically. These boundaries keep ownership, framing, forwarding and operational checks independently reviewable.

```powershell
git add -- services/gateway/src/asr_gateway/domain/audio.py services/gateway/src/asr_gateway/application/audio_buffer.py tests/test_gateway_audio_buffer.py
git commit -m "feat(gateway): add shared PCM ownership and byte budgets"

git add -- services/gateway/pyproject.toml uv.lock services/gateway/src/asr_gateway/application/audio_pipeline.py tests/test_gateway_audio_pipeline.py
git commit -m "feat(gateway): assemble VAD frames and bounded pre-roll"

git add -- services/gateway/src/asr_gateway/application/audio_forwarding.py tests/test_gateway_audio_forwarding.py
git commit -m "feat(gateway): reframe exact worker audio with owned packets"

git add -- services/gateway/src/asr_gateway/main.py tools/check_gateway_audio.py README.md AGENTS.md docs/GATEWAY_G3.md docs/ARCHITECTURE.md docs/STREAMING_CONTRACT.md docs/IMPLEMENTATION_PLAN.md
git commit -m "feat(gateway): add audio tracing and WAV verification tooling"
```

Next: G4 real Silero adapter and bounded VAD Coordinator, after approval.
