# P0 - Streaming transducer token emission investigation

**Status (2026-12-31):** Paused latency milestone; the [scaling optimization plan](SCALING_OPTIMIZATION_PLAN.md#active-p0-experiment-sequence-2026-12-31) now takes priority for grouped VAD dispatch/completion and 96 ms transport packetization. The owner previously approved documenting a local Zipformer investigation before any Nemotron cloud deployment. The standalone 32 ms replay reproduced two empty results on the original clip and one on a reconstructed gateway input. The cause inside native decoding is not established. Preserve that evidence. No serving code, model, dependency, memory threshold or deployment change is approved by this token-emission plan. Obtain owner approval before each implementation slice when this investigation resumes; the owner runs its experiments manually.

## Objective and scope

Understand and, where evidence supports it, reduce the time from annotated speech onset to the first meaningful partial, without trading latency for incorrect early text or worse final accuracy. The measured single-client full-pipeline baseline is 707.2/720.6 ms P50/P95 (11 repetitions of one clip); the candidate 300 ms target is not achieved or guaranteed. Keep P50 and P95 separate and report sample counts. Use the existing June 2023 English Zipformer, INT8 encoder/FP32 decoder and joiner, pinned Sherpa-ONNX 1.12.29, CPU, two native threads, greedy decoding, one stream. For this token-emission investigation, keep its control worker/gateway and 32/32 ms experimental packet sizes unchanged. Do not mix changes from the separate scaling experiments into its control or attribute their effects to token emission.

The [X-ASR comparison](X_ASR_EVALUATION_PLAN.md) did not demonstrate a first-partial advantage despite its shorter stride. Retain the current Zipformer as the control; X-ASR integration is not active. [Nemotron](NEMOTRON_EVALUATION_PLAN.md) is deferred, not rejected. Its 80/160 ms preliminary results are model-only unpaced observations, not a verified 347 ms end-to-end result. Findings may transfer to another transducer, but decoder, acoustic context, runtime and trained alignments differ. Cloud/GPU deployment, matched Nemotron benchmarks and model selection are later approval gates.

## 1. Evidence and interpretation

The [single-client trace and native baseline](SINGLE_CLIENT_LATENCY_PLAN.md#7-native-model-result-and-decision-evidence) established readiness at 475 ms with 25 ms feeds and the first text on native decode 3 at 1125 ms. A 320 ms stride is an encoder advancement, not input packet size, initial context, time spent in the inference call, or a guarantee of token emission. The June encoder has metadata `model_type=zipformer2`, `decode_chunk_len=32`, `T=45`, and 10 ms feature spacing.

### Owner-run 32 ms input replay (2026-12-30)

Evidence: [raw replay report](../outputs/baseline/empty-decode-verification-20261230-012159/summary.json) and [gateway trace report](../outputs/gateway/single-client-latency-20261229-000141/B-gateway-trace/default.json). The replay used one shared recognizer and fresh native streams, 512-sample chunks, `decode_streams([stream])`, no pacing, no end-of-input finalization. A fed the original `0.wav`; B fed the original WAV from sample 4064 (254 ms), with a 26 x 512 sample (832 ms) prefix. It did not run the gateway, worker scheduling or a network. The B input start derives from the measured gateway utterance `5f3e6ae8d8cc42358bb41061c7cade0e`: trace source sample 8064 minus 4000 generated leading-silence samples.

| Event | A: raw WAV | B: gateway-input reconstruction |
| --- | ---: | ---: |
| Speech onset relative to stream input | 380 ms | 126 ms |
| First decode, fed audio / compute / text | 480 ms / 43.961 ms / empty | 480 ms / 21.609 ms / empty |
| Second decode, fed audio / compute / text | 800 ms / 23.306 ms / empty | 800 ms / 22.650 ms / AFTER |
| Third decode, fed audio / compute / text | 1120 ms / 22.183 ms / AFTER | not run |
| Leading empty decoded results | 2 | 1 |
| Source audio after annotated speech onset when first text becomes available (fed duration, not wall latency) | 740 ms | 674 ms |

The stream-relative source requirement decreased 320 ms, comprising 254 ms less leading audio and 66 ms less source audio relative to speech onset. This is evidence that input origin/alignment can change the first nonempty decode index; it is not a measured 320 ms end-to-end speedup or proof of the precise internal cause. First-call A and B compute differ partly because the same recognizer was reused; no compute speedup or representative latency distribution follows. No final WER is available from this truncated, non-finalized replay. B still waits past the first ready event, which already includes 354 ms of speech. Making that decode emit text is a diagnostic objective, not a guarantee of the 300 ms target.

**Trace correction and limitation:** The actual gateway completed 26 writes before first partial receipt, but sequence 7 contained 128 samples, not 512. The other 25 were 512 each; contiguous source interval `[8064, 20992)` = 12,928 samples (808 ms). A completed write does not establish native consumption. B is therefore a uniform-chunk approximation to the trace, including 24 ms beyond its last forwarded source position; it did emit text at 800 ms, within the 808 ms source extent. The live worker did not log each decode result. One leading empty decode is measured in the replay and a supported inference for that live utterance, not a directly observed live-worker count. Do not label B an exact packet replay or a new end-to-end benchmark. Preserve the existing trace and replay report unchanged.

### Cross-model motivation

| Model / available test | Nominal stride | Empty decodes before first text (`0.wav`) | Audio fed at first text |
| --- | ---: | ---: | ---: |
| June Zipformer, 25 ms paced matched control | 320 ms | 2 | 1125 ms |
| X-ASR, 25 ms paced matched | 160 ms | 5 | 1125 ms |
| Nemotron 160, isolated 1.13.5 unpaced accuracy diagnostic | 160 ms | 3 | 750 ms |
| Nemotron 80, isolated 1.13.5 unpaced smoke | 80 ms | 7 | 750 ms |

See the respective evaluation plans for runtime differences and accuracy/resource evidence. The Nemotron source positions correspond to roughly 370 ms of supplied source audio after the 380 ms annotation, not measured wall latency. Shorter stride produces more decode opportunities; it does not necessarily shift token alignment. These are different experiments, not a matched throughput or first-partial latency comparison.

## 2. Research and source inspection before instrumentation

An empty public transcript snapshot is not a failed inference, nor does it prove that every internal encoder time step selected blank. A transducer's blank normally advances acoustic time without appending a label; tokens can be held/filtered by token handling and text rendering. Distinguish encoder feature context/readiness, per-frame labels and blank decisions, decoder history, and conversion of token IDs into visible text. Do not skip native decode steps, fabricate partials or force all blank selections to become text; state must advance correctly even when no transcript is produced.

| Reading / implementation reference | Question to answer | Applicability |
| --- | --- | --- |
| [Sherpa-ONNX source](https://github.com/k2-fsa/sherpa-onnx) and [streaming recognizer configuration](https://k2-fsa.github.io/sherpa/onnx/c-api/html/structSherpaOnnxOnlineRecognizerConfig.html) | What exactly happens in one decode step? What does `blank_penalty` do in the pinned Zipformer greedy path? | Inspect the version matching the installed runtime; an API parameter alone does not establish behavior for each model. |
| [FastEmit (ICASSP 2021)](https://arxiv.org/abs/2010.11148) | How does transducer training regularize emission timing? Which latency definition and accuracy trade-off were measured? | Training objective; not a flag for an already-exported ONNX model. Reported research results are not project targets or measurements. |
| [Delay-penalized transducer (ICASSP 2023)](https://arxiv.org/abs/2211.00490) and [Icefall implementation](https://github.com/k2-fsa/icefall/blob/master/egs/librispeech/ASR/pruned_transducer_stateless5/train.py) | How are earlier non-blank alignments encouraged during training, and how is accuracy protected? | Training/fine-tuning; useful for understanding learned alignment, not currently approved. |
| [NVIDIA NeMo ASR decoding API](https://docs.nvidia.com/nemo/speech/nightly/asr/api.html) and [Nemotron model card](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) | How are cache-aware streaming, blank transitions and per-label alignments handled? | Reference for later model transfer; match checkpoint/export/runtime versions before comparing. |

Read relevant paper sections and versioned source as needed, recording latency definitions, assumptions, findings and what can be tested without training. A deeper paper/source review is part of the next step, not completed by this reading list.

## 3. Incremental implementation and experiment order

| Order | Task | Status / exit requirement |
| --- | --- | --- |
| 1 | Review existing native/gateway evidence and reproduce empty-text counts | Approximate replay completed; correct packet-boundary evidence as above. |
| 2 | Research and inspect actual Sherpa-ONNX 1.12.29 Zipformer greedy decoder and local ONNX metadata | Next. Map feature readiness, encoder output frame indices, predictor history, joiner scoring, blank ID, token filtering and public result construction. Identify what the existing bindings expose versus what requires a diagnostic native path. Discuss findings and obtain approval before code. |
| 3 | Controlled standalone instrumentation | Pending. Reconstruct actual 25 full packets and one short packet in source order; compare identical PCM under different chunk boundaries. Capture each decode's source offset, readiness, encoder frame alignment, blank score, top non-blank IDs/scores and margin (when observable), emitted token IDs, visible text, and component durations. Bound verbose traces; preserve production path, model files and dependency pin. If native internals are inaccessible from Python, propose an isolated source/debug build or equivalent validated diagnostic approach and obtain approval first. |
| 4 | Leading-silence/stream alignment investigation | Pending. Shift input origin using only known leading silence, preserve the complete spoken waveform and reference labels, vary phases of the 320 ms stride and controlled feed alignment. Keep live pre-roll policy untouched. Measure first readiness, token timing and whether first decode can emit correct text. |
| 5 | Inference-time blank penalty experiment, if trace supports it | Pending. Verify its exact greedy behavior and blank ID; compare zero control against small explicitly selected candidate values (e.g. 0.25, 0.5, 1.0 before larger changes). Preserve readiness, state advancement and accuracy. Do not assume a penalty can produce valid text without acoustic evidence. |
| 6 | Matched validation and decision | Pending. Run warm, independent single streams on multiple annotated recordings with paced (live wall latency) and unpaced (cost) settings and repetitions; include short words, silence, background noise and varying onset positions. Report first correct nonempty partial, first stable word/partial revisions, false insertions, final normalized corpus WER, coverage/failures, first readiness/first predicted token source offset, P50/P95, execution cost/RTF, peak memory. Compare diagnostics off/on where timing is measured. Choose an optimization only after owner review; if no accuracy-preserving gain, stop or change hypothesis. |
| 7 | Deferred Nemotron deployment and transfer | Not authorized. Revisit cloud CPU/GPU and the isolated compatible runtime after local findings. Re-verify candidate-specific behavior with the same diagnostic definitions and benchmark both strides before integration/selection. A solution tested on Zipformer is not automatically valid for Nemotron. |

Keep analysis code benchmark-local and lean, reuse existing model/profile and stream boundaries, test deterministic logic without model loads, and keep owner-approved implementation changes in focused commits. A later integration proposal must preserve stateful utterance ownership, cleanup and existing default model, include applicable regression/live-etcd checks, and verify native/direct/full-gateway one-client results. No scaling work or dependency upgrade is implied.
