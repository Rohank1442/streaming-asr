# Streaming ASR Project — Agent Guidance

## Project status

The standalone gRPC worker and WebSocket gateway run with native Silero, Sherpa and real etcd. See `docs/GATEWAY_E2E.md` for the live local test, measurement scope and reproduction commands. Keep fakes in tests. Production readiness requires usable VAD, synchronized discovery and fresh worker capacity. The worker proto is authoritative. Read `docs/ARCHITECTURE.md`, `docs/STAGES.md`, `docs/IMPLEMENTATION_PLAN.md` and `docs/GATEWAY_IMPLEMENTATION_SPEC.md` before changing the design. See ADRs 0001/0002. Optimization needs reviewed evidence and approval.

The December 31 P0 comparison sequence in `docs/SCALING_OPTIMIZATION_PLAN.md` is complete: opt-in grouped VAD executor submissions/completions (`vad_batch_size` 1-4, default 1) and opt-in 96 ms client packets (`client_chunk_samples` 320/512/1536, default 320) are implemented; the existing adaptive 96 ms worker cap was compared without further serving-code changes. Native state isolation passed; full regression passed 432 tests with native paths and private live etcd enabled before the egress-only comparison (39 focused tests passed). Matched/repeated tests verify fewer executor notifications, fewer incoming messages with additional single-client capture latency, and modestly fewer worker writes. All 32-client soaks had zero fully successful sessions; allocation errors, gateway pre-VAD accumulation and worker pending-audio failures persist. Keep existing runtime defaults, 32 ms Silero frames, independent recurrent state, one outstanding frame/session, zero intentional batching/egress wait and bounded ownership. Preserve legacy chunk-start-paced evidence; use `--capture-paced` for new transport comparisons. Phase 1A-1C and allocation correctness fixes remain implemented; sustained 32-client acceptance is unmet and 10k capacity unvalidated. Review remaining allocation eligibility/retry, gateway backlog and worker throughput evidence with the owner before selecting the next separately approved slice. Defer unrelated pre-roll/endpoint, capacity and deployment changes.

`docs/TOKEN_EMISSION_LATENCY_PLAN.md` is paused with evidence preserved: owner-run 32 ms unpaced replay on the pinned Sherpa-ONNX 1.12.29 June Zipformer confirmed two empty results on the original clip and one on reconstructed gateway input, not directly instrumented live decoding. Resume version-matched decoder research and benchmark-local investigation only after review. Do not treat empty results as bugs or skip native decode steps. Current measured single-client end-to-end P50/P95 remains 707.2/720.6 ms (11 repetitions of one clip); 300 ms is an unvalidated target. Keep the existing Zipformer default. `docs/X_ASR_EVALUATION_PLAN.md` retains the verified 24/24 matched comparison: shorter 160 ms stride did not improve first text/latency and consumed more compute and RAM; no X-ASR integration is active. `docs/NEMOTRON_EVALUATION_PLAN.md` retains compatibility/accuracy evidence (1.13.5 isolated; pinned 1.12.29 accuracy failure) and incomplete matched-suite evidence. Nemotron, GPU/cloud deployment, model selection, runtime upgrades and retraining remain deferred. Preserve prior evidence and memory guards, keep code lean and maintain existing resource/cleanup invariants.

## Engineering principles

Run regression checks with both native model paths and ASR_TEST_ETCD_ENDPOINT set to include the live integration tests. Use normal runtime settings for timed loads. Record the registry type, pacing and cleanup alongside latency results.

- Use Python for both the WebSocket gateway and inference worker. Use native libraries for expensive VAD and ASR computation.
- Use pragmatic hexagonal architecture and feature-oriented modules. Keep domain and application logic independent of frameworks and infrastructure adapters.
- Apply SOLID principles where they clarify real boundaries. Prefer composition, explicit ownership, and small interfaces; avoid pattern-driven abstractions, generic repositories, unnecessary inheritance, service locators, and hidden globals.
- Keep gateway networking, session/utterance orchestration, worker selection, discovery, and inference execution separate.
- Make state transitions explicit and validate invariants. Cancellation and cleanup must be idempotent; release capacity exactly once.
- Inject dependencies through constructors and assemble services in a composition root (`bootstrap.py`). Do not add a dependency-injection framework without a concrete need.
- Keep shared packages limited to wire contracts and genuinely shared primitives. Keep generated Protobuf code separate from handwritten code.
- Validate configuration, model compatibility, resource limits, and startup prerequisites early. Fail clearly rather than silently dropping audio or masking failures.
- Use structured logs with session, utterance, worker, and instance context. Do not use high-cardinality identifiers as Prometheus labels.
- Design components so policy, clock, registry, worker client, VAD, and recognizer can be faked in unit tests without loading models.

## Agreed technology direction

The conversation selected Python 3.11, FastAPI/Uvicorn/asyncio for the gateway, `grpc.aio` and Protocol Buffers for internal streaming, Silero VAD FP32 through ONNX Runtime, Sherpa-ONNX for streaming Zipformer RNN-T, etcd, NumPy, Pydantic Settings plus YAML, `uv`, Prometheus, Grafana, structured JSON logging, pytest/pytest-asyncio, Docker/Compose, and a custom asyncio load generator. G7 selected HTTPX and the existing etcd v3 JSON gateway (ADR 0002); aetcd was the initial candidate. Tested versions/model behavior belong to milestone evidence and the lockfile. Remaining integrations and broader platform support must be verified before being claimed.

## Coding and quality expectations for the implementation phase

- Use Ruff for formatting and linting, mypy for static checking, type hints on public functions and interfaces, validated typed settings, focused exceptions/error codes, and a reproducible `uv` lockfile.
- Add tests alongside behavior: unit tests for domain/state/scheduling, async tests for orchestration and transport, integration tests for real adapters, and controlled end-to-end/load/accuracy evaluation.
- Favor meaningful coverage of invariants and failure paths over an arbitrary coverage percentage.
- Keep commits and modules focused. Document material architectural changes as ADRs.
- Do not claim performance, accuracy, portability, or resilience targets are met until measured and recorded with the hardware, model, configuration, and workload.

## Communication rules to preserve

- Validate per-utterance audio sequence numbers and expected chunk count at finalization.
- Wait for `UtteranceAccepted` before forwarding audio; buffer bounded incoming audio while allocating.
- Do not add per-audio-chunk acknowledgments in the initial design.
- Permit bounded retries only before audio forwarding starts. Once forwarding starts, an interrupted utterance fails explicitly; do not transparently move it to another worker in the initial release.
- Isolate utterance failures from the WebSocket session when possible. Invalid session initialization rejects the session; protocol violations may close the connection; disconnect cancels outstanding utterances.
- Leverage gRPC ordering, flow control, deadlines, cancellation, and standard statuses, while enforcing application-level memory limits and cleanup.

## Configuration and provisional values

See `docs/ARCHITECTURE.md` A5.3. Any value labeled *provisional* is a conservative development starting point, not a benchmark result or production recommendation. Make limits configurable, document units, validate them, and test invalid settings. Do not infer GPU support, horizontal scaling limits, or production deployment readiness from the initial local CPU development setup.

Gateway-specific defaults and finite local resource ceilings are in `docs/GATEWAY_IMPLEMENTATION_SPEC.md` section 17. Implement one G0–G9 milestone at a time, obtain the owner's approval before each code slice, add module/function explanations and runtime flow logs, and provide a concrete breakpoint/log-tracing exercise plus exact git add/commit commands. Documentation approval does not authorize gateway code or worker schema changes. Commit only when explicitly requested.

