# Streaming ASR Project — Agent Guidance

## Project status

This repository contains a standalone gRPC worker with recorded benchmark evidence and gateway G1-G8 production composition, bounded ownership, lifecycle/draining and observability. G9 benchmark tooling and native diagnostic reports are implemented; see `docs/GATEWAY_BENCHMARK.md` for measurements, failure counts and remaining exit-gate work. The broad native matrix completed 56/60 sessions; the high-resolution burst confirmation completed 12/12. All cohorts returned to cleanup baseline. Live-etcd verification and reviewed representative measurements remain pending; no sustainable/10k capacity, annotated 300 ms latency or completed production gate is claimed. No serving defaults were tuned. See `docs/GATEWAY_G8.md` for the runnable pipeline and debugger trace. Read `docs/ARCHITECTURE.md`, `docs/STAGES.md`, `docs/IMPLEMENTATION_PLAN.md`, and `docs/GATEWAY_IMPLEMENTATION_SPEC.md` before changing the design. Fakes remain test dependencies only. Production requires a configured native VAD model and real etcd; readiness requires synchronized discovery and an eligible fresh worker. The actual worker proto remains authoritative. See ADRs 0001/0002; do not invent absent worker fields or begin optimization without reviewed evidence and approval.

## Engineering principles

Final G9 verification: 309 passed/two live-etcd skips with native model checks enabled; G9 Ruff/format and mypy (79 serving/benchmark modules) pass. Functional same-loop fixtures use explicit timing margins; the native workload test uses normal runtime loop settings. These checks do not turn the diagnostic measurements into a completed live-etcd/performance exit gate.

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

