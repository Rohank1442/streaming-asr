# Streaming ASR Project — Agent Guidance

## Project status

This repository describes a distributed streaming speech-recognition system. These documents record design decisions and an implementation plan; they do not represent implemented or validated software. Read `docs/ARCHITECTURE.md`, `docs/STAGES.md`, and `docs/IMPLEMENTATION_PLAN.md` before changing the design.

The user explicitly requested documentation only at this stage. Do not create service code, generated contracts, containers, or executable prototypes until implementation is requested.

## Engineering principles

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

The conversation selected Python 3.11, FastAPI/Uvicorn/asyncio for the gateway, `grpc.aio` and Protocol Buffers for internal streaming, Silero VAD FP32 through ONNX Runtime, Sherpa-ONNX for streaming Zipformer RNN-T, etcd with `aetcd` as the initial client candidate, NumPy, Pydantic Settings plus YAML, `uv`, Prometheus, Grafana, structured JSON logging, pytest/pytest-asyncio, Docker/Compose, and a custom asyncio load generator. Exact versions, native-library compatibility, model artifact, packaging, and platform support remain unverified. Treat these as selected direction or initial candidates, not tested facts.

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

