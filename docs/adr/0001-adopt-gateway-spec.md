# ADR 0001: Adopt the new gateway specification

- Date: 2026-12-04
- Status: accepted design direction by project owner; gateway implementation pending
- Scope: gateway documentation and integration design

## Context

The owner selected the newer Gateway Implementation Specification rather than the earlier gateway outline. The new handover is more detailed but its conceptual worker RPC/discovery examples do not match the implemented worker. Previous diagrams also carried a one-thread VAD default and left segmentation open. Consolidate one reviewable baseline before implementation.

## Decision

Adopt [GATEWAY_IMPLEMENTATION_SPEC.md](../GATEWAY_IMPLEMENTATION_SPEC.md). Retain the source handover's scope, baseline-first approach, components and G0–G9 milestones; reconcile integration examples with the actual worker and explicitly resolve operational edge choices in section 17.

| Area | Adopted gateway baseline |
|---|---|
| VAD | Silero ONNX FP32, 512-sample analysis frames, two executor threads, one operation/session |
| Segmentation | onset 0.50, offset 0.35, one onset frame, 200 ms pre-roll, 500 ms classified silence rounded to frame boundaries |
| Overlap | two outstanding utterances/session, at most one receiving new speech |
| PCM ownership | 32,000 bytes/session across retained buffers and in-flight raw samples; global bound additionally enforced |
| Placement | local discovery/status snapshots, eligibility and round robin; no separate scheduler service |
| Retry | two retries / three attempts maximum within 200 ms total; at most 100 ms acceptance wait per attempt; no retry after audio forwarding starts |
| Client contract | snake_case start_session/session_started, speech events, partial/final/error, cancel_utterance/end_session/session_ended |
| Native state | event loop owns application state; executor owns per-session VAD operations; cancellation does not release a running native permit early |

All numbers are provisional. Section 17 adds explicit conservative finite local limits, sample-boundary clipping, overload suppression until endpoint, graceful end_session, cancellation and readiness rules. These are design defaults, not tested behavior or capacity results.

Worker contract adaptations:

- Use RecognitionWorker.Recognize and RecognizeEvent, not conceptual ASRWorker/RecognizeResponse names.
- Use AllocateUtterance, AudioChunk.sequence/pcm and FinishUtterance.expected_chunk_count. Cancel the RPC; there is no CancelUtterance payload.
- Assign client result_sequence and session/attempt identity locally. Worker acceptance has no extra metadata.
- Discover /streaming-asr/v1/workers/<instance_id> with instance_id/address JSON. Use actual GetStatus fields and local freshness/generation; do not require unpublished model, protocol, status sequence or queue-age fields.
- Validate deployment compatibility as a homogeneous pool prerequisite. Any need for heterogeneous worker capabilities is a future explicit schema decision.

## Consequences

ARCHITECTURE.md, STREAMING_CONTRACT.md and IMPLEMENTATION_PLAN.md now point to the adopted spec. Older dotted client events, two total attempts, one VAD thread and two-second per-pending-utterance gateway buffering are superseded. Gateway changes do not retune the worker; retain its recorded capacity-one default, max batch four and zero intentional wait until measurements justify changes.

G0 audits integration and reports evidence; G1 is the first gateway code slice and requires its own approval. Existing worker benchmark evidence is retained; no new tests or gateway implementation are claimed by this decision. Native VAD state/concurrency and discovery watch compatibility must still pass their integration gates.
