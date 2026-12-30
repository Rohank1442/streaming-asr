"""Drive bounded WebSocket sessions or direct worker RPCs with concurrent I/O.

Clients validate identifiers, result order and terminal completion. Failures
are observations, never substituted transcripts; cancellation joins sender and
reader tasks and closes only the call/channel/socket owned by this client.
"""

import asyncio
import json
from time import perf_counter
from typing import Any
from uuid import uuid4

import grpc
from asr_contracts.v1 import recognition_pb2 as pb
from asr_contracts.v1.rpc import recognition_rpc
from websockets.asyncio.client import connect

from gateway_benchmark.workload import RATE, Program, pace


class ClientFailure(Exception):
    # Preserve transport/application codes separately from a diagnostic message.
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class Measurement:
    # Keep per-connection summaries bounded; never retain one record per audio chunk/partial.
    def __init__(self, program: Program) -> None:
        self.program = program
        self.clock = perf_counter
        self.row: dict[str, Any] = {
            "code": "ok",
            "chunks_sent": 0,
            "samples_sent": 0,
            "partials": 0,
            "finals": [],
            "errors": [],
            "utterance_errors_by_code": {},
            "pacing_lag_count": 0,
            "pacing_lag_sum_seconds": 0.0,
            "pacing_lag_max_seconds": 0.0,
            "pacing_lag_over_20ms": 0,
            "write_max_seconds": 0.0,
            "endpoint_to_final_seconds": [],
        }
        self.epoch: float | None = None
        self.first_audio: float | None = None
        self.first_partial: float | None = None
        self.finished_at: float | None = None
        self.text_bytes = 0

    # Pace from the original epoch, reporting lateness and writes separately from inference.
    async def send(self, write: Any) -> None:
        self.epoch = self.clock()
        for offset, pcm in self.program.chunks():
            # Capture pacing exposes only samples that would already have been collected.
            due_sample = offset + (len(pcm) // 2 if self.program.capture_paced else 0)
            lag = await pace(self.epoch + due_sample / RATE, self.clock)
            self.row["pacing_lag_count"] += 1
            self.row["pacing_lag_sum_seconds"] += lag
            self.row["pacing_lag_max_seconds"] = max(self.row["pacing_lag_max_seconds"], lag)
            self.row["pacing_lag_over_20ms"] += lag > 0.02
            started = self.clock()
            if self.first_audio is None:
                self.first_audio = started
            await write(pcm, self.row["chunks_sent"])
            self.row["write_max_seconds"] = max(
                self.row["write_max_seconds"], self.clock() - started
            )
            self.row["chunks_sent"] += 1
            self.row["samples_sent"] += len(pcm) // 2
        # Do not shorten the final PCM period by ending immediately after its send.
        await pace(self.epoch + self.program.seconds, self.clock)

    # A useful partial is defined as a non-whitespace hypothesis, not an accuracy guarantee.
    def partial(self, text: str) -> None:
        if not text.strip():
            raise ClientFailure("protocol_error", "empty partial")
        if self.first_partial is None:
            self.first_partial = self.clock()
        self.row["partials"] += 1

    # Bound recorded recognition text across all finals, including pathological responders.
    def final(self, text: str) -> None:
        self.text_bytes += len(text.encode())
        if self.text_bytes > 131072:
            raise ClientFailure("client_limit", "session transcript exceeds 128 KiB")
        self.row["finals"].append(text)

    # Report only timestamps actually observed; missing annotations do not become zeros.
    def complete(self) -> dict[str, Any]:
        self.row["input_seconds"] = self.program.seconds
        self.row["source_speech_annotation"] = self.program.clip.speech_start is not None
        if self.first_audio is not None and self.finished_at is not None:
            elapsed = self.finished_at - self.first_audio
            self.row["paced_wall_rtf"] = elapsed / self.program.seconds
            if self.first_partial is not None:
                self.row["first_audio_to_partial_seconds"] = self.first_partial - self.first_audio
                if self.program.annotated_onset is not None and self.epoch is not None:
                    self.row["annotated_onset_to_partial_seconds"] = (
                        self.first_partial - self.epoch - self.program.annotated_onset
                    )
            if self.program.clip.speech_end is not None and self.epoch is not None:
                source_end = (
                    round(self.program.leading_seconds * RATE) / RATE
                    + (self.program.cycles - 1)
                    * (
                        self.program.clip.seconds
                        + round(self.program.silence_seconds * RATE) / RATE
                    )
                    + self.program.clip.speech_end
                )
                self.row["annotated_last_end_to_session_complete_seconds"] = (
                    self.finished_at - self.epoch - source_end
                )
        return self.row


# Join both directions on every exit; a failed reader must not leave the sender streaming audio.
async def duplex(sender: Any, receiver: Any) -> None:
    tasks = [asyncio.create_task(sender), asyncio.create_task(receiver)]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


# Validate independent utterances while preserving session-scoped versus turn-scoped failures.
async def gateway_session(url: str, program: Program, timeout: float) -> dict[str, Any]:
    measurement = Measurement(program)
    row = measurement.row
    turns: dict[str, dict[str, Any]] = {}
    started = measurement.clock()
    try:
        async with asyncio.timeout(timeout):
            async with connect(
                url,
                proxy=None,
                compression=None,
                max_queue=4,
                max_size=262144,
                open_timeout=min(5, timeout),
                close_timeout=2,
            ) as ws:
                await ws.send(
                    json.dumps(
                        {
                            "type": "start_session",
                            "protocol_version": 1,
                            "audio": {"sample_rate": RATE, "channels": 1, "encoding": "pcm_s16le"},
                        }
                    )
                )
                initialized = json.loads(await ws.recv())
                if initialized.get("type") == "error":
                    raise ClientFailure(
                        initialized.get("code", "unknown"),
                        initialized.get("message", "initialization failed"),
                    )
                if initialized.get("type") != "session_started" or not initialized.get(
                    "session_id"
                ):
                    raise ClientFailure("protocol_error", "expected session_started")
                row["session_id"] = initialized["session_id"]
                row["initialization_seconds"] = measurement.clock() - started

                # The writer sends only raw PCM and one terminal control on this WebSocket.
                async def write(pcm: bytes, sequence: int) -> None:
                    await ws.send(pcm)

                # Seal input only after the complete program, including trailing silence.
                async def send() -> None:
                    await measurement.send(write)
                    row["end_session_sent"] = True
                    await ws.send(json.dumps({"type": "end_session"}))

                # Track a finite set of turn states; final arrival may interleave across turns.
                async def read() -> None:
                    for _ in range(100000):
                        event = json.loads(await ws.recv())
                        if event.get("session_id") != row["session_id"]:
                            raise ClientFailure(
                                "protocol_error", "event belongs to another session"
                            )
                        kind, identity = event.get("type"), event.get("utterance_id")
                        if kind == "speech_started":
                            if not isinstance(identity, str) or not identity or identity in turns:
                                raise ClientFailure("protocol_error", "invalid utterance start")
                            if len(turns) >= 4096:
                                raise ClientFailure("client_limit", "too many utterances")
                            turns[identity] = {"sequence": 0, "terminal": False, "ended": None}
                        elif kind in ("speech_ended", "partial", "final"):
                            if identity not in turns:
                                raise ClientFailure("protocol_error", "unknown utterance")
                            turn = turns[identity]
                            if kind == "speech_ended":
                                if turn["ended"] is not None:
                                    raise ClientFailure("protocol_error", "duplicate endpoint")
                                turn["ended"] = measurement.clock()
                                continue
                            if (
                                turn["terminal"]
                                or type(event.get("result_sequence")) is not int
                                or (event["result_sequence"] != turn["sequence"])
                            ):
                                raise ClientFailure("protocol_error", "invalid transcript sequence")
                            turn["sequence"] += 1
                            text = event.get("text")
                            if not isinstance(text, str):
                                raise ClientFailure("protocol_error", "missing transcript text")
                            if kind == "partial":
                                measurement.partial(text)
                            else:
                                if turn["ended"] is None:
                                    raise ClientFailure("protocol_error", "final before endpoint")
                                measurement.final(text)
                                row["endpoint_to_final_seconds"].append(
                                    measurement.clock() - turn["ended"]
                                )
                                turn["terminal"] = True
                        elif kind == "error":
                            code = str(event.get("code", "unknown"))
                            if event.get("scope") != "utterance" or identity not in turns:
                                raise ClientFailure(
                                    code, str(event.get("message", "session error"))
                                )
                            if turns[identity]["terminal"]:
                                raise ClientFailure("protocol_error", "duplicate terminal outcome")
                            turns[identity]["terminal"] = True
                            row["utterance_errors_by_code"][code] = (
                                row["utterance_errors_by_code"].get(code, 0) + 1
                            )
                            if len(row["errors"]) < 64:
                                row["errors"].append({"utterance_id": identity, "code": code})
                            row["code"] = "utterance_error"
                        elif kind == "session_ended":
                            if not row.get("end_session_sent") or not all(
                                turn["terminal"] for turn in turns.values()
                            ):
                                raise ClientFailure("protocol_error", "session ended prematurely")
                            row["utterances"] = len(turns)
                            row["session_ended"] = True
                            measurement.finished_at = measurement.clock()
                            return
                        else:
                            raise ClientFailure("protocol_error", "unexpected gateway event")
                    raise ClientFailure("client_limit", "too many server events")

                await duplex(send(), read())
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        row.update(
            code=exc.code if isinstance(exc, ClientFailure) else type(exc).__name__,
            error=str(exc)[:512],
        )
    row["connection_wall_seconds"] = measurement.clock() - started
    return measurement.complete()


# Compare the same source program against unchanged worker wire semantics, with no retry/replay.
async def direct_session(address: str, program: Program, timeout: float) -> dict[str, Any]:
    measurement = Measurement(program)
    row = measurement.row
    identity = uuid4().hex
    started = measurement.clock()
    try:
        async with asyncio.timeout(timeout), grpc.aio.insecure_channel(address) as channel:
            rpc = recognition_rpc(channel)(timeout=timeout)
            try:
                await rpc.write(
                    pb.RecognizeRequest(
                        allocate=pb.AllocateUtterance(
                            utterance_id=identity,
                            audio_format=pb.AudioFormat(
                                sample_rate_hz=RATE,
                                channels=1,
                                encoding=pb.AUDIO_ENCODING_PCM_S16LE,
                            ),
                        )
                    )
                )
                accepted = await rpc.read()
                if (
                    accepted is grpc.aio.EOF
                    or accepted.utterance_id != identity
                    or not (accepted.HasField("accepted"))
                ):
                    raise ClientFailure("protocol_error", "expected matching acceptance")
                row["initialization_seconds"] = measurement.clock() - started

                # Sequence is per RPC; acceptance has already been consumed before this runs.
                async def write(pcm: bytes, sequence: int) -> None:
                    await rpc.write(
                        pb.RecognizeRequest(audio=pb.AudioChunk(sequence=sequence, pcm=pcm))
                    )

                # Worker finalization requires a valid count followed by client half-close.
                async def send() -> None:
                    await measurement.send(write)
                    row["finish_at"] = measurement.clock()
                    await rpc.write(
                        pb.RecognizeRequest(
                            finish=pb.FinishUtterance(expected_chunk_count=row["chunks_sent"])
                        )
                    )
                    await rpc.done_writing()

                # Success requires exactly one final and the subsequent OK terminal status.
                async def read() -> None:
                    final = False
                    while (event := await rpc.read()) is not grpc.aio.EOF:
                        if event.utterance_id != identity or final:
                            raise ClientFailure("protocol_error", "invalid worker event order")
                        if event.HasField("partial"):
                            measurement.partial(event.partial.text)
                        elif event.HasField("final") and "finish_at" in row:
                            measurement.final(event.final.text)
                            row["finish_to_final_seconds"] = measurement.clock() - row["finish_at"]
                            final = True
                        else:
                            raise ClientFailure("protocol_error", "unexpected worker event")
                    if not final or await rpc.code() != grpc.StatusCode.OK:
                        raise ClientFailure("protocol_error", "missing final plus OK")
                    measurement.finished_at = measurement.clock()
                    row["utterances"] = 1

                await duplex(send(), read())
            finally:
                rpc.cancel()
    except asyncio.CancelledError:
        raise
    except grpc.aio.AioRpcError as exc:
        row.update(code=exc.code().name, error=exc.details()[:512])
    except Exception as exc:
        row.update(
            code=exc.code if isinstance(exc, ClientFailure) else type(exc).__name__,
            error=str(exc)[:512],
        )
    row.pop("finish_at", None)
    row["connection_wall_seconds"] = measurement.clock() - started
    return measurement.complete()
