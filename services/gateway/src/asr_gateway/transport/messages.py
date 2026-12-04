"""Map strict snake_case JSON controls and PCM frames into application inputs.

Validate size, exact fields, types and supported audio format at the transport
boundary. Ordering and session ownership belong to the session handler/manager.
"""

import json
from dataclasses import dataclass
from typing import Literal

from asr_gateway.domain.protocol import SessionError
from asr_gateway.domain.session import AudioFormat


@dataclass(frozen=True, slots=True)
class Control:
    kind: Literal["start_session", "end_session", "cancel_utterance"]
    audio: AudioFormat | None = None
    utterance_id: str | None = None


# Refuse duplicate JSON keys instead of letting the last key silently change a control.
def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate control field")
        result[key] = value
    return result


# Parse bounded JSON without Pydantic coercion of client-supplied protocol/format values.
def parse_control(text: str, max_bytes: int) -> Control:
    if len(text.encode("utf-8")) > max_bytes:
        raise SessionError("RESOURCE_EXHAUSTED", "control message exceeds byte ceiling")
    try:
        value = json.loads(text, object_pairs_hook=unique_object)
        if not isinstance(value, dict):
            raise ValueError("expected a control object")
        kind = value.get("type")
        if kind == "start_session":
            if set(value) != {"type", "protocol_version", "audio"}:
                raise ValueError("invalid start_session fields")
            if type(value["protocol_version"]) is not int or value["protocol_version"] != 1:
                raise ValueError("unsupported protocol_version")
            audio = value["audio"]
            if not isinstance(audio, dict) or set(audio) != {"sample_rate", "channels", "encoding"}:
                raise ValueError("invalid audio fields")
            return Control(
                "start_session",
                AudioFormat(audio["sample_rate"], audio["channels"], audio["encoding"]),
            )
        if kind == "end_session" and set(value) == {"type"}:
            return Control("end_session")
        if kind == "cancel_utterance" and set(value) == {"type", "utterance_id"}:
            identity = value["utterance_id"]
            if isinstance(identity, str) and identity and len(identity) <= 128:
                identity.encode("utf-8")
                return Control("cancel_utterance", utterance_id=identity)
        raise ValueError("unknown control or invalid fields")
    except (ValueError, TypeError, RecursionError) as exc:
        raise SessionError("INVALID_ARGUMENT", "malformed or unsupported control message") from exc


# Keep transport frame bounds separate from later sample assembly/combined PCM accounting.
def validate_pcm(pcm: bytes) -> None:
    if not pcm or len(pcm) % 2:
        raise SessionError("INVALID_ARGUMENT", "PCM must contain complete 16-bit samples")
    if len(pcm) > 3200:
        raise SessionError("RESOURCE_EXHAUSTED", "PCM message exceeds 100 ms")
