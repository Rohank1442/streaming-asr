"""Validate immutable gateway settings before starting the listener.

Built-in defaults are overridden by an explicitly selected YAML file, then
ASR_GATEWAY_ environment variables. Limits are provisional development values;
the composed components enforce their runtime bounds while retaining ownership.
"""

from ipaddress import IPv6Address
from pathlib import Path
from typing import Annotated, Any, Literal, Self
from urllib.parse import urlsplit

import yaml
from pydantic import Field, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

PositiveInt = Annotated[int, Field(gt=0)]
PositiveSeconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class GatewaySettings(BaseSettings):
    """Validated configuration shared by gateway composition and application code."""

    model_config = SettingsConfigDict(
        env_prefix="ASR_GATEWAY_", frozen=True, extra="forbid", validate_default=True
    )

    host: str = "127.0.0.1"
    port: Annotated[int, Field(ge=1, le=65535)] = 8000
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    profiling_mode: Literal["off", "summary", "trace"] = "off"
    profiling_max_events: PositiveInt = 10000
    vad_diagnostics: bool = False
    loop_diagnostics: bool = False
    allocation_diagnostics: bool = False
    sample_rate_hz: Literal[16000] = 16000
    channels: Literal[1] = 1
    encoding: Literal["pcm_s16le"] = "pcm_s16le"
    # Nominal client pacing; protocol still accepts any aligned message up to 100 ms.
    client_chunk_samples: Literal[320, 512, 1536] = 320
    # Bound outgoing worker PCM independently of the nominal client chunk (2..3200 bytes).
    worker_packet_max_samples: Annotated[int, Field(ge=1, le=1600)] = 320
    vad_frame_samples: Literal[512] = 512
    vad_threads: PositiveInt = 2
    # Size one preserves direct dispatch; larger groups combine only ready frames.
    vad_batch_size: Annotated[int, Field(ge=1, le=4)] = 1
    vad_intra_op_threads: PositiveInt = 1
    vad_inter_op_threads: PositiveInt = 1
    max_vad_jobs: PositiveInt = 32
    max_vad_operations_per_session: Literal[1] = 1
    vad_model_path: Path | None = None
    onset_probability: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] = 0.50
    offset_probability: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] = 0.35
    onset_frames: PositiveInt = 1
    pre_roll_ms: PositiveInt = 200
    endpoint_silence_ms: PositiveInt = 500
    max_sessions: PositiveInt = 32
    max_outstanding_utterances_per_session: PositiveInt = 2
    max_terminal_utterances: PositiveInt = 64
    max_session_audio_bytes: PositiveInt = 32000
    max_pending_audio_bytes: PositiveInt = 1024000
    max_worker_entries: PositiveInt = 32
    max_worker_channels: PositiveInt = 32
    max_status_polls: PositiveInt = 8
    max_allocation_jobs: PositiveInt = 64
    discovery_request_seconds: PositiveSeconds = 1.0
    discovery_watch_seconds: PositiveSeconds = 5.0
    discovery_retry_seconds: PositiveSeconds = 0.25
    max_discovery_response_bytes: PositiveInt = 262144
    observability_interval_seconds: PositiveSeconds = 0.25
    status_poll_ms: PositiveInt = 500
    status_rpc_timeout_ms: PositiveInt = 300
    status_max_age_ms: PositiveInt = 1500
    acceptance_timeout_ms: PositiveInt = 100
    allocation_timeout_ms: PositiveInt = 200
    max_allocation_retries: Annotated[int, Field(ge=0)] = 2
    max_outbound_messages: PositiveInt = 64
    max_outbound_bytes: PositiveInt = 262144
    max_control_bytes: PositiveInt = 4096
    max_inbound_messages: PositiveInt = 4
    initialization_seconds: PositiveSeconds = 5.0
    websocket_write_seconds: PositiveSeconds = 2.0
    worker_write_seconds: PositiveSeconds = 2.0
    shutdown_grace_seconds: PositiveSeconds = 30.0
    inactivity_seconds: PositiveSeconds = 5.0
    finalization_seconds: PositiveSeconds = 2.0
    max_utterance_seconds: PositiveSeconds = 60.0
    etcd_endpoint: str = "http://127.0.0.1:2379"
    discovery_prefix: str = "/streaming-asr/v1/workers/"

    # Environment values outrank YAML passed as constructor data; do not read implicit dotenv files.
    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return env_settings, init_settings

    # Reject YAML booleans masquerading as integer/float configuration values.
    @field_validator("*", mode="before")
    @classmethod
    def reject_booleans(cls, value: object, info: ValidationInfo) -> object:
        if isinstance(value, bool) and info.field_name not in (
            "vad_diagnostics",
            "loop_diagnostics",
            "allocation_diagnostics",
        ):
            raise ValueError("boolean values are not valid gateway settings")
        return value

    # Environment strings still need integer parsing before fixed baseline values are checked.
    @field_validator(
        "sample_rate_hz",
        "channels",
        "client_chunk_samples",
        "vad_frame_samples",
        "max_vad_operations_per_session",
        mode="before",
    )
    @classmethod
    def parse_baseline_integers(cls, value: object) -> object:
        if isinstance(value, str):
            try:
                return int(value)
            except ValueError:
                pass
        return value

    # Uvicorn expects a host value, not a URL or an endpoint including a port.
    @field_validator("host")
    @classmethod
    def validate_bind_host(cls, value: str) -> str:
        if any(char in value for char in "/?#@[]"):
            raise ValueError("host must be a bare hostname or IP address")
        if ":" in value:
            try:
                IPv6Address(value)
            except ValueError as exc:
                raise ValueError("host must not include a port") from exc
        return value

    # Fail early on host/URL syntax instead of accepting credentials or paths as endpoints.
    @field_validator("host", "etcd_endpoint", "discovery_prefix")
    @classmethod
    def validate_addresses(cls, value: str) -> str:
        if not value or any(char.isspace() for char in value):
            raise ValueError("address/prefix must be nonempty and contain no whitespace")
        return value

    # Validate units and cross-field invariants without turning provisional values into constants.
    @model_validator(mode="after")
    def validate_relationships(self) -> Self:
        endpoint = urlsplit(self.etcd_endpoint)
        try:
            port = endpoint.port
        except ValueError as exc:
            raise ValueError("etcd_endpoint must contain a valid port") from exc
        if (
            endpoint.scheme not in ("http", "https")
            or not endpoint.hostname
            or not port
            or endpoint.username is not None
            or endpoint.password is not None
            or endpoint.path not in ("", "/")
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValueError("etcd_endpoint must be an HTTP(S) host:port without credentials")
        if not self.discovery_prefix.startswith("/") or not self.discovery_prefix.endswith("/"):
            raise ValueError("discovery_prefix must start and end with /")
        if self.offset_probability >= self.onset_probability:
            raise ValueError("offset_probability must be below onset_probability")
        if self.acceptance_timeout_ms > self.allocation_timeout_ms:
            raise ValueError("acceptance_timeout_ms must not exceed allocation_timeout_ms")
        if self.status_max_age_ms < max(self.status_poll_ms, self.status_rpc_timeout_ms):
            raise ValueError("status_max_age_ms must cover a poll interval and RPC timeout")
        if self.max_session_audio_bytes % 2 or self.max_pending_audio_bytes % 2:
            raise ValueError("PCM byte ceilings must contain complete 16-bit samples")
        if self.max_pending_audio_bytes < self.max_session_audio_bytes:
            raise ValueError("global PCM ceiling must accommodate one session's PCM ceiling")
        if self.max_session_audio_bytes < max(self.pre_roll_ms * 32, self.vad_frame_samples * 2):
            raise ValueError("session PCM ceiling must accommodate pre-roll and a VAD frame")
        if self.vad_model_path is not None and not self.vad_model_path.is_file():
            raise ValueError("vad_model_path must refer to an existing model file")
        return self


# Read only the explicit YAML path; missing, malformed or unknown settings must fail clearly.
def load_settings(path: Path | None = None) -> GatewaySettings:
    # YAML values are untyped input; GatewaySettings validates every field below.
    values: dict[str, Any] = {}
    if path is not None:
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ValueError(f"could not read gateway configuration: {path}") from exc
        if loaded is not None and not isinstance(loaded, dict):
            raise ValueError("gateway YAML must contain a mapping")
        values = loaded or {}
        if not all(isinstance(key, str) for key in values):
            raise ValueError("gateway YAML keys must be strings")
    return GatewaySettings(**values)
