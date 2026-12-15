"""Shared domain models and protocols for LocalColab Phase 1."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field


class AuthMode(StrEnum):
    """Supported official `google-colab-cli` authentication modes."""

    OAUTH2 = "oauth2"
    ADC = "adc"


class SessionStatus(StrEnum):
    """Lifecycle states for a LocalColab-managed session."""

    IDLE = "idle"
    PROVISIONING = "provisioning"
    PROVISIONED = "provisioned"
    STARTING = "starting"
    READY = "ready"
    DISCONNECTED = "disconnected"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"
    CLEANUP_UNKNOWN = "cleanup_unknown"


@dataclass(frozen=True)
class CommandResult:
    """Captured result from executing an external command without a shell."""

    args: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str


class ColabSessionInfo(BaseModel):
    """Structured metadata parsed from official `colab sessions` / `colab status`."""

    model_config = ConfigDict(extra="forbid")

    name: str
    endpoint: str
    hardware: str
    shape: str
    variant: str
    status: str | None = None


class ExecResult(BaseModel):
    """Result of executing remote code or a one-shot SSH command."""

    model_config = ConfigDict(extra="forbid")

    returncode: int
    stdout: str
    stderr: str


class StopResult(BaseModel):
    """Result of attempting to terminate a LocalColab-managed Colab runtime."""

    model_config = ConfigDict(extra="forbid")

    session_name: str
    confirmed: bool
    message: str
    still_active_on_backend: bool = False
    local_access_closed: bool = True
    terminated_local_pids: list[int] = Field(default_factory=list)
    remote_server_stopped: bool | None = None
    orphan_check_performed: bool = True
    orphaned_pids: list[int] = Field(default_factory=list)
    next_action: str | None = None


class SessionRecord(BaseModel):
    """Persisted non-secret metadata for a LocalColab session.

    `extra="forbid"` rejects accidental persistence of secret fields (tokens,
    API keys, credentials).
    """

    model_config = ConfigDict(extra="forbid")

    session_id: str
    colab_session_name: str
    colab_endpoint: str | None = None
    model_input: str
    requested_gpu: str | None = None
    actual_gpu: str | None = None
    machine_shape: str | None = None
    local_port: int = 8080
    hf_token_env: str | None = None
    auth_mode: AuthMode = AuthMode.OAUTH2
    status: SessionStatus = SessionStatus.PROVISIONING
    managed_by_localcolab: bool = True
    created_at: datetime
    updated_at: datetime
    last_error: str | None = None
    repo_id: str | None = None
    revision: str | None = None
    selected_quant: str | None = None
    selected_context: int | None = None
    parallel_slots: int | None = None
    kv_cache_type: str | None = None
    tool_calling_supported: bool | None = None
    build_id: str | None = None
    build_transfer_path: str | None = None
    build_transfer_mode: str | None = None
    vram_total_mib: int | None = None
    local_process_pid: int | None = None
    local_process_starttime: int | None = None
    tunnel_pids: list[int] = Field(default_factory=list)
    tunnel_pid_starttimes: dict[int, int] = Field(default_factory=dict)
    readiness_speed_tok_s: float | None = None
    readiness_latency_ms: float | None = None


class ProvisionOutcome(BaseModel):
    """Result of Phase 1 runtime provisioning via `SessionLifecycle`."""

    model_config = ConfigDict(extra="forbid")

    record: SessionRecord
    colab_info: ColabSessionInfo
    gpu_changed: bool = False
    notes: list[str] = Field(default_factory=list)


class CommandRunner(Protocol):
    """Protocol for subprocess execution (never using `shell=True`)."""

    def run(
        self,
        args: Sequence[str],
        *,
        input_text: str | None = None,
        timeout: float | None = None,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult: ...


class SessionStoreProtocol(Protocol):
    """Protocol for persisted local session state management."""

    def get_active(self) -> SessionRecord | None: ...

    def get_last(self) -> SessionRecord | None: ...

    def begin_provisioning(self, record: SessionRecord) -> SessionRecord: ...

    def update_active(self, record: SessionRecord) -> SessionRecord: ...

    def mark_failed_and_clear_active(self, error_summary: str) -> SessionRecord | None: ...

    def clear_active(
        self, final_status: SessionStatus = SessionStatus.STOPPED
    ) -> SessionRecord | None: ...


class ColabAdapterProtocol(Protocol):
    """Protocol encapsulating all official `google-colab-cli` interactions."""

    def detect_and_verify(self) -> str: ...

    def check_auth(self, *, timeout: float = 15.0) -> None: ...

    def check_version(self) -> str: ...

    def get_auth_guidance(self) -> str: ...

    def normalize_gpu(self, gpu: str) -> str: ...

    def provision(
        self,
        session_name: str,
        gpu: str | None = None,
        *,
        high_mem: bool = False,
        timeout: float = 180.0,
    ) -> ColabSessionInfo: ...

    def list_sessions(self) -> list[ColabSessionInfo]: ...

    def get_status(self, session_name: str) -> ColabSessionInfo | None: ...

    def exec_code(
        self,
        session_name: str,
        *,
        code: str | None = None,
        file_path: Path | None = None,
        timeout: float = 60.0,
        env: Mapping[str, str] | None = None,
    ) -> ExecResult: ...

    def exec_ssh_command(
        self,
        session_name: str,
        command: Sequence[str],
        *,
        identity: Path | None = None,
        force: bool = False,
        timeout: float = 60.0,
    ) -> ExecResult: ...

    def upload_file(
        self,
        session_name: str,
        local_path: Path,
        remote_path: str,
        *,
        timeout: float = 300.0,
    ) -> None: ...

    def download_file(
        self,
        session_name: str,
        remote_path: str,
        local_path: Path,
        *,
        timeout: float = 300.0,
    ) -> None: ...

    def list_files(self, session_name: str, remote_path: str = "content") -> list[str]: ...

    def remove_file(self, session_name: str, remote_path: str) -> None: ...

    def build_ssh_proxy_command(
        self,
        session_name: str,
        *,
        identity: Path | None = None,
        force: bool = False,
    ) -> list[str]: ...

    def stop_session(
        self,
        session_name: str,
        *,
        endpoint: str | None = None,
    ) -> StopResult: ...

    def mount_drive(
        self,
        session_name: str,
        mount_path: str = "/content/drive",
        *,
        timeout: float = 600.0,
    ) -> None: ...
