"""Shared Phase 2 schemas, constants, and versioned Agent protocol contracts."""

from __future__ import annotations

import json
import re
import secrets
from collections.abc import Mapping
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from localcolab.errors import AgentMismatchError, InvalidInputError
from localcolab.models import ColabAdapterProtocol

PROTOCOL_VERSION = "1.0"
BUILD_PROFILE_VERSION = 1

PINNED_LLAMA_CPP_REPO = "https://github.com/ggml-org/llama.cpp.git"
PINNED_LLAMA_CPP_TAG = "v1.1.1"
PINNED_LLAMA_CPP_COMMIT = "1579b02545274244eb159d204218d8dfab37baf0"

CONTROL_SECRET_HEADER = "X-LocalColab-Control-Secret"
ARCHIVE_SHA256_HEADER = "X-LocalColab-SHA256"

DEFAULT_BUILD_POLL_INTERVAL_SECONDS = 5.0
DEFAULT_BUILD_DEADLINE_SECONDS = 7200.0

API_KEY_PREFIX = "lc_sk_"
DEFAULT_PARALLEL_TARGET = 4
DEFAULT_MAX_QUEUE_SIZE = 16
DEFAULT_ADMISSION_RATE_PER_SEC = 4.0
DEFAULT_REQUEST_TIMEOUT_SECONDS = 300.0
DEFAULT_CONNECT_TIMEOUT_SECONDS = 10.0
DEFAULT_MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024


def generate_control_secret() -> str:
    """Generate a cryptographically secure per-session control secret."""
    return secrets.token_urlsafe(32)


def generate_api_key() -> str:
    """Generate a cryptographically secure per-session local gateway API key."""
    return f"{API_KEY_PREFIX}{secrets.token_urlsafe(32)}"


_SHA256_HEX_RE = re.compile(r"[0-9a-fA-F]{64}")


class AgentArtifactManifest(BaseModel):
    """Manifest describing the bundled version-matched LocalColab Agent artifact."""

    model_config = ConfigDict(extra="forbid")

    agent_version: str
    protocol_version: str = PROTOCOL_VERSION
    filename: str
    sha256: str
    size_bytes: int
    files: list[str] = Field(default_factory=list)

    @field_validator("sha256")
    @classmethod
    def _validate_sha256_hex(cls, value: str) -> str:
        if not value.isascii() or not _SHA256_HEX_RE.fullmatch(value):
            raise ValueError("sha256 must be a 64-character hexadecimal SHA-256 digest.")
        return value


class RuntimeEnvironmentInfo(BaseModel):
    """Inspected hardware and software metadata inside a Colab runtime."""

    model_config = ConfigDict(extra="forbid")

    gpu_name: str
    gpu_compute_capability: str
    cuda_arch: str
    vram_total_mib: int
    vram_free_mib: int
    driver_version: str
    cuda_version: str
    compiler_version: str | None = None
    cmake_version: str | None = None
    os_info: str = "Linux"
    glibc_version: str | None = None
    cpu_count: int = 1
    ram_total_mib: int = 0
    ram_available_mib: int = 0
    disk_total_mib: int = 0
    disk_free_mib: int = 0


class BuildProfile(BaseModel):
    """Recorded build profile for a compiled `llama.cpp` server artifact."""

    model_config = ConfigDict(extra="forbid")

    build_profile_version: int = BUILD_PROFILE_VERSION
    llama_cpp_repo: str = PINNED_LLAMA_CPP_REPO
    llama_cpp_tag: str = PINNED_LLAMA_CPP_TAG
    llama_cpp_commit: str = PINNED_LLAMA_CPP_COMMIT
    gpu_name: str
    gpu_compute_capability: str
    cuda_arch: str
    cuda_version: str
    driver_version: str
    compiler_version: str | None = None
    cmake_version: str | None = None
    glibc_version: str | None = None
    cmake_flags: list[str] = Field(default_factory=list)
    targets: list[str] = Field(default_factory=lambda: ["llama-server"])
    required_shared_libs: list[str] = Field(default_factory=list)


class CacheEntryMetadata(BaseModel):
    """Metadata stored alongside a cached `llama.cpp` build archive."""

    model_config = ConfigDict(extra="forbid")

    build_id: str
    created_at: datetime
    archive_filename: str = "build.tar.gz"
    archive_sha256: str
    archive_size_bytes: int
    binary_sha256: str
    shared_lib_sha256s: dict[str, str] = Field(default_factory=dict)
    profile: BuildProfile
    verified_at: datetime | None = None
    smoke_test_passed: bool = False
    drive_remote_path: str | None = None
    drive_sha256: str | None = None


class CompatibilityResult(BaseModel):
    """Outcome of checking whether a cached build is compatible with a runtime."""

    model_config = ConfigDict(extra="forbid")

    compatible: bool
    reasons: list[str] = Field(default_factory=list)


class CacheVerificationResult(BaseModel):
    """Outcome of verifying a locally cached `llama.cpp` build."""

    model_config = ConfigDict(extra="forbid")

    build_id: str
    valid: bool
    reasons: list[str] = Field(default_factory=list)
    entry: CacheEntryMetadata | None = None


class RemoteSmokeTestResult(BaseModel):
    """Outcome of verifying and smoke-testing a cached build inside Colab."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    binary_sha256: str | None = None
    missing_shared_libs: list[str] = Field(default_factory=list)
    version_output: str = ""
    error: str | None = None


class DriveTransferResult(BaseModel):
    """Outcome of an optional Google Drive build upload (or explicit skip)."""

    model_config = ConfigDict(extra="forbid")

    build_id: str
    skipped: bool = False
    uploaded: bool = False
    remote_path: str | None = None
    sha256: str | None = None
    verified: bool = False
    message: str = ""


class BuildTransferPath(StrEnum):
    """Observed acquisition path for the verified `llama-server` build on Colab."""

    GITHUB_RELEASE = "github_release"
    SSH_LOOPBACK_UPLOAD = "ssh_loopback_upload"
    IN_COLAB_BUILD = "in_colab_build"


class BuildTransferMode(StrEnum):
    """Configured preference for delivering a prebuilt `llama-server` artifact."""

    AUTO = "auto"
    GITHUB_RELEASE = "github_release"
    SSH_UPLOAD = "ssh_upload"


class PinnedBuildRelease(BaseModel):
    """Verified prebuilt `llama.cpp` GitHub release pinned by SHA-256."""

    model_config = ConfigDict(extra="forbid")

    build_id: str
    url: str
    archive_filename: str
    archive_sha256: str
    archive_size_bytes: int
    binary_sha256: str
    profile: BuildProfile

    def to_cache_metadata(self, *, created_at: datetime | None = None) -> CacheEntryMetadata:
        """Convert this pinned release into a verified `CacheEntryMetadata` entry."""
        timestamp = created_at or datetime(2026, 12, 12, 1, 30, 32, tzinfo=UTC)
        return CacheEntryMetadata(
            build_id=self.build_id,
            created_at=timestamp,
            archive_filename=self.archive_filename,
            archive_sha256=self.archive_sha256,
            archive_size_bytes=self.archive_size_bytes,
            binary_sha256=self.binary_sha256,
            profile=self.profile,
            verified_at=timestamp,
            smoke_test_passed=True,
        )


PINNED_BUILD_RELEASES: tuple[PinnedBuildRelease, ...] = (
    PinnedBuildRelease(
        build_id="llama-v1.1.1-sm75-cuda13.0-1579b025",
        url=(
            "https://github.com/ahmed62001/localcolab-builds/releases/download/"
            "llama-v1.1.1-sm75-cuda13.0-1579b025/"
            "llama-v1.1.1-sm75-cuda13.0-1579b025.tar.gz"
        ),
        archive_filename="llama-v1.1.1-sm75-cuda13.0-1579b025.tar.gz",
        archive_sha256="c93c58b8a8f2c0efd3b2f06e331c57546daaf303860741a6ebf483775b6a35d5",
        archive_size_bytes=188585240,
        binary_sha256="c7897f950e0f671159928b0ccf849b750d93b30e017cfe1fdcf7d9d82d5d1ede",
        profile=BuildProfile(
            build_profile_version=BUILD_PROFILE_VERSION,
            llama_cpp_repo=PINNED_LLAMA_CPP_REPO,
            llama_cpp_tag=PINNED_LLAMA_CPP_TAG,
            llama_cpp_commit=PINNED_LLAMA_CPP_COMMIT,
            gpu_name="Tesla T4",
            gpu_compute_capability="7.5",
            cuda_arch="75",
            cuda_version="13.0",
            driver_version="580.82.07",
            glibc_version="2.39",
        ),
    ),
    PinnedBuildRelease(
        build_id="llama-v1.1.1-sm89-cuda13.0-1579b025",
        url=(
            "https://github.com/ahmed62001/localcolab-builds/releases/download/"
            "llama-v1.1.1-sm89-cuda13.0-1579b025/"
            "llama-v1.1.1-sm89-cuda13.0-1579b025.tar.gz"
        ),
        archive_filename="llama-v1.1.1-sm89-cuda13.0-1579b025.tar.gz",
        archive_sha256="d04e28a9d6d08e5fa3b1ed1e727273c91d18d5608621b1cbb339009f90f61bef",
        archive_size_bytes=179289957,
        binary_sha256="c7897f950e0f671159928b0ccf849b750d93b30e017cfe1fdcf7d9d82d5d1ede",
        profile=BuildProfile(
            build_profile_version=BUILD_PROFILE_VERSION,
            llama_cpp_repo=PINNED_LLAMA_CPP_REPO,
            llama_cpp_tag=PINNED_LLAMA_CPP_TAG,
            llama_cpp_commit=PINNED_LLAMA_CPP_COMMIT,
            gpu_name="Tesla L4",
            gpu_compute_capability="8.9",
            cuda_arch="89",
            cuda_version="13.0",
            driver_version="none-cpu-cross-compile",
            glibc_version="2.39",
        ),
    ),
)


class ReleaseDownloadResult(BaseModel):
    """Outcome of downloading and verifying a pinned prebuilt release archive."""

    model_config = ConfigDict(extra="forbid")

    build_id: str
    url: str
    archive_sha256: str
    archive_size_bytes: int
    elapsed_seconds: float = 0.0
    verified: bool = True


class ControlAction(StrEnum):
    """Supported Agent control actions (Phases 2, 3, and 5)."""

    HEALTH = "health"
    INSPECT_RUNTIME = "inspect_runtime"
    BUILD_LLAMA = "build_llama"
    BUILD_STATUS = "build_status"
    BUILD_LOG = "build_log"
    VERIFY_CACHED_BUILD = "verify_cached_build"
    UPLOAD_DRIVE = "upload_drive"
    DOWNLOAD_RELEASE_BUILD = "download_release_build"
    DOWNLOAD_MODEL = "download_model"
    DOWNLOAD_STATUS = "download_status"
    START_SERVER = "start_server"
    SERVER_STATUS = "server_status"
    STOP_SERVER = "stop_server"
    COLLECT_METRICS = "collect_metrics"
    GET_LOGS = "get_logs"
    SHUTDOWN = "shutdown"


# ---------------------------------------------------------------------------
# Phase 3 shared interfaces: Hugging Face, GPU/Quant selection, Download, Serving
# ---------------------------------------------------------------------------


class HfInputKind(StrEnum):
    """Classification of supported Hugging Face model input formats."""

    REPO_ID = "repo_id"
    REPO_URL = "repo_url"
    TREE_URL = "tree_url"
    FILE_URL = "file_url"


class ParsedHfInput(BaseModel):
    """Structured parse result for a user-supplied Hugging Face model reference."""

    model_config = ConfigDict(extra="forbid")

    raw_input: str
    kind: HfInputKind
    repo_id: str
    revision: str = "main"
    subfolder: str | None = None
    filename: str | None = None


class GgufFileEntry(BaseModel):
    """Single GGUF file (or split shard) discovered in a Hugging Face repository."""

    model_config = ConfigDict(extra="forbid")

    path: str
    size_bytes: int
    sha256: str | None = None
    download_url: str
    shard_index: int | None = None
    shard_count: int | None = None


class MmprojFileEntry(BaseModel):
    """Optional multimodal projector (`mmproj`) GGUF file in a repository."""

    model_config = ConfigDict(extra="forbid")

    path: str
    size_bytes: int
    sha256: str | None = None
    download_url: str
    precision_hint: str | None = None


class GgufQuantVariant(BaseModel):
    """Logical quantization variant grouping single or split GGUF shard files."""

    model_config = ConfigDict(extra="forbid")

    quant_name: str
    group_key: str
    files: list[GgufFileEntry] = Field(default_factory=list)
    total_size_bytes: int
    is_split: bool = False
    is_complete: bool = True
    missing_shards: list[int] = Field(default_factory=list)
    primary_file_path: str
    mmproj: MmprojFileEntry | None = None


class ModelArchitectureMetadata(BaseModel):
    """Extracted architecture, context, and template metadata from HF repository files."""

    model_config = ConfigDict(extra="forbid")

    architecture: str | None = None
    context_length: int | None = None
    num_hidden_layers: int | None = None
    num_attention_heads: int | None = None
    num_key_value_heads: int | None = None
    head_dim: int | None = None
    embedding_length: int | None = None
    parameter_count: int | None = None
    chat_template: str | None = None
    has_tool_use_template: bool = False
    is_vision_model: bool = False


class HfModelDescriptor(BaseModel):
    """Complete Hugging Face model descriptor produced by preflight inspection."""

    model_config = ConfigDict(extra="forbid")

    parsed_input: ParsedHfInput
    repo_id: str
    revision: str
    commit_sha: str | None = None
    is_private: bool = False
    is_gated: bool = False
    requires_token: bool = False
    variants: list[GgufQuantVariant] = Field(default_factory=list)
    incomplete_variants: list[GgufQuantVariant] = Field(default_factory=list)
    mmproj_files: list[MmprojFileEntry] = Field(default_factory=list)
    architecture: ModelArchitectureMetadata = Field(default_factory=ModelArchitectureMetadata)
    selected_variant_hint: str | None = None
    pipeline_tag: str | None = None
    library_name: str | None = None
    tags: list[str] = Field(default_factory=list)
    config_class_name: str | None = None


class GpuSpec(BaseModel):
    """Approved Colab GPU tier specification behind the provider adapter boundary."""

    model_config = ConfigDict(extra="forbid")

    tier: str
    vram_mib: int
    compute_capability: str
    relative_cost_rank: int
    supports_high_mem: bool = False


class GpuSelectionPlan(BaseModel):
    """Deterministic ordered GPU target and fallback plan for runtime provisioning."""

    model_config = ConfigDict(extra="forbid")

    override_requested: str | None = None
    candidate_order: list[str] = Field(default_factory=list)
    preferred_gpu: str
    reasons: list[str] = Field(default_factory=list)
    estimated_min_vram_mib: int


class KvCacheType(StrEnum):
    """Supported `llama-server` KV-cache quantization precisions."""

    F16 = "f16"
    Q8_0 = "q8_0"
    Q4_0 = "q4_0"


class ServingSelectionResult(BaseModel):
    """Automatically chosen quant, context, KV-cache, and concurrency configuration."""

    model_config = ConfigDict(extra="forbid")

    variant: GgufQuantVariant
    context_length: int
    total_ctx_size: int
    parallel_slots: int
    gpu_layers: int = 999
    cache_type_k: KvCacheType = KvCacheType.F16
    cache_type_v: KvCacheType = KvCacheType.F16
    flash_attn: bool = True
    batch_size: int = 2048
    ubatch_size: int = 512
    estimated_weights_mib: int
    estimated_kv_cache_mib: int
    estimated_overhead_mib: int
    estimated_total_vram_mib: int
    available_vram_mib: int
    model_max_context: int
    enable_jinja: bool = True
    chat_template: str | None = None
    notes: list[str] = Field(default_factory=list)


class DownloadFileSpec(BaseModel):
    """Single file specification inside a `ModelDownloadManifest` (no secret fields)."""

    model_config = ConfigDict(extra="forbid")

    repo_path: str
    relative_dest: str
    url: str
    expected_size_bytes: int
    expected_sha256: str | None = None


class ModelDownloadManifest(BaseModel):
    """Non-secret download manifest instructing the in-Colab Agent which files to fetch."""

    model_config = ConfigDict(extra="forbid")

    download_id: str
    repo_id: str
    revision: str
    quant_name: str
    primary_file_relative_path: str
    mmproj_relative_path: str | None = None
    files: list[DownloadFileSpec] = Field(default_factory=list)
    total_size_bytes: int
    requires_auth: bool = False


class DownloadJobState(StrEnum):
    """Execution states for an asynchronous in-Colab model download job."""

    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class ModelDownloadStatus(BaseModel):
    """Live progress and completion status for an in-Colab model download."""

    model_config = ConfigDict(extra="forbid")

    download_id: str
    state: DownloadJobState
    current_file: str = ""
    completed_files: int = 0
    total_files: int = 0
    downloaded_bytes: int = 0
    total_bytes: int = 0
    speed_bytes_per_sec: float = 0.0
    elapsed_seconds: float = 0.0
    model_dir: str | None = None
    primary_model_path: str | None = None
    mmproj_path: str | None = None
    verified_files: list[str] = Field(default_factory=list)
    error_message: str | None = None


class LlamaServerState(StrEnum):
    """Lifecycle states for the in-Colab `llama-server` process."""

    STOPPED = "stopped"
    STARTING = "starting"
    READY = "ready"
    FAILED = "failed"
    OOM = "oom"


class LlamaServerConfig(BaseModel):
    """Validated loopback configuration for launching `llama-server` inside Colab."""

    model_config = ConfigDict(extra="forbid")

    binary_path: str
    model_path: str
    mmproj_path: str | None = None
    host: str = "127.0.0.1"
    port: int = 8081
    alias: str
    context_length: int
    total_ctx_size: int
    parallel_slots: int
    gpu_layers: int = 999
    cache_type_k: KvCacheType = KvCacheType.F16
    cache_type_v: KvCacheType = KvCacheType.F16
    flash_attn: bool = True
    batch_size: int = 2048
    ubatch_size: int = 512
    enable_jinja: bool = True
    chat_template: str | None = None
    metrics_enabled: bool = True


class OomReductionStep(BaseModel):
    """Recorded configuration adjustment made during bounded OOM startup recovery."""

    model_config = ConfigDict(extra="forbid")

    attempt: int
    action: str
    reason: str
    before_summary: str
    after_summary: str


class ToolCallingCheckResult(BaseModel):
    """Result of probing `llama-server` tool-calling support after startup."""

    model_config = ConfigDict(extra="forbid")

    attempted: bool = False
    supported: bool = False
    warning: str | None = None
    detail: str | None = None


class LlamaServerStatus(BaseModel):
    """Runtime status, recovery history, and tool-calling result for `llama-server`."""

    model_config = ConfigDict(extra="forbid")

    state: LlamaServerState
    pid: int | None = None
    host: str = "127.0.0.1"
    port: int | None = None
    active_config: LlamaServerConfig | None = None
    recovery_steps: list[OomReductionStep] = Field(default_factory=list)
    tool_calling: ToolCallingCheckResult | None = None
    log_path: str | None = None
    recent_logs: list[str] = Field(default_factory=list)
    error_message: str | None = None
    oom_detected: bool = False


class BuildJobState(StrEnum):
    """Execution states for an asynchronous in-Colab `llama.cpp` build job."""

    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class BuildJobStatus(BaseModel):
    """Status snapshot and log tail for an asynchronous `llama.cpp` build job."""

    model_config = ConfigDict(extra="forbid")

    build_id: str
    state: BuildJobState
    stage: str = ""
    progress: str = ""
    elapsed_seconds: float = 0.0
    log_tail: list[str] = Field(default_factory=list)
    log_total_lines: int = 0
    metadata: CacheEntryMetadata | None = None
    error_message: str | None = None
    build_log_path: str | None = None


class ControlRequest(BaseModel):
    """Versioned, schema-validated control request sent from CLI to Agent."""

    model_config = ConfigDict(extra="forbid")

    protocol_version: str = PROTOCOL_VERSION
    request_id: str
    action: ControlAction
    payload: dict[str, Any] = Field(default_factory=dict)


class ControlResponse(BaseModel):
    """Versioned, schema-validated control response returned from Agent to CLI."""

    model_config = ConfigDict(extra="forbid")

    protocol_version: str = PROTOCOL_VERSION
    request_id: str
    ok: bool
    data: dict[str, Any] = Field(default_factory=dict)
    error_category: str | None = None
    error_message: str | None = None


def _decode_mapping(raw: str | bytes | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(raw, Mapping):
        return raw
    try:
        parsed = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidInputError(
            summary="Malformed JSON in Agent protocol message.",
            cause=str(exc),
            suggested_fix="Ensure CLI and Agent versions match and retry.",
            exit_code=1,
        ) from exc
    if not isinstance(parsed, Mapping):
        raise InvalidInputError(
            summary="Agent protocol message must be a JSON object.",
            cause=f"Received {type(parsed).__name__}",
            suggested_fix="Ensure CLI and Agent versions match and retry.",
            exit_code=1,
        )
    return parsed


def parse_control_request(raw: str | bytes | Mapping[str, Any]) -> ControlRequest:
    """Parse and validate a `ControlRequest`, failing closed on unknown version or bad schema."""
    data = _decode_mapping(raw)
    version = data.get("protocol_version")
    if version != PROTOCOL_VERSION:
        raise AgentMismatchError(
            summary=(
                f"Unsupported Agent protocol version '{version}' (expected '{PROTOCOL_VERSION}')."
            ),
            cause=f"Received protocol_version={version!r}",
        )
    try:
        return ControlRequest.model_validate(data)
    except ValidationError as exc:
        raise InvalidInputError(
            summary="Malformed Agent control request.",
            cause=str(exc),
            suggested_fix="Ensure CLI and Agent versions match and retry.",
            exit_code=1,
        ) from exc


def parse_control_response(raw: str | bytes | Mapping[str, Any]) -> ControlResponse:
    """Parse and validate a `ControlResponse`, failing closed on unknown version or bad schema."""
    data = _decode_mapping(raw)
    version = data.get("protocol_version")
    if version != PROTOCOL_VERSION:
        raise AgentMismatchError(
            summary=(
                f"Unsupported Agent protocol version '{version}' (expected '{PROTOCOL_VERSION}')."
            ),
            cause=f"Received protocol_version={version!r}",
        )
    try:
        return ControlResponse.model_validate(data)
    except ValidationError as exc:
        raise InvalidInputError(
            summary="Malformed Agent control response.",
            cause=str(exc),
            suggested_fix="Ensure CLI and Agent versions match and retry.",
            exit_code=1,
        ) from exc


class BuildCacheStoreProtocol(Protocol):
    """Protocol for local `llama.cpp` build cache storage and verification."""

    def list_builds(self) -> list[CacheEntryMetadata]: ...

    def get_build(self, build_id: str) -> CacheEntryMetadata | None: ...

    def archive_path_for(self, entry: CacheEntryMetadata) -> Path: ...

    def verify_build(self, build_id: str) -> CacheVerificationResult: ...

    def verify_all(self) -> list[CacheVerificationResult]: ...

    def check_compatibility(
        self,
        entry: CacheEntryMetadata,
        runtime_info: RuntimeEnvironmentInfo,
    ) -> CompatibilityResult: ...

    def find_compatible_builds(
        self,
        runtime_info: RuntimeEnvironmentInfo,
    ) -> list[tuple[CacheEntryMetadata, CompatibilityResult]]: ...

    def store_build(
        self,
        archive_path: Path,
        metadata: CacheEntryMetadata,
    ) -> CacheEntryMetadata: ...

    def delete_build(self, build_id: str) -> bool: ...

    def record_drive_upload(
        self,
        build_id: str,
        remote_path: str,
        sha256: str,
    ) -> CacheEntryMetadata: ...


class AgentClientProtocol(Protocol):
    """Protocol for authenticated loopback HTTPS communication with the in-Colab Agent."""

    def health(self) -> dict[str, Any]: ...

    def inspect_runtime(self) -> RuntimeEnvironmentInfo: ...

    def build_llama(self, *, work_dir: str | None = None) -> CacheEntryMetadata: ...

    def verify_cached_build(
        self,
        build_id: str,
        *,
        expected_archive_sha256: str,
        expected_binary_sha256: str,
    ) -> RemoteSmokeTestResult: ...

    def download_build(
        self,
        build_id: str,
        dest_path: Path,
        *,
        expected_sha256: str,
    ) -> Path: ...

    def upload_build(
        self,
        build_id: str,
        archive_path: Path,
        *,
        expected_sha256: str,
    ) -> None: ...

    def upload_to_drive(
        self,
        build_id: str,
        *,
        expected_sha256: str,
        drive_mount_dir: str = "/content/drive",
    ) -> DriveTransferResult: ...

    def shutdown(self) -> None: ...


class AgentDeployerProtocol(Protocol):
    """Protocol for uploading and verifying the version-matched Agent artifact."""

    def deploy_and_verify(
        self,
        adapter: ColabAdapterProtocol,
        session_name: str,
    ) -> AgentArtifactManifest: ...


# ---------------------------------------------------------------------------
# Phase 4 shared interfaces: Local API gateway, inference tunnel, readiness
# ---------------------------------------------------------------------------


class GatewayConfig(BaseModel):
    """Non-secret configuration for the loopback-only local OpenAI-compatible gateway."""

    model_config = ConfigDict(extra="forbid")

    host: str = "127.0.0.1"
    port: int = 8080
    allow_port_fallback: bool = True
    upstream_host: str = "127.0.0.1"
    upstream_port: int
    parallel_limit: int = DEFAULT_PARALLEL_TARGET
    max_queue_size: int = DEFAULT_MAX_QUEUE_SIZE
    admission_rate_per_sec: float = DEFAULT_ADMISSION_RATE_PER_SEC
    admission_burst: int | None = None
    request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    connect_timeout_seconds: float = DEFAULT_CONNECT_TIMEOUT_SECONDS
    max_request_body_bytes: int = DEFAULT_MAX_REQUEST_BODY_BYTES


class GatewayMetricsSnapshot(BaseModel):
    """Thread-safe snapshot of local gateway traffic, queue, token, and disconnect metrics."""

    model_config = ConfigDict(extra="forbid")

    total_requests: int = 0
    completed_requests: int = 0
    failed_requests: int = 0
    auth_rejected_requests: int = 0
    rate_limited_requests: int = 0
    queue_rejected_requests: int = 0
    upstream_disconnected_requests: int = 0
    timeout_requests: int = 0
    streaming_requests: int = 0
    in_flight_requests: int = 0
    queued_requests: int = 0
    parallel_limit: int = DEFAULT_PARALLEL_TARGET
    max_queue_size: int = DEFAULT_MAX_QUEUE_SIZE
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    generation_tokens_per_sec: float | None = None
    avg_latency_ms: float | None = None
    last_latency_ms: float | None = None
    upstream_available: bool = True
    disconnect_reason: str | None = None
    last_activity_at: datetime | None = None


class ReadinessCheckItem(BaseModel):
    """Result of a single Spec Section 9 readiness verification check."""

    model_config = ConfigDict(extra="forbid")

    name: str
    passed: bool
    blocking: bool = True
    warning: str | None = None
    detail: str = ""
    latency_ms: float | None = None


class ReadinessReport(BaseModel):
    """Aggregated Phase 4 readiness report through the local loopback Base URL."""

    model_config = ConfigDict(extra="forbid")

    base_url: str
    ready: bool
    checks: list[ReadinessCheckItem] = Field(default_factory=list)
    models_listed: list[str] = Field(default_factory=list)
    chat_latency_ms: float | None = None
    tokens_per_second: float | None = None
    tokens_per_second_label: str = "unavailable"
    tool_calling_supported: bool = False
    streaming_verified: bool = False
    warnings: list[str] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)


class InferenceTunnelProtocol(Protocol):
    """Protocol for a private loopback SSH tunnel forwarding to remote `llama-server`."""

    @property
    def upstream_host(self) -> str: ...

    @property
    def upstream_port(self) -> int: ...

    def is_running(self) -> bool: ...

    def stop(self, timeout: float = 5.0) -> None: ...

    def describe_disconnect(self) -> str: ...


class LocalGatewayProtocol(Protocol):
    """Protocol for the local loopback OpenAI-compatible API gateway."""

    @property
    def host(self) -> str: ...

    @property
    def port(self) -> int: ...

    @property
    def base_url(self) -> str: ...

    @property
    def port_fallback_used(self) -> bool: ...

    @property
    def is_upstream_available(self) -> bool: ...

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def get_metrics(self) -> GatewayMetricsSnapshot: ...

    def mark_disconnected(self, reason: str) -> None: ...


# ---------------------------------------------------------------------------
# Phase 5 shared interfaces: Full monitoring, remote logs, restart, idle warn
# ---------------------------------------------------------------------------


class MetricQuality(StrEnum):
    """Quality tag required for all displayed monitoring metrics (Spec Section 10.1)."""

    MEASURED = "measured"
    ESTIMATED = "estimated"
    UNAVAILABLE = "unavailable"


class MetricValue(BaseModel):
    """Monitored metric value paired with unit, quality classification, and display formatting."""

    model_config = ConfigDict(extra="forbid")

    value: str | int | float | None = None
    unit: str | None = None
    quality: MetricQuality = MetricQuality.UNAVAILABLE
    detail: str | None = None

    def format_display(self) -> str:
        """Render a human-readable metric string including unit and quality tag."""
        if self.quality is MetricQuality.UNAVAILABLE or self.value is None:
            if self.detail:
                return f"unavailable ({self.detail})"
            return "unavailable"

        if isinstance(self.value, float) and not isinstance(self.value, bool):
            val_str = str(round(self.value, 2))
        else:
            val_str = str(self.value)

        core = f"{val_str} {self.unit}" if self.unit else val_str
        if self.detail:
            return f"{core} ({self.quality.value}; {self.detail})"
        return f"{core} ({self.quality.value})"


class AgentMetricsPayload(BaseModel):
    """Non-secret runtime GPU, Agent, and `llama-server` telemetry reported by the Agent."""

    model_config = ConfigDict(extra="forbid")

    gpu_name: str | None = None
    vram_total_mib: int | None = None
    vram_used_mib: int | None = None
    vram_free_mib: int | None = None
    vram_quality: MetricQuality = MetricQuality.UNAVAILABLE
    agent_healthy: bool = True
    llama_server_state: str = "stopped"
    llama_server_pid: int | None = None
    llama_server_healthy: bool = False
    llama_slots_active: int | None = None
    llama_slots_idle: int | None = None
    captured_at: datetime


class RemoteLogEntry(BaseModel):
    """Single non-secret log line returned by the in-Colab Agent."""

    model_config = ConfigDict(extra="forbid")

    timestamp: str | None = None
    source: str
    message: str


class RuntimeTelemetrySnapshot(BaseModel):
    """Persisted non-secret live telemetry snapshot combining gateway and Agent metrics."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    captured_at: datetime
    gateway_pid: int | None = None
    inference_tunnel_pid: int | None = None
    local_base_url: str | None = None
    connection_healthy: bool | None = None
    connection_detail: str | None = None
    agent_healthy: bool | None = None
    llama_server_state: str | None = None
    gpu_name: str | None = None
    vram_total_mib: int | None = None
    vram_used_mib: int | None = None
    vram_quality: MetricQuality = MetricQuality.UNAVAILABLE
    build_id: str | None = None
    build_transfer_path: BuildTransferPath | None = None
    in_flight_requests: int | None = None
    queued_requests: int | None = None
    total_requests: int | None = None
    completed_requests: int | None = None
    failed_requests: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    generation_tokens_per_sec: float | None = None
    generation_speed_quality: MetricQuality = MetricQuality.UNAVAILABLE
    avg_latency_ms: float | None = None
    last_latency_ms: float | None = None
    last_activity_at: datetime | None = None
    idle_seconds: float | None = None
    idle_warning_active: bool = False
    idle_warning_count: int = 0
    last_idle_warning_at: datetime | None = None
    recent_warnings: list[str] = Field(default_factory=list)
    recent_errors: list[str] = Field(default_factory=list)


class StatusSnapshot(BaseModel):
    """Complete `localcolab status` view model with explicit quality labels."""

    model_config = ConfigDict(extra="forbid")

    has_active_session: bool
    session_state: str
    session_id: str | None = None
    colab_session_name: str | None = None
    colab_endpoint: str = "unavailable"
    backend_status: str = "unavailable"
    model: str = "unavailable"
    requested_gpu: str = "auto"
    actual_gpu: str = "unavailable"
    machine_shape: str = "unavailable"
    vram_total: MetricValue = Field(default_factory=MetricValue)
    vram_used: MetricValue = Field(default_factory=MetricValue)
    quantization: MetricValue = Field(default_factory=MetricValue)
    context_length: MetricValue = Field(default_factory=MetricValue)
    parallel_target: MetricValue = Field(default_factory=MetricValue)
    build_id: str | None = None
    build_transfer_path: str = "unavailable"
    local_base_url: str = "unavailable"
    connection_health: MetricValue = Field(default_factory=MetricValue)
    agent_health: MetricValue = Field(default_factory=MetricValue)
    llama_server_health: MetricValue = Field(default_factory=MetricValue)
    running_requests: MetricValue = Field(default_factory=MetricValue)
    queued_requests: MetricValue = Field(default_factory=MetricValue)
    total_requests: MetricValue = Field(default_factory=MetricValue)
    prompt_tokens: MetricValue = Field(default_factory=MetricValue)
    generated_tokens: MetricValue = Field(default_factory=MetricValue)
    generation_speed: MetricValue = Field(default_factory=MetricValue)
    avg_latency_ms: MetricValue = Field(default_factory=MetricValue)
    last_latency_ms: MetricValue = Field(default_factory=MetricValue)
    last_activity_at: MetricValue = Field(default_factory=MetricValue)
    idle_duration: MetricValue = Field(default_factory=MetricValue)
    idle_warning: str | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    telemetry_stale: bool = False
    last_session_summary: str | None = None
    last_session_error: str | None = None


class RestartDiff(BaseModel):
    """Summary of setting/cache changes observed during `localcolab restart`."""

    model_config = ConfigDict(extra="forbid")

    previous_session_id: str
    previous_status: str
    was_disconnected: bool = False
    gpu_changed: bool = False
    previous_gpu: str | None = None
    new_gpu: str | None = None
    quant_changed: bool = False
    previous_quant: str | None = None
    new_quant: str | None = None
    context_changed: bool = False
    previous_context: int | None = None
    new_context: int | None = None
    parallel_changed: bool = False
    previous_parallel: int | None = None
    new_parallel: int | None = None
    build_reused_cache: bool = False
    build_transfer_path: BuildTransferPath | None = None
    notes: list[str] = Field(default_factory=list)


class IdleWarningEvent(BaseModel):
    """Emitted when a managed session exceeds the configured idle warning threshold."""

    model_config = ConfigDict(extra="forbid")

    idle_seconds: float
    warning_count: int
    warned_at: datetime
    message: str
