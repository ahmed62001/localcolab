"""Structured error hierarchy and user-facing formatting for LocalColab."""

from __future__ import annotations

from enum import StrEnum


class ErrorCategory(StrEnum):
    """Approved LocalColab error categories (Spec Section 12)."""

    INVALID_MODEL_URL = "invalid_model_url"
    NO_GGUF_FILES = "no_gguf_files"
    INCOMPLETE_SPLIT_GGUF = "incomplete_split_gguf"
    GATED_MODEL_ACCESS = "gated_model_access"
    NO_SUITABLE_QUANT = "no_suitable_quant"
    GPU_UNAVAILABLE = "gpu_unavailable"
    QUOTA_LIMIT = "quota_limit"
    AUTH_FAILURE = "auth_failure"
    COLAB_CLI_MISSING = "colab_cli_missing"
    COLAB_CLI_INCOMPATIBLE = "colab_cli_incompatible"
    AGENT_MISMATCH = "agent_mismatch"
    BUILD_FAILURE = "build_failure"
    CACHE_CORRUPT = "cache_corrupt"
    DRIVE_UPLOAD_FAILURE = "drive_upload_failure"
    DOWNLOAD_FAILURE = "download_failure"
    INSUFFICIENT_RESOURCES = "insufficient_resources"
    OOM_EXHAUSTED = "oom_exhausted"
    SERVER_STARTUP_FAILURE = "server_startup_failure"
    SSH_FORWARD_FAILURE = "ssh_forward_failure"
    PORT_UNAVAILABLE = "port_unavailable"
    API_TEST_FAILURE = "api_test_failure"
    NETWORK_ERROR = "network_error"
    PROVISIONING_FAILURE = "provisioning_failure"
    RUNTIME_DISCONNECT = "runtime_disconnect"
    CLEANUP_FAILURE = "cleanup_failure"
    SESSION_CONFLICT = "session_conflict"
    INVALID_INPUT = "invalid_input"
    INVALID_STATE = "invalid_state"
    INTERNAL_ERROR = "internal_error"


class LocalColabError(Exception):
    """Base structured error with all five required UX fields."""

    def __init__(
        self,
        *,
        category: ErrorCategory,
        summary: str,
        suggested_fix: str,
        cause: str | None = None,
        recovery_attempted: str | None = None,
        runtime_may_be_active: bool = False,
        exit_code: int = 1,
    ) -> None:
        super().__init__(summary)
        self.category = category
        self.summary = summary
        self.cause = cause
        self.recovery_attempted = recovery_attempted
        self.suggested_fix = suggested_fix
        self.runtime_may_be_active = runtime_may_be_active
        self.exit_code = exit_code

    def format_user_message(self) -> str:
        """Render the five required Section 12 fields without raw stack traces."""
        lines = [f"Error [{self.category.value}]: {self.summary}"]
        if self.cause:
            lines.append(f"Cause: {self.cause}")
        if self.recovery_attempted:
            lines.append(f"Recovery attempted: {self.recovery_attempted}")
        else:
            lines.append("Recovery attempted: None")
        lines.append(f"Suggested fix: {self.suggested_fix}")
        runtime_note = (
            "YES — a Colab runtime may still be active and consuming compute units."
            if self.runtime_may_be_active
            else "No — no active Colab runtime is expected from this error."
        )
        lines.append(f"Colab runtime status: {runtime_note}")
        return "\n".join(lines)


class ColabCliMissingError(LocalColabError):
    """Raised when the official `colab` executable cannot be located."""

    def __init__(
        self,
        summary: str = "Official google-colab-cli (`colab`) was not found.",
        *,
        cause: str | None = None,
        suggested_fix: str = (
            "Reinstall LocalColab (which depends on google-colab-cli) or install it directly "
            "with `uv tool install google-colab-cli`."
        ),
    ) -> None:
        super().__init__(
            category=ErrorCategory.COLAB_CLI_MISSING,
            summary=summary,
            cause=cause,
            suggested_fix=suggested_fix,
            runtime_may_be_active=False,
        )


class ColabCliIncompatibleError(LocalColabError):
    """Raised when the installed `colab` CLI version is unsupported or unreadable."""

    def __init__(
        self,
        summary: str,
        *,
        cause: str | None = None,
        suggested_fix: str = (
            "Upgrade google-colab-cli with `colab update --install` or "
            "`uv tool upgrade google-colab-cli`."
        ),
    ) -> None:
        super().__init__(
            category=ErrorCategory.COLAB_CLI_INCOMPATIBLE,
            summary=summary,
            cause=cause,
            suggested_fix=suggested_fix,
            runtime_may_be_active=False,
        )


class ColabAuthError(LocalColabError):
    """Raised when Google authentication via `google-colab-cli` fails or is required."""

    def __init__(
        self,
        summary: str = "Google Colab authentication failed or is required.",
        *,
        cause: str | None = None,
        suggested_fix: str,
        runtime_may_be_active: bool = False,
    ) -> None:
        super().__init__(
            category=ErrorCategory.AUTH_FAILURE,
            summary=summary,
            cause=cause,
            suggested_fix=suggested_fix,
            runtime_may_be_active=runtime_may_be_active,
        )


class ColabProvisioningError(LocalColabError):
    """Raised when provisioning or communicating with a Colab runtime fails."""

    def __init__(
        self,
        summary: str,
        *,
        category: ErrorCategory | None = None,
        cause: str | None = None,
        recovery_attempted: str | None = None,
        suggested_fix: str,
        runtime_may_be_active: bool = False,
    ) -> None:
        resolved_category = (
            category
            if category is not None
            else (
                ErrorCategory.RUNTIME_DISCONNECT
                if "disconnect" in summary.lower()
                else ErrorCategory.PROVISIONING_FAILURE
            )
        )
        super().__init__(
            category=resolved_category,
            summary=summary,
            cause=cause,
            recovery_attempted=recovery_attempted,
            suggested_fix=suggested_fix,
            runtime_may_be_active=runtime_may_be_active,
        )


class ColabQuotaError(LocalColabError):
    """Raised when Colab refuses allocation due to quota or active session limits."""

    def __init__(
        self,
        summary: str = "Colab refused runtime allocation due to quota or session limits.",
        *,
        cause: str | None = None,
        recovery_attempted: str | None = None,
        suggested_fix: str = (
            "Check active runtimes with `colab sessions`, stop unused sessions, wait and retry, "
            "or try a smaller GPU."
        ),
        runtime_may_be_active: bool = False,
    ) -> None:
        super().__init__(
            category=ErrorCategory.QUOTA_LIMIT,
            summary=summary,
            cause=cause,
            recovery_attempted=recovery_attempted,
            suggested_fix=suggested_fix,
            runtime_may_be_active=runtime_may_be_active,
        )


class ColabGpuUnavailableError(LocalColabError):
    """Raised when the requested GPU is unsupported, unentitled, or unavailable."""

    def __init__(
        self,
        summary: str,
        *,
        cause: str | None = None,
        recovery_attempted: str | None = None,
        suggested_fix: str = (
            "Choose a supported GPU (T4, L4, G4, A100, H100) that your Colab tier entitles, "
            "or omit `--gpu`."
        ),
        runtime_may_be_active: bool = False,
    ) -> None:
        super().__init__(
            category=ErrorCategory.GPU_UNAVAILABLE,
            summary=summary,
            cause=cause,
            recovery_attempted=recovery_attempted,
            suggested_fix=suggested_fix,
            runtime_may_be_active=runtime_may_be_active,
        )


class ColabSessionNotFoundError(LocalColabError):
    """Raised when a referenced Colab session does not exist on the backend."""

    def __init__(
        self,
        summary: str,
        *,
        cause: str | None = None,
        suggested_fix: str = (
            "Run `localcolab status` or `colab sessions` to inspect active sessions."
        ),
    ) -> None:
        super().__init__(
            category=ErrorCategory.RUNTIME_DISCONNECT,
            summary=summary,
            cause=cause,
            suggested_fix=suggested_fix,
            runtime_may_be_active=False,
        )


class ColabCleanupError(LocalColabError):
    """Raised when stopping or releasing a Colab runtime cannot be confirmed."""

    def __init__(
        self,
        summary: str,
        *,
        cause: str | None = None,
        recovery_attempted: str | None = None,
        suggested_fix: str,
        runtime_may_be_active: bool = True,
    ) -> None:
        super().__init__(
            category=ErrorCategory.CLEANUP_FAILURE,
            summary=summary,
            cause=cause,
            recovery_attempted=recovery_attempted,
            suggested_fix=suggested_fix,
            runtime_may_be_active=runtime_may_be_active,
        )


class SessionConflictError(LocalColabError):
    """Raised when starting a session while another LocalColab session is active."""

    def __init__(
        self,
        summary: str = "Another LocalColab session is already active.",
        *,
        cause: str | None = None,
        suggested_fix: str = (
            "Run `localcolab status` to inspect the active session or `localcolab stop` first."
        ),
    ) -> None:
        super().__init__(
            category=ErrorCategory.SESSION_CONFLICT,
            summary=summary,
            cause=cause,
            suggested_fix=suggested_fix,
            runtime_may_be_active=True,
        )


class InvalidInputError(LocalColabError):
    """Raised for invalid CLI arguments or user-supplied configuration values."""

    def __init__(
        self,
        summary: str,
        *,
        category: ErrorCategory = ErrorCategory.INVALID_INPUT,
        cause: str | None = None,
        suggested_fix: str,
        exit_code: int = 2,
    ) -> None:
        super().__init__(
            category=category,
            summary=summary,
            cause=cause,
            suggested_fix=suggested_fix,
            runtime_may_be_active=False,
            exit_code=exit_code,
        )


class InvalidStateError(LocalColabError):
    """Raised when local session state is missing or invalid for the requested action."""

    def __init__(
        self,
        summary: str,
        *,
        cause: str | None = None,
        suggested_fix: str,
    ) -> None:
        super().__init__(
            category=ErrorCategory.INVALID_STATE,
            summary=summary,
            cause=cause,
            suggested_fix=suggested_fix,
            runtime_may_be_active=False,
        )


class AgentMismatchError(LocalColabError):
    """Raised when Agent version, protocol version, or SHA-256 hash does not match."""

    def __init__(
        self,
        summary: str,
        *,
        cause: str | None = None,
        recovery_attempted: str | None = None,
        suggested_fix: str = (
            "Re-deploy the bundled LocalColab Agent or reinstall LocalColab so CLI and Agent "
            "versions match."
        ),
        runtime_may_be_active: bool = True,
    ) -> None:
        super().__init__(
            category=ErrorCategory.AGENT_MISMATCH,
            summary=summary,
            cause=cause,
            recovery_attempted=recovery_attempted,
            suggested_fix=suggested_fix,
            runtime_may_be_active=runtime_may_be_active,
        )


class BuildFailureError(LocalColabError):
    """Raised when building or packaging `llama.cpp` inside Colab fails."""

    def __init__(
        self,
        summary: str,
        *,
        cause: str | None = None,
        build_log_path: str | None = None,
        recovery_attempted: str | None = None,
        suggested_fix: str = (
            "Inspect the preserved build log for compiler/CUDA errors and retry on a supported "
            "Colab GPU runtime."
        ),
        runtime_may_be_active: bool = True,
    ) -> None:
        self.build_log_path = build_log_path
        super().__init__(
            category=ErrorCategory.BUILD_FAILURE,
            summary=summary,
            cause=cause,
            recovery_attempted=recovery_attempted,
            suggested_fix=suggested_fix,
            runtime_may_be_active=runtime_may_be_active,
        )


class CacheCorruptError(LocalColabError):
    """Raised when a cached `llama.cpp` build fails integrity or safety checks."""

    def __init__(
        self,
        summary: str,
        *,
        cause: str | None = None,
        recovery_attempted: str | None = None,
        suggested_fix: str = (
            "Delete the corrupted build with `localcolab cache delete <build_id>` and allow "
            "LocalColab to rebuild a verified artifact inside Colab."
        ),
        runtime_may_be_active: bool = False,
    ) -> None:
        super().__init__(
            category=ErrorCategory.CACHE_CORRUPT,
            summary=summary,
            cause=cause,
            recovery_attempted=recovery_attempted,
            suggested_fix=suggested_fix,
            runtime_may_be_active=runtime_may_be_active,
        )


class SshForwardError(LocalColabError):
    """Raised when establishing or maintaining private SSH loopback forwarding fails."""

    def __init__(
        self,
        summary: str,
        *,
        cause: str | None = None,
        recovery_attempted: str | None = None,
        suggested_fix: str = (
            "Ensure OpenSSH `ssh` is installed with an ed25519/ecdsa key (RSA keys are rejected "
            "by Colab) and check active SSH sessions."
        ),
        runtime_may_be_active: bool = True,
    ) -> None:
        super().__init__(
            category=ErrorCategory.SSH_FORWARD_FAILURE,
            summary=summary,
            cause=cause,
            recovery_attempted=recovery_attempted,
            suggested_fix=suggested_fix,
            runtime_may_be_active=runtime_may_be_active,
        )


class DriveUploadError(LocalColabError):
    """Raised when optional Google Drive build upload or post-transfer verification fails."""

    def __init__(
        self,
        summary: str,
        *,
        cause: str | None = None,
        recovery_attempted: str | None = None,
        suggested_fix: str = (
            "Retry the Google Drive upload or skip Drive completely (`--skip`); LocalColab works "
            "normally using the local cache alone."
        ),
        runtime_may_be_active: bool = False,
    ) -> None:
        super().__init__(
            category=ErrorCategory.DRIVE_UPLOAD_FAILURE,
            summary=summary,
            cause=cause,
            recovery_attempted=recovery_attempted,
            suggested_fix=suggested_fix,
            runtime_may_be_active=runtime_may_be_active,
        )


class InvalidModelUrlError(LocalColabError):
    """Raised when the user-supplied Hugging Face model input is malformed or not found."""

    def __init__(
        self,
        summary: str,
        *,
        cause: str | None = None,
        suggested_fix: str = (
            "Provide a valid Hugging Face repository ID (`owner/repo`), repository URL, "
            "tree/subfolder URL, or direct `.gguf` file URL."
        ),
    ) -> None:
        super().__init__(
            category=ErrorCategory.INVALID_MODEL_URL,
            summary=summary,
            cause=cause,
            suggested_fix=suggested_fix,
            runtime_may_be_active=False,
            exit_code=2,
        )


class NoGgufFilesError(LocalColabError):
    """Raised when a Hugging Face repository contains no usable GGUF files."""

    def __init__(
        self,
        summary: str,
        *,
        cause: str | None = None,
        suggested_fix: str = (
            "Choose a Hugging Face GGUF repository (or specify the subfolder/direct GGUF URL) "
            "that contains `.gguf` quantization files."
        ),
    ) -> None:
        super().__init__(
            category=ErrorCategory.NO_GGUF_FILES,
            summary=summary,
            cause=cause,
            suggested_fix=suggested_fix,
            runtime_may_be_active=False,
        )


class IncompleteSplitGgufError(LocalColabError):
    """Raised when a split GGUF shard group is missing one or more required parts."""

    def __init__(
        self,
        summary: str,
        *,
        cause: str | None = None,
        suggested_fix: str = (
            "Select another complete quantization in the repository or wait for the model "
            "author to finish uploading all split GGUF shards."
        ),
    ) -> None:
        super().__init__(
            category=ErrorCategory.INCOMPLETE_SPLIT_GGUF,
            summary=summary,
            cause=cause,
            suggested_fix=suggested_fix,
            runtime_may_be_active=False,
        )


class GatedModelAccessError(LocalColabError):
    """Raised when accessing a gated or private Hugging Face model without valid authorization."""

    def __init__(
        self,
        summary: str,
        *,
        cause: str | None = None,
        suggested_fix: str = (
            "Ensure you have accepted the model's license on Hugging Face and pass a token "
            "via `--hf-token-env <ENV_VAR>` (never persisted or logged)."
        ),
    ) -> None:
        super().__init__(
            category=ErrorCategory.GATED_MODEL_ACCESS,
            summary=summary,
            cause=cause,
            suggested_fix=suggested_fix,
            runtime_may_be_active=False,
        )


class NoSuitableQuantError(LocalColabError):
    """Raised when no GGUF quantization fits the available GPU VRAM and minimum context."""

    def __init__(
        self,
        summary: str,
        *,
        cause: str | None = None,
        recovery_attempted: str | None = None,
        suggested_fix: str = (
            "Use a larger GPU (`--gpu L4`, `--gpu A100`, `--gpu H100`, `--gpu G4`), "
            "choose a smaller model, or pick a smaller quantization."
        ),
        runtime_may_be_active: bool = False,
    ) -> None:
        super().__init__(
            category=ErrorCategory.NO_SUITABLE_QUANT,
            summary=summary,
            cause=cause,
            recovery_attempted=recovery_attempted,
            suggested_fix=suggested_fix,
            runtime_may_be_active=runtime_may_be_active,
        )


class ModelDownloadError(LocalColabError):
    """Raised when downloading or verifying GGUF model files inside Colab fails."""

    def __init__(
        self,
        summary: str,
        *,
        cause: str | None = None,
        recovery_attempted: str | None = None,
        suggested_fix: str = (
            "Verify the Hugging Face repository/revision and token (if gated/private), "
            "check Colab disk space, and retry `localcolab run`."
        ),
        runtime_may_be_active: bool = True,
    ) -> None:
        super().__init__(
            category=ErrorCategory.DOWNLOAD_FAILURE,
            summary=summary,
            cause=cause,
            recovery_attempted=recovery_attempted,
            suggested_fix=suggested_fix,
            runtime_may_be_active=runtime_may_be_active,
        )


class InsufficientResourcesError(LocalColabError):
    """Raised when the allocated Colab runtime lacks required disk, RAM, or VRAM."""

    def __init__(
        self,
        summary: str,
        *,
        cause: str | None = None,
        recovery_attempted: str | None = None,
        suggested_fix: str = (
            "Choose a smaller model or quantization, or provision a larger GPU/high-memory runtime."
        ),
        runtime_may_be_active: bool = True,
    ) -> None:
        super().__init__(
            category=ErrorCategory.INSUFFICIENT_RESOURCES,
            summary=summary,
            cause=cause,
            recovery_attempted=recovery_attempted,
            suggested_fix=suggested_fix,
            runtime_may_be_active=runtime_may_be_active,
        )


class OomExhaustedError(LocalColabError):
    """Raised when `llama-server` still runs out of memory after bounded OOM recovery."""

    def __init__(
        self,
        summary: str,
        *,
        cause: str | None = None,
        recovery_attempted: str | None = None,
        suggested_fix: str = (
            "Provision a larger GPU (`--gpu L4`, `--gpu A100`, `--gpu H100`, `--gpu G4`) "
            "or select a smaller model/quantization."
        ),
        runtime_may_be_active: bool = True,
    ) -> None:
        super().__init__(
            category=ErrorCategory.OOM_EXHAUSTED,
            summary=summary,
            cause=cause,
            recovery_attempted=recovery_attempted,
            suggested_fix=suggested_fix,
            runtime_may_be_active=runtime_may_be_active,
        )


class ServerStartupError(LocalColabError):
    """Raised when `llama-server` fails to start or become ready inside Colab."""

    def __init__(
        self,
        summary: str,
        *,
        cause: str | None = None,
        recovery_attempted: str | None = None,
        suggested_fix: str = (
            "Inspect `localcolab logs` for `llama-server` diagnostics and verify the cached "
            "build and GGUF model compatibility."
        ),
        runtime_may_be_active: bool = True,
    ) -> None:
        super().__init__(
            category=ErrorCategory.SERVER_STARTUP_FAILURE,
            summary=summary,
            cause=cause,
            recovery_attempted=recovery_attempted,
            suggested_fix=suggested_fix,
            runtime_may_be_active=runtime_may_be_active,
        )


class PortUnavailableError(LocalColabError):
    """Raised when the requested local loopback port cannot be bound."""

    def __init__(
        self,
        summary: str,
        *,
        cause: str | None = None,
        recovery_attempted: str | None = None,
        suggested_fix: str = (
            "Choose a different local loopback port with `--port <PORT>` or stop the "
            "process using that port."
        ),
        runtime_may_be_active: bool = True,
    ) -> None:
        super().__init__(
            category=ErrorCategory.PORT_UNAVAILABLE,
            summary=summary,
            cause=cause,
            recovery_attempted=recovery_attempted,
            suggested_fix=suggested_fix,
            runtime_may_be_active=runtime_may_be_active,
        )


class ApiReadinessError(LocalColabError):
    """Raised when blocking Phase 4 readiness verification through the local gateway fails."""

    def __init__(
        self,
        summary: str,
        *,
        cause: str | None = None,
        recovery_attempted: str | None = None,
        suggested_fix: str = (
            "Inspect `localcolab logs` for gateway or `llama-server` errors and retry "
            "`localcolab run`."
        ),
        runtime_may_be_active: bool = True,
    ) -> None:
        super().__init__(
            category=ErrorCategory.API_TEST_FAILURE,
            summary=summary,
            cause=cause,
            recovery_attempted=recovery_attempted,
            suggested_fix=suggested_fix,
            runtime_may_be_active=runtime_may_be_active,
        )
