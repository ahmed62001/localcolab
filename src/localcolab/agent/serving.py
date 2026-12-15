"""In-Colab `llama-server` process lifecycle, OOM recovery, and tool-calling verification."""

from __future__ import annotations

import http.client
import json
import os
import signal
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from localcolab.errors import InvalidInputError, OomExhaustedError, ServerStartupError
from localcolab.protocol import (
    KvCacheType,
    LlamaServerConfig,
    LlamaServerState,
    LlamaServerStatus,
    OomReductionStep,
    ToolCallingCheckResult,
)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1"})
_MIN_CONTEXT_LENGTH = 2048
_MIN_BATCH_SIZE = 512
_MIN_UBATCH_SIZE = 256
_DEFAULT_LOG_TAIL_LINES = 100
_LOG_TAIL_MAX_BYTES = 131_072

_OOM_SIGNATURES = (
    "cudamalloc failed",
    "out of memory",
    "cuda error: out of memory",
    "ggml_backend_cuda_buffer_type_alloc_buffer",
    "failed to allocate",
    "insufficient vram",
    "not enough memory",
    "cudaerrormemoryallocation",
)

_KV_RANK: dict[KvCacheType, int] = {
    KvCacheType.F16: 2,
    KvCacheType.Q8_0: 1,
    KvCacheType.Q4_0: 0,
}


def _validate_loopback_host(host: str) -> str:
    if host not in _LOOPBACK_HOSTS:
        raise InvalidInputError(
            summary=f"Refusing non-loopback llama-server host '{host}'.",
            cause=f"llama-server must bind strictly to loopback ({sorted(_LOOPBACK_HOSTS)}).",
            suggested_fix="Use '127.0.0.1' or '::1' for LlamaServerConfig.host.",
        )
    return host


def build_llama_server_argv(config: LlamaServerConfig) -> list[str]:
    """Build the argument vector for launching `llama-server` without a shell."""
    host = _validate_loopback_host(config.host)
    if not config.binary_path.strip():
        raise InvalidInputError(
            summary="llama-server binary_path cannot be empty.",
            suggested_fix="Provide the path to the verified llama-server executable.",
        )
    if not config.model_path.strip():
        raise InvalidInputError(
            summary="llama-server model_path cannot be empty.",
            suggested_fix="Provide the path to the downloaded GGUF model file.",
        )
    if not config.alias.strip():
        raise InvalidInputError(
            summary="llama-server alias cannot be empty.",
            suggested_fix="Provide a non-empty model alias.",
        )
    if config.port < 1 or config.port > 65535:
        raise InvalidInputError(
            summary=f"Invalid llama-server port {config.port}.",
            suggested_fix="Choose a TCP port between 1 and 65535.",
        )

    argv = [
        config.binary_path,
        "--model",
        config.model_path,
        "--host",
        host,
        "--port",
        str(config.port),
        "--alias",
        config.alias,
        "--ctx-size",
        str(config.total_ctx_size),
        "--parallel",
        str(config.parallel_slots),
        "--n-gpu-layers",
        str(config.gpu_layers),
        "--batch-size",
        str(config.batch_size),
        "--ubatch-size",
        str(config.ubatch_size),
        "--cache-type-k",
        config.cache_type_k.value,
        "--cache-type-v",
        config.cache_type_v.value,
        "--flash-attn",
        "on" if config.flash_attn else "off",
    ]
    if config.mmproj_path:
        argv.extend(["--mmproj", config.mmproj_path])
    if config.enable_jinja:
        argv.append("--jinja")
    if config.chat_template:
        argv.extend(["--chat-template", config.chat_template])
    if config.metrics_enabled:
        argv.extend(["--metrics", "--slots"])
    return argv


def detect_oom_in_logs(log_text: str) -> bool:
    """Return True when `log_text` contains a CUDA, ggml, or llama.cpp OOM signature."""
    if not log_text:
        return False
    lowered = log_text.lower()
    return any(signature in lowered for signature in _OOM_SIGNATURES)


def _summarize_config(config: LlamaServerConfig) -> str:
    return (
        f"parallel={config.parallel_slots}, "
        f"kv={config.cache_type_k.value}/{config.cache_type_v.value}, "
        f"flash_attn={config.flash_attn}, "
        f"batch={config.batch_size}/{config.ubatch_size}, "
        f"context={config.context_length}, "
        f"total_ctx={config.total_ctx_size}"
    )


def compute_next_oom_config(
    config: LlamaServerConfig,
    *,
    attempt: int,
    max_attempts: int | None = None,
) -> tuple[LlamaServerConfig, OomReductionStep] | None:
    """Compute the next safer `LlamaServerConfig` following Spec 8.5 OOM reduction order.

    Order:
      1. Reduce ``parallel_slots`` (4 -> 2 -> 1), scaling ``total_ctx_size``.
      2. Quantize KV cache (``f16`` -> ``q8_0`` -> ``q4_0`` with ``flash_attn=True``)
         and halve ``batch_size`` / ``ubatch_size`` down to 512 / 256.
      3. Halve ``context_length`` down to 2048, scaling ``total_ctx_size``.
      4. Return ``None`` when bounded attempts or safe minimums are exhausted.
    """
    if attempt < 1:
        raise InvalidInputError(
            summary=f"OOM recovery attempt must be >= 1 (got {attempt}).",
            suggested_fix="Pass a positive 1-based attempt counter.",
        )
    if max_attempts is not None and attempt > max_attempts:
        return None

    before_summary = _summarize_config(config)

    # 1) Reduce parallelism first (before KV-cache/batch or context).
    if config.parallel_slots > 1:
        new_parallel = 2 if config.parallel_slots == 3 else max(1, config.parallel_slots // 2)
        new_total_ctx = config.context_length * new_parallel
        updated = config.model_copy(
            update={
                "parallel_slots": new_parallel,
                "total_ctx_size": new_total_ctx,
            }
        )
        step = OomReductionStep(
            attempt=attempt,
            action="reduce_parallel_slots",
            reason=(
                f"OOM detected; reduced parallel_slots from {config.parallel_slots} "
                f"to {new_parallel} before KV-cache or context changes."
            ),
            before_summary=before_summary,
            after_summary=_summarize_config(updated),
        )
        return updated, step

    # 2a) Quantize KV cache (f16 -> q8_0 -> q4_0) and ensure flash attention is enabled.
    max_kv_rank = max(_KV_RANK[config.cache_type_k], _KV_RANK[config.cache_type_v])
    if max_kv_rank > 0:
        target_kv = KvCacheType.Q8_0 if max_kv_rank >= 2 else KvCacheType.Q4_0
        new_k = (
            target_kv
            if _KV_RANK[config.cache_type_k] > _KV_RANK[target_kv]
            else config.cache_type_k
        )
        new_v = (
            target_kv
            if _KV_RANK[config.cache_type_v] > _KV_RANK[target_kv]
            else config.cache_type_v
        )
        updated = config.model_copy(
            update={
                "cache_type_k": new_k,
                "cache_type_v": new_v,
                "flash_attn": True,
            }
        )
        step = OomReductionStep(
            attempt=attempt,
            action="quantize_kv_cache",
            reason=(
                f"OOM detected; quantized KV cache from "
                f"{config.cache_type_k.value}/{config.cache_type_v.value} to "
                f"{new_k.value}/{new_v.value} with flash_attn=True."
            ),
            before_summary=before_summary,
            after_summary=_summarize_config(updated),
        )
        return updated, step

    if not config.flash_attn:
        updated = config.model_copy(update={"flash_attn": True})
        step = OomReductionStep(
            attempt=attempt,
            action="enable_flash_attn",
            reason="OOM detected; enabled flash_attn=True to reduce KV-cache memory.",
            before_summary=before_summary,
            after_summary=_summarize_config(updated),
        )
        return updated, step

    # 2b) Halve batch_size / ubatch_size down to 512 / 256.
    if config.batch_size > _MIN_BATCH_SIZE or config.ubatch_size > _MIN_UBATCH_SIZE:
        new_batch = (
            max(_MIN_BATCH_SIZE, config.batch_size // 2)
            if config.batch_size > _MIN_BATCH_SIZE
            else config.batch_size
        )
        new_ubatch = (
            max(_MIN_UBATCH_SIZE, config.ubatch_size // 2)
            if config.ubatch_size > _MIN_UBATCH_SIZE
            else config.ubatch_size
        )
        new_ubatch = min(new_ubatch, new_batch)
        if new_batch != config.batch_size or new_ubatch != config.ubatch_size:
            updated = config.model_copy(
                update={
                    "batch_size": new_batch,
                    "ubatch_size": new_ubatch,
                }
            )
            step = OomReductionStep(
                attempt=attempt,
                action="reduce_batch_size",
                reason=(
                    f"OOM detected; reduced batch/ubatch from "
                    f"{config.batch_size}/{config.ubatch_size} to {new_batch}/{new_ubatch}."
                ),
                before_summary=before_summary,
                after_summary=_summarize_config(updated),
            )
            return updated, step

    # 3) Reduce context_length down to 2048 as last resort.
    if config.context_length > _MIN_CONTEXT_LENGTH:
        new_context = max(_MIN_CONTEXT_LENGTH, config.context_length // 2)
        new_total_ctx = new_context * config.parallel_slots
        updated = config.model_copy(
            update={
                "context_length": new_context,
                "total_ctx_size": new_total_ctx,
            }
        )
        step = OomReductionStep(
            attempt=attempt,
            action="reduce_context_length",
            reason=(
                f"OOM detected; reduced context_length from {config.context_length} "
                f"to {new_context}."
            ),
            before_summary=before_summary,
            after_summary=_summarize_config(updated),
        )
        return updated, step

    return None


def _post_json_loopback(
    host: str,
    port: int,
    path: str,
    payload: dict[str, Any],
    *,
    timeout: float,
) -> tuple[int, Any, str]:
    """Send an HTTP POST JSON request strictly to a loopback `host:port`."""
    validated_host = _validate_loopback_host(host)
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(validated_host, port, timeout=timeout)
    try:
        conn.request(
            "POST",
            path,
            body=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        resp = conn.getresponse()
        raw_text = resp.read().decode("utf-8", errors="replace")
    finally:
        conn.close()

    parsed: Any = None
    if raw_text:
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            parsed = None
    return resp.status, parsed, raw_text


def _get_loopback(
    host: str,
    port: int,
    path: str,
    *,
    timeout: float,
) -> tuple[int, str]:
    """Send an HTTP GET request strictly to a loopback `host:port`."""
    validated_host = _validate_loopback_host(host)
    conn = http.client.HTTPConnection(validated_host, port, timeout=timeout)
    try:
        conn.request("GET", path, headers={"Accept": "application/json"})
        resp = conn.getresponse()
        raw_text = resp.read().decode("utf-8", errors="replace")
    finally:
        conn.close()
    return resp.status, raw_text


def probe_basic_chat(
    host: str,
    port: int,
    *,
    model_alias: str,
    timeout: float = 10.0,
) -> tuple[bool, str]:
    """Verify basic `/v1/chat/completions` without tools succeeds on loopback `llama-server`."""
    payload = {
        "model": model_alias,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": 8,
        "temperature": 0,
    }
    try:
        status, parsed, raw_text = _post_json_loopback(
            host,
            port,
            "/v1/chat/completions",
            payload,
            timeout=timeout,
        )
    except (OSError, http.client.HTTPException) as exc:
        return False, f"Basic chat probe failed: {exc}"

    if status != 200:
        return False, f"Basic chat probe returned HTTP {status}: {raw_text[:200]}"
    if not isinstance(parsed, dict) or "error" in parsed or "choices" not in parsed:
        return False, f"Basic chat probe returned invalid JSON payload: {raw_text[:200]}"
    return True, "Basic chat completion succeeded."


def probe_tool_calling(
    host: str,
    port: int,
    *,
    model_alias: str,
    timeout: float = 10.0,
) -> ToolCallingCheckResult:
    """Probe `llama-server` OpenAI tool calling support without blocking basic chat startup."""
    payload: dict[str, Any] = {
        "model": model_alias,
        "messages": [{"role": "user", "content": "Call echo with text 'ping'."}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "echo",
                    "description": "Echo back short text.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                        },
                        "required": ["text"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "max_tokens": 32,
        "temperature": 0,
    }

    try:
        status, parsed, raw_text = _post_json_loopback(
            host,
            port,
            "/v1/chat/completions",
            payload,
            timeout=timeout,
        )
    except (OSError, http.client.HTTPException) as exc:
        return ToolCallingCheckResult(
            attempted=True,
            supported=False,
            warning=(
                "Tool calling verification failed; basic chat completions remain available "
                "if supported by the model."
            ),
            detail=f"Tool probe request error: {exc}",
        )

    if status == 200 and isinstance(parsed, dict) and "error" not in parsed and "choices" in parsed:
        choices = parsed.get("choices")
        saw_tool_calls = False
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                msg = first.get("message")
                if isinstance(msg, dict) and msg.get("tool_calls"):
                    saw_tool_calls = True
        detail = (
            "Tool calling probe succeeded with structured tool_calls response."
            if saw_tool_calls
            else "Tool calling endpoint accepted tools payload (HTTP 200)."
        )
        return ToolCallingCheckResult(
            attempted=True,
            supported=True,
            warning=None,
            detail=detail,
        )

    error_detail = f"HTTP {status}: {raw_text[:200]}"
    if isinstance(parsed, dict) and "error" in parsed:
        error_detail = f"HTTP {status} error payload: {str(parsed['error'])[:200]}"
    elif status == 200 and parsed is None:
        error_detail = f"HTTP 200 returned malformed JSON: {raw_text[:200]}"

    return ToolCallingCheckResult(
        attempted=True,
        supported=False,
        warning=(
            "Tool calling is not supported or failed verification; "
            "continuing startup with basic chat support."
        ),
        detail=error_detail,
    )


def _read_log_tail(log_path: Path, *, max_lines: int) -> list[str]:
    if log_path.is_symlink() or not log_path.is_file() or max_lines <= 0:
        return []
    try:
        size = log_path.stat().st_size
        with log_path.open("rb") as fh:
            if size > _LOG_TAIL_MAX_BYTES:
                fh.seek(-_LOG_TAIL_MAX_BYTES, os.SEEK_END)
            raw = fh.read()
    except OSError:
        return []
    lines = raw.decode("utf-8", errors="replace").splitlines()
    return lines[-max_lines:]


def _read_log_since(log_path: Path, offset: int) -> str:
    if log_path.is_symlink() or not log_path.is_file():
        return ""
    try:
        with log_path.open("rb") as fh:
            fh.seek(max(0, offset))
            raw = fh.read()
    except OSError:
        return ""
    return raw.decode("utf-8", errors="replace")


def _open_log_no_follow(log_path: Path, *, truncate: bool) -> Any:
    """Open `log_path` without following symlinks, enforcing `0o600` permissions."""
    if log_path.parent.is_symlink() or log_path.is_symlink():
        raise InvalidInputError(
            summary=f"Refusing symlinked llama-server log path: {log_path}.",
            suggested_fix="Remove the symlink and retry.",
        )
    flags = os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    flags |= os.O_TRUNC if truncate else os.O_APPEND
    try:
        fd = os.open(log_path, flags, 0o600)
    except OSError as exc:
        raise InvalidInputError(
            summary=f"Refusing unsafe llama-server log path '{log_path}': {exc}",
            suggested_fix="Ensure the log path is a regular non-symlink file.",
        ) from exc
    os.fchmod(fd, 0o600)
    return os.fdopen(fd, "a", encoding="utf-8")


def _format_recovery_summary(steps: list[OomReductionStep]) -> str:
    if not steps:
        return "None"
    return "; ".join(f"attempt {s.attempt}: {s.action} ({s.after_summary})" for s in steps)


class LlamaServerManager:
    """Lifecycle manager for at most one loopback `llama-server` child process."""

    def __init__(
        self,
        *,
        log_dir: Path | None = None,
        log_path: Path | None = None,
        log_tail_lines: int = _DEFAULT_LOG_TAIL_LINES,
    ) -> None:
        if log_path is not None:
            if log_path.parent.is_symlink() or log_path.is_symlink():
                raise InvalidInputError(
                    summary=f"Refusing symlinked llama-server log path: {log_path}.",
                    suggested_fix="Provide a regular non-symlink log path.",
                )
            resolved_log_path = log_path
        elif log_dir is not None:
            if log_dir.is_symlink():
                raise InvalidInputError(
                    summary=f"Refusing symlinked llama-server log directory: {log_dir}.",
                    suggested_fix="Provide a regular non-symlink log directory.",
                )
            resolved_log_path = log_dir / "llama-server.log"
            if resolved_log_path.is_symlink():
                raise InvalidInputError(
                    summary=f"Refusing symlinked llama-server log path: {resolved_log_path}.",
                    suggested_fix="Remove the symlink and retry.",
                )
        elif Path("/content").is_dir():
            content_dir = Path("/content/.localcolab/agent")
            if content_dir.is_symlink():
                raise InvalidInputError(
                    summary=f"Refusing symlinked llama-server log directory: {content_dir}.",
                    suggested_fix="Remove the symlink and retry.",
                )
            resolved_log_path = content_dir / "llama-server.log"
            if resolved_log_path.is_symlink():
                raise InvalidInputError(
                    summary=f"Refusing symlinked llama-server log path: {resolved_log_path}.",
                    suggested_fix="Remove the symlink and retry.",
                )
        else:
            resolved_log_path = (
                Path(tempfile.mkdtemp(prefix="localcolab-agent-")) / "llama-server.log"
            )

        self._log_path = resolved_log_path
        self._log_tail_lines = max(1, log_tail_lines)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._state = LlamaServerState.STOPPED
        self._active_config: LlamaServerConfig | None = None
        self._recovery_steps: list[OomReductionStep] = []
        self._tool_calling: ToolCallingCheckResult | None = None
        self._error_message: str | None = None
        self._oom_detected = False

    @property
    def log_path(self) -> Path:
        """Return the path where `llama-server` stdout and stderr are captured."""
        return self._log_path

    def start_server(
        self,
        config: LlamaServerConfig,
        *,
        max_oom_attempts: int = 5,
        readiness_timeout: float = 60.0,
        poll_interval: float = 0.2,
        verify_tool_calling: bool = True,
    ) -> LlamaServerStatus:
        """Start `llama-server` with bounded OOM recovery and readiness verification."""
        _validate_loopback_host(config.host)
        if max_oom_attempts < 0:
            raise InvalidInputError(
                summary=f"max_oom_attempts must be >= 0 (got {max_oom_attempts}).",
                suggested_fix="Provide a non-negative integer for max_oom_attempts.",
            )

        binary = Path(config.binary_path)
        if not binary.is_file():
            raise ServerStartupError(
                summary=f"llama-server binary not found at '{config.binary_path}'.",
                cause="Configured binary_path does not exist or is not a file.",
                suggested_fix="Ensure the cached or built llama-server binary is unpacked.",
            )
        model = Path(config.model_path)
        if not model.is_file():
            raise ServerStartupError(
                summary=f"GGUF model file not found at '{config.model_path}'.",
                cause="Configured model_path does not exist or is not a file.",
                suggested_fix="Ensure the model download completed before starting llama-server.",
            )

        # Ensure at most one child process is managed by stopping any live previous process.
        self.stop_server()

        current_config = config
        recovery_steps: list[OomReductionStep] = []
        oom_attempts = 0

        if self._log_path.parent.is_symlink() or self._log_path.is_symlink():
            raise InvalidInputError(
                summary=f"Refusing symlinked llama-server log path: {self._log_path}.",
                suggested_fix="Remove the symlink and retry.",
            )
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with _open_log_no_follow(self._log_path, truncate=True):
            pass

        while True:
            argv = build_llama_server_argv(current_config)
            attempt_index = len(recovery_steps) + 1
            with _open_log_no_follow(self._log_path, truncate=False) as log_fh:
                log_fh.write(
                    f"\n=== localcolab llama-server launch #{attempt_index} "
                    f"({_summarize_config(current_config)}) ===\n"
                )
                log_fh.flush()
                attempt_offset = self._log_path.stat().st_size
                proc = subprocess.Popen(
                    argv,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    shell=False,
                    start_new_session=True,
                )

            with self._lock:
                self._proc = proc
                self._state = LlamaServerState.STARTING
                self._active_config = current_config
                self._recovery_steps = list(recovery_steps)
                self._tool_calling = None
                self._error_message = None
                self._oom_detected = bool(recovery_steps)

            ready, exit_code = self._wait_for_health(
                proc,
                host=current_config.host,
                port=current_config.port,
                readiness_timeout=readiness_timeout,
                poll_interval=poll_interval,
            )

            if ready:
                tool_result: ToolCallingCheckResult | None = None
                if verify_tool_calling:
                    probe_timeout = min(10.0, max(1.0, readiness_timeout))
                    tool_result = probe_tool_calling(
                        current_config.host,
                        current_config.port,
                        model_alias=current_config.alias,
                        timeout=probe_timeout,
                    )
                    if not tool_result.supported:
                        basic_ok, basic_detail = probe_basic_chat(
                            current_config.host,
                            current_config.port,
                            model_alias=current_config.alias,
                            timeout=probe_timeout,
                        )
                        if not basic_ok:
                            self._terminate_proc(proc, timeout=5.0)
                            with self._lock:
                                self._proc = None
                                self._state = LlamaServerState.FAILED
                                self._tool_calling = tool_result
                                self._error_message = (
                                    f"llama-server health succeeded, but basic chat failed: "
                                    f"{basic_detail}"
                                )
                            raise ServerStartupError(
                                summary="llama-server failed basic chat completion verification.",
                                cause=f"{tool_result.detail or ''} | {basic_detail}".strip(" |"),
                                recovery_attempted=_format_recovery_summary(recovery_steps),
                            )
                        tool_result = ToolCallingCheckResult(
                            attempted=True,
                            supported=False,
                            warning=(
                                "Tool calling failed verification, but basic chat completions "
                                "succeeded. Continuing without tool calling."
                            ),
                            detail=f"{tool_result.detail or ''} | {basic_detail}".strip(" |"),
                        )

                with self._lock:
                    self._proc = proc
                    self._state = LlamaServerState.READY
                    self._active_config = current_config
                    self._recovery_steps = list(recovery_steps)
                    self._tool_calling = tool_result
                    self._error_message = None
                    self._oom_detected = bool(recovery_steps)
                return self.get_status()

            if exit_code is None:
                # Readiness timed out while the process was still alive.
                self._terminate_proc(proc, timeout=5.0)
                err_msg = (
                    f"llama-server did not become ready within {readiness_timeout:.1f}s "
                    f"on {current_config.host}:{current_config.port}."
                )
                with self._lock:
                    self._proc = None
                    self._state = LlamaServerState.FAILED
                    self._error_message = err_msg
                raise ServerStartupError(
                    summary=err_msg,
                    cause="Timed out polling /health for HTTP 200.",
                    recovery_attempted=_format_recovery_summary(recovery_steps),
                )

            # Process exited before becoming ready.
            attempt_log = _read_log_since(self._log_path, attempt_offset)
            if detect_oom_in_logs(attempt_log):
                oom_attempts += 1
                next_step = compute_next_oom_config(
                    current_config,
                    attempt=oom_attempts,
                    max_attempts=max_oom_attempts,
                )
                if next_step is None:
                    summary = (
                        f"llama-server ran out of memory after {len(recovery_steps)} "
                        f"bounded recovery attempt(s)."
                    )
                    with self._lock:
                        self._proc = None
                        self._state = LlamaServerState.OOM
                        self._recovery_steps = list(recovery_steps)
                        self._oom_detected = True
                        self._error_message = summary
                    raise OomExhaustedError(
                        summary=summary,
                        cause=self._extract_log_cause(
                            attempt_log,
                            fallback=f"exit code {exit_code}",
                        ),
                        recovery_attempted=_format_recovery_summary(recovery_steps),
                    )
                current_config, step = next_step
                recovery_steps.append(step)
                continue

            # Non-OOM startup failure: fail immediately without retrying.
            cause = self._extract_log_cause(
                attempt_log,
                fallback=f"llama-server exited with code {exit_code}.",
            )
            err_msg = f"llama-server exited before ready with code {exit_code}."
            with self._lock:
                self._proc = None
                self._state = LlamaServerState.FAILED
                self._recovery_steps = list(recovery_steps)
                self._error_message = err_msg
            raise ServerStartupError(
                summary=err_msg,
                cause=cause,
                recovery_attempted=_format_recovery_summary(recovery_steps),
            )

    def get_status(self) -> LlamaServerStatus:
        """Return the current live status, PID, recovery history, and log tail."""
        recent_logs = _read_log_tail(self._log_path, max_lines=self._log_tail_lines)
        with self._lock:
            proc = self._proc
            live_pid: int | None = None
            if proc is not None:
                returncode = proc.poll()
                if returncode is None:
                    live_pid = proc.pid
                else:
                    if self._state in {LlamaServerState.READY, LlamaServerState.STARTING}:
                        log_text = "\n".join(recent_logs)
                        if detect_oom_in_logs(log_text):
                            self._state = LlamaServerState.OOM
                            self._oom_detected = True
                        else:
                            self._state = LlamaServerState.FAILED
                        self._error_message = (
                            f"llama-server exited unexpectedly with code {returncode}."
                        )
                    self._proc = None

            active_cfg = self._active_config
            return LlamaServerStatus(
                state=self._state,
                pid=live_pid,
                host=active_cfg.host if active_cfg is not None else "127.0.0.1",
                port=active_cfg.port if active_cfg is not None else None,
                active_config=active_cfg,
                recovery_steps=list(self._recovery_steps),
                tool_calling=self._tool_calling,
                log_path=str(self._log_path),
                recent_logs=recent_logs,
                error_message=self._error_message,
                oom_detected=self._oom_detected,
            )

    def stop_server(self, timeout: float = 5.0) -> LlamaServerStatus:
        """Gracefully terminate the managed `llama-server` process group, escalating to SIGKILL."""
        with self._lock:
            proc = self._proc
            self._proc = None

        if proc is not None:
            self._terminate_proc(proc, timeout=timeout)

        with self._lock:
            self._state = LlamaServerState.STOPPED
            self._error_message = None

        return self.get_status()

    def _wait_for_health(
        self,
        proc: subprocess.Popen[bytes],
        *,
        host: str,
        port: int,
        readiness_timeout: float,
        poll_interval: float,
    ) -> tuple[bool, int | None]:
        deadline = time.monotonic() + max(0.0, readiness_timeout)
        sleep_step = max(0.01, poll_interval)
        while True:
            returncode = proc.poll()
            if returncode is not None:
                return False, returncode

            remaining = deadline - time.monotonic()
            probe_timeout = max(0.2, min(2.0, remaining if remaining > 0 else 0.2))
            try:
                status_code, _ = _get_loopback(host, port, "/health", timeout=probe_timeout)
                if status_code == 200 and proc.poll() is None:
                    return True, None
            except (OSError, http.client.HTTPException):
                pass

            returncode = proc.poll()
            if returncode is not None:
                return False, returncode

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False, None

            time.sleep(min(sleep_step, remaining))

    def _terminate_proc(self, proc: subprocess.Popen[bytes], *, timeout: float) -> None:
        if proc.poll() is not None:
            return

        pid = proc.pid
        self._signal_process_group(proc, pid, signal.SIGTERM)
        try:
            proc.wait(timeout=max(0.1, timeout))
            return
        except subprocess.TimeoutExpired:
            pass

        self._signal_process_group(proc, pid, signal.SIGKILL)
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass

    @staticmethod
    def _signal_process_group(
        proc: subprocess.Popen[bytes],
        pid: int,
        sig: int,
    ) -> None:
        try:
            own_pgid = os.getpgid(0)
            target_pgid = os.getpgid(pid)
            if target_pgid != own_pgid:
                os.killpg(target_pgid, sig)
                return
        except (ProcessLookupError, PermissionError, OSError):
            pass

        try:
            if sig == signal.SIGKILL:
                proc.kill()
            else:
                proc.terminate()
        except (ProcessLookupError, OSError):
            pass

    @staticmethod
    def _extract_log_cause(log_text: str, *, fallback: str) -> str:
        lines = [line.strip() for line in log_text.splitlines() if line.strip()]
        if not lines:
            return fallback
        return " | ".join(lines[-5:])[:500]
