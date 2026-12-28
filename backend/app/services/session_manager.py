from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import os
import re
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

from app.agent.runner import AgentOutputParser, AgentScriptBuilder
from app.colab.auth import AuthManager
from app.colab.cli import CLIVersionError, ColabCLI, CommandResult
from app.colab.keyring_backend import check_token_storage_writable
from app.colab.public_api import (
    ColabPublicAPIClient,
    ColabPublicAPIError,
    TOKEN_REFRESH_MARGIN_SECONDS,
    is_public_api_capacity_error,
    read_cli_session,
    register_cli_session,
    remove_cli_session,
    update_cli_session_proxy,
)
from app.config import settings
from app.core.events import EventBus
from app.core.history import HistoryStore, extract_quantization
from app.core.security import ValidationError, redact, validate_gguf_file
from app.core.state import StateStore, session_metrics_reset_patch, utc_now
from app.services.build_manager import (
    BuildManager,
    PINNED_COMMIT,
    PINNED_RELEASES,
    cache_paths_for_arch,
    resolve_local_cache,
)
from app.services.huggingface import HuggingFaceError, build_repo_model_info
from app.services.recommendations import (
    GPU_FALLBACK_CHAIN,
    check_model_fits_tier,
    lookup_curated_model_sizes,
    resolve_gpu_chain,
)
from app.tunnel.ssh import SSHTunnel


GPU_FALLBACKS = GPU_FALLBACK_CHAIN  # Owner decision 2026-12-27: A100 -> L4 -> T4

MONITOR_INTERVAL_SECONDS = 20.0
TUNNEL_PROBE_FAILURE_THRESHOLD = 3
TUNNEL_PROBE_RETRY_DELAY_SECONDS = 2.0
REMOTE_STATUS_FAILURE_THRESHOLD = 3
TUNNEL_RECONNECT_MAX_ATTEMPTS = 5
TUNNEL_RECONNECT_BACKOFF_SECONDS: tuple[float, ...] = (2.0, 4.0, 8.0, 15.0)
IDLE_AUTO_STOP_COUNTDOWN_SECONDS = 120.0
# colab exec --timeout (kernel silence timeout) for the bootstrap/server-start phase only.
# Default colab-cli silence timeout is 30s; 180s gives >18x headroom over the 8s server-start
# heartbeat while still failing boundedly if the remote kernel genuinely wedges.
BOOTSTRAP_EXEC_SILENCE_TIMEOUT_SECONDS = 180


class SessionError(RuntimeError):
    pass


#: GPU tiers that require explicit user consent via LOCALCOLAB_GPU_TRIES
EXPLICIT_GPU_TIERS = ("G4", "H100")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_cache_checksum_path() -> Path:
    return settings.build_cache.with_suffix(settings.build_cache.suffix + ".sha256")


def _verify_build_cache_integrity() -> bool:
    checksum_path = _build_cache_checksum_path()
    if not settings.build_cache.exists() or not checksum_path.exists():
        return False
    expected = checksum_path.read_text("ascii", errors="ignore").strip().split()[0].lower()
    if len(expected) != 64 or not all(ch in "0123456789abcdef" for ch in expected):
        return False
    actual = _sha256_file(settings.build_cache)
    return secrets.compare_digest(expected, actual)


def _record_build_cache_checksum() -> str:
    digest = _sha256_file(settings.build_cache)
    checksum_path = _build_cache_checksum_path()
    checksum_path.write_text(f"{digest}\n", encoding="ascii")
    checksum_path.chmod(0o600)
    return digest


def _read_build_cache_metadata() -> dict[str, Any]:
    """Local cache metadata (arch, hashes) stored beside the archive.

    Kept in the local cache volume, not inside Colab, so it survives
    between sessions. Returns {} when missing or unreadable.
    """
    try:
        data = json.loads(settings.build_cache_metadata.read_text("utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _record_build_cache_metadata(gpu_arch: str, build_source: str, archive_sha256: str) -> None:
    metadata = {
        "gpu_arch": gpu_arch,
        "build_source": build_source,
        "archive_sha256": archive_sha256,
        "llama_cpp_commit": PINNED_COMMIT,
    }
    path = settings.build_cache_metadata
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    path.chmod(0o600)


_HARMLESS_HF_TOKEN_PATTERNS = (
    "secret `hf_token` does not exist",
    "secret 'hf_token' does not exist",
    "secret hf_token does not exist",
    "create a token in your settings tab",
    "reuse this secret in all of your notebooks",
    "authentication is recommended but still optional to access public models",
    "unauthenticated requests to the hf hub",
)


def _is_harmless_hf_token_warning(line: str) -> bool:
    low = (line or "").lower()
    return any(pat in low for pat in _HARMLESS_HF_TOKEN_PATTERNS)


_UNFINISHED_HISTORY_STATUSES = frozenset({
    "running",
    "provisioning",
    "bootstrapping",
    "building",
    "downloading_model",
    "connecting_tunnel",
    "reconnecting",
    "stale",
    "error",
})

_AUTH_SIGNIN_MESSAGE = "Sign in to Google Colab from Settings"

_AUTH_ERROR_PHRASES = (
    "unauthorized",
    "not authenticated",
    "oauth",
    "invalid_grant",
    "authorization code",
    "verification code",
    "enter code",
    "accounts.google.com",
    "eof when reading a line",
    "quota project",
    "quota_project",
    "init-gcp-project",
    "colab auth",
    "serviceusage",
    "public-api",
    "public api",
)
_AUTH_ERROR_CODE_RE = re.compile(r"\b(?:401|403)\b")

_SESSION_NOT_FOUND_PHRASES = (
    "not found",
    "no such session",
    "does not exist",
    "unknown session",
    "already stopped",
    "already terminated",
)
_SESSION_NOT_FOUND_CODE_RE = re.compile(r"\b404\b")


def _is_auth_error_output(output: str) -> bool:
    low = (output or "").lower()
    if any(phrase in low for phrase in _AUTH_ERROR_PHRASES):
        return True
    return bool(_AUTH_ERROR_CODE_RE.search(low))


def _is_session_not_found_output(output: str) -> bool:
    if _is_auth_error_output(output):
        return False
    low = (output or "").lower()
    if any(phrase in low for phrase in _SESSION_NOT_FOUND_PHRASES):
        return True
    return bool(_SESSION_NOT_FOUND_CODE_RE.search(low))


_UNAUTHENTICATED_RE = re.compile(
    r"\b401\b|unauthenticated|unauthorized|not authenticated|oauth|invalid_grant",
    re.IGNORECASE,
)
_QUOTA_TOO_MANY_PHRASES = (
    "too_many_runtimes",
    "too many runtimes",
    "too many sessions",
    "active sessions",
    "maximum number of active",
)
_QUOTA_USAGE_PHRASES = (
    "usage_limit_exceeded",
    "usage limit",
    "compute unit",
)
_QUOTA_RATE_PHRASES = (
    "quota exceeded",
    "rate limit",
    "resource_exhausted",
)
_RATE_CODE_RE = re.compile(r"\b429\b")
_CAPACITY_503_RE = re.compile(r"\b503\b|service unavailable", re.IGNORECASE)
_CAPACITY_PHRASES = (
    "gpu unavailable",
    "capacity",
    "unavailable",
    "no backend",
    "cannot assign",
    "sold out",
    "not available",
)


def classify_legacy_allocation_error(returncode: int, output: str) -> tuple[str, str, str]:
    """Classify a legacy `colab new` failure into (category, reason_code, message).

    category is 'capacity' ONLY for capacity refusals (NO_RUNTIMES / 503 capacity);
    auth, quota, permission, timeout, and unknown errors return 'stopped'.
    """
    raw = str(output or "")
    low = raw.lower()
    if (
        _is_auth_error_output(raw)
        or "permission_denied" in low
        or "permission denied" in low
        or "unauthenticated" in low
    ):
        reason = "UNAUTHENTICATED" if _UNAUTHENTICATED_RE.search(raw) else "PERMISSION_DENIED"
        return (
            "stopped",
            reason,
            "Colab authentication or GCP quota project is missing or expired. Review Settings → Account and sign in again.",
        )
    if any(phrase in low for phrase in _QUOTA_TOO_MANY_PHRASES):
        return (
            "stopped",
            "TOO_MANY_RUNTIMES",
            "Your Google Colab account has reached the maximum number of active runtimes (TOO_MANY_RUNTIMES). Stop another session first.",
        )
    if any(phrase in low for phrase in _QUOTA_USAGE_PHRASES):
        return (
            "stopped",
            "USAGE_LIMIT_EXCEEDED",
            "Your Google Colab usage or compute unit limit has been reached (USAGE_LIMIT_EXCEEDED).",
        )
    if any(phrase in low for phrase in _QUOTA_RATE_PHRASES) or _RATE_CODE_RE.search(low):
        return (
            "stopped",
            "RESOURCE_EXHAUSTED",
            "Colab quota or rate limit exceeded (RESOURCE_EXHAUSTED). Wait before trying again.",
        )
    if returncode == 124 or "command timed out" in low:
        return (
            "stopped",
            "ALLOCATION_TIMEOUT",
            "Colab allocation request timed out. LocalColab does not retry allocations automatically; check Colab before trying again.",
        )
    if "no_runtimes" in low or "no runtimes" in low:
        return ("capacity", "NO_RUNTIMES", "Google Colab has no available capacity (NO_RUNTIMES).")
    if _CAPACITY_503_RE.search(raw):
        return ("capacity", "LEGACY_503_CAPACITY", "Google Colab returned 503 capacity unavailable.")
    if any(phrase in low for phrase in _CAPACITY_PHRASES):
        return ("capacity", "CAPACITY_UNAVAILABLE", "Requested GPU tier has no available capacity.")
    tail = redact(raw.strip()[-260:])
    return (
        "stopped",
        "ALLOCATION_ERROR",
        f"Colab allocation failed unexpectedly: {tail}" if tail else "Colab allocation failed unexpectedly.",
    )


def _format_fallback_summary(
    gpu_selection: str,
    chain: list[str],
    attempts: list[dict[str, Any]],
    obtained_gpu: str | None,
) -> str:
    chain_str = " → ".join(chain)
    parts: list[str] = []
    for att in attempts:
        tier = str(att.get("tier") or "")
        st = str(att.get("status") or "")
        reason = att.get("reason")
        if st == "allocated":
            parts.append(f"{tier}: allocated")
        elif st == "skipped_fit":
            parts.append(f"{tier}: skipped (model too big)")
        elif st == "capacity":
            parts.append(f"{tier}: {reason or 'NO_RUNTIMES'}")
        elif st == "ineligible":
            parts.append(f"{tier}: ineligible")
        elif st == "stopped":
            parts.append(f"{tier}: stopped ({reason or 'error'})")
        else:
            parts.append(f"{tier}: {st}")
    trace = "; ".join(parts)
    if obtained_gpu:
        downgraded = bool(chain and obtained_gpu != chain[0])
        if downgraded:
            return f"Requested {gpu_selection} ({chain_str}), obtained {obtained_gpu} (stepped down). Results: {trace}."
        return f"Requested {gpu_selection} ({chain_str}), obtained {obtained_gpu}. Results: {trace}."
    return f"Requested {gpu_selection} ({chain_str}), no GPU allocated. Results: {trace}."


def _build_chain_for_selection(store: StateStore) -> tuple[str, list[str]]:
    gpu_selection = str(store.get("settings", "gpu_selection", default="AUTO") or "AUTO").strip().upper()
    if gpu_selection in GPU_FALLBACK_CHAIN:
        chain = resolve_gpu_chain(gpu_selection)
    else:
        explicit = bool(store.get("settings", "gpu_tier_attempts_explicit", default=False))
        if explicit:
            raw_tries = str(store.get("settings", "gpu_tier_attempts", default="A100,L4,T4") or "")
            allowed = set(GPU_FALLBACKS) | set(EXPLICIT_GPU_TIERS)
            chain = [t.strip().upper() for t in raw_tries.split(",") if t.strip().upper() in allowed]
            if not chain:
                chain = list(GPU_FALLBACKS)
        else:
            chain = list(GPU_FALLBACKS)
    # Deduplicate while preserving order so no tier is retried or looped back up.
    deduped: list[str] = []
    for tier in chain:
        if tier not in deduped:
            deduped.append(tier)
    return gpu_selection, deduped


def _extract_model_size_from_info(info: dict[str, Any], filename: str) -> int | None:
    files = info.get("files")
    if not isinstance(files, list):
        return None
    target = filename
    if not target or target == "__auto__":
        rec = info.get("recommended")
        if isinstance(rec, dict) and rec.get("filename"):
            target = str(rec["filename"])
    if not target:
        return None
    for item in files:
        if not isinstance(item, dict):
            continue
        if str(item.get("filename") or "") == target:
            raw_size = item.get("size_bytes")
            if isinstance(raw_size, (int, float)) and not isinstance(raw_size, bool) and raw_size > 0:
                return int(raw_size)
            return None
    return None


def _clean_positive_int(value: Any) -> int | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return int(value)
    return None


def _create_runtime_accepts_specs(pub_api: Any) -> bool:
    try:
        sig = inspect.signature(pub_api.create_runtime)
    except (TypeError, ValueError, AttributeError):
        return False
    return "specs" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


class SessionManager:
    def __init__(self, cli: ColabCLI, auth: AuthManager, tunnel: SSHTunnel,
                 store: StateStore, events: EventBus,
                 history: HistoryStore | None = None,
                 builds: BuildManager | None = None,
                 hf: Any | None = None,
                 public_api: ColabPublicAPIClient | None = None) -> None:
        self.cli, self.auth, self.tunnel = cli, auth, tunnel
        self.store, self.events = store, events
        self.history = history
        self.builds = builds
        self.hf = hf
        self.public_api = public_api
        self._lock = asyncio.Lock()
        self._monitor_task: asyncio.Task | None = None
        self._active_task: asyncio.Task | None = None
        self.last_error: str | None = None
        self._last_build_info: dict[str, str] = {}
        self._current_history_id: str | None = None
        self._build_download_failed = False
        self._build_download_failed_arch = ""
        self._build_download_error = ""
        self._agent_error_detail = ""
        self._monitor_interval = MONITOR_INTERVAL_SECONDS
        self._probe_failure_threshold = TUNNEL_PROBE_FAILURE_THRESHOLD
        self._probe_retry_delay = TUNNEL_PROBE_RETRY_DELAY_SECONDS
        self._status_failure_threshold = REMOTE_STATUS_FAILURE_THRESHOLD
        self._reconnect_max_attempts = TUNNEL_RECONNECT_MAX_ATTEMPTS
        self._reconnect_backoff = TUNNEL_RECONNECT_BACKOFF_SECONDS
        self._auto_stop_countdown_seconds = IDLE_AUTO_STOP_COUNTDOWN_SECONDS

    def _update_step_progress(self, phase: str, step_pct: int | None = None) -> tuple[dict[str, int], int]:
        raw = self.store.get("session", "step_progress", default=None)
        if isinstance(raw, dict):
            p = {k: max(0, min(100, int(raw.get(k) or 0))) for k in ("provision", "build", "model", "tunnel")}
        else:
            p = {"provision": 0, "build": 0, "model": 0, "tunnel": 0}
        clamped = max(0, min(100, int(step_pct))) if step_pct is not None else None
        if phase in {"idle", "error", "stopping"}:
            p = {"provision": 0, "build": 0, "model": 0, "tunnel": 0}
        elif phase == "provisioning":
            p = {"provision": clamped if clamped is not None else max(p["provision"], 50), "build": 0, "model": 0, "tunnel": 0}
        elif phase in {"bootstrapping", "inspecting_gpu", "gpu_ready"}:
            p["provision"] = 100
        elif phase in {"restoring_build", "downloading_build", "building"}:
            p["provision"] = 100
            if clamped is not None:
                p["build"] = max(p["build"], clamped)
            elif phase != "downloading_build":
                p["build"] = max(p["build"], 50)
        elif phase in {"selecting_quant", "downloading_model"}:
            p["provision"] = 100
            p["build"] = 100
            if clamped is not None:
                p["model"] = max(p["model"], clamped)
        elif phase in {"starting_server", "saving_build"}:
            p["provision"] = 100
            p["build"] = 100
            p["model"] = 100
        elif phase in {"connecting_tunnel", "reconnecting"}:
            p["provision"] = 100
            p["build"] = 100
            p["model"] = 100
            p["tunnel"] = clamped if clamped is not None else (50 if phase == "reconnecting" else max(p["tunnel"], 50))
        elif phase == "running":
            p = {"provision": 100, "build": 100, "model": 100, "tunnel": 100}
        overall = round((p["provision"] + p["build"] + p["model"] + p["tunnel"]) / 4)
        return p, overall

    async def emit(self, phase: str, message: str, progress: int | None = None,
                   step_progress: int | None = None) -> None:
        steps, overall = self._update_step_progress(phase, step_progress)
        patch: dict[str, Any] = {
            "status": phase,
            "message": message,
            "step_progress": steps,
            "progress": overall if progress is None or phase in {
                "idle", "error", "stopping", "provisioning", "bootstrapping",
                "inspecting_gpu", "gpu_ready", "restoring_build", "downloading_build",
                "building", "selecting_quant", "downloading_model", "starting_server",
                "saving_build", "connecting_tunnel", "reconnecting", "running",
            } else max(0, min(100, progress)),
        }
        self.store.replace_session(patch)
        await self.events.publish({"type": "session", **patch})

    async def _cli_line(self, line: str) -> None:
        parsed = AgentOutputParser.parse_line(line)
        if parsed:
            if "remote_log" in parsed:
                msg = parsed["remote_log"][:400]
                if not _is_harmless_hf_token_warning(msg):
                    await self.events.publish({"type": "log", "level": "info", "message": msg})
                return
            if "result" in parsed:
                result = parsed["result"]
                self._last_build_info = {
                    "gpu_arch": str(result.get("gpu_arch") or ""),
                    "build_source": str(result.get("build_source") or ""),
                }
                patch: dict[str, Any] = {
                    "gpu_name": result.get("gpu_name"),
                    "vram_total_gb": result.get("vram_total_gb"),
                    "vram_free_gb": result.get("vram_free_gb"),
                    "context": result.get("context"),
                    "parallel": result.get("parallel"),
                    "per_slot_context": result.get("per_slot_context"),
                    "native_context": result.get("native_context"),
                    "native_context_capped": bool(result.get("native_context_capped", False)),
                    "sizing_summary": result.get("sizing_summary"),
                    "filename": result.get("filename") or self.store.get("session", "filename"),
                }
                if "vision" in result:
                    patch["vision"] = bool(result.get("vision"))
                if "mmproj_filename" in result:
                    patch["mmproj_filename"] = result.get("mmproj_filename") or None
                if "mmproj_size_bytes" in result:
                    patch["mmproj_size_bytes"] = result.get("mmproj_size_bytes")
                self.store.replace_session(patch)
                await self.events.publish({"type": "metrics", **result})
                return
            if parsed.get("error_detail") or parsed.get("mmproj_error"):
                detail = str(parsed.get("error_detail") or parsed.get("message") or "").strip()[:500]
                if detail:
                    self._agent_error_detail = detail
                    await self.events.publish({"type": "log", "level": "error", "message": detail[:400]})
                return
            if parsed.get("build_download_failed"):
                self._build_download_failed = True
                self._build_download_failed_arch = str(parsed.get("gpu_arch") or "").strip().lower()
                self._build_download_error = str(parsed.get("message") or "")
                await self.events.publish({
                    "type": "log",
                    "level": "warning",
                    "message": (self._build_download_error or "In-Colab pinned build download failed.")[:400],
                })
                return
            await self.emit(
                parsed.get("phase", "working"),
                parsed.get("message", "Working"),
                parsed.get("progress"),
                parsed.get("step_progress"),
            )
            return
        if line and not _is_harmless_hf_token_warning(line):
            await self.events.publish({"type": "log", "level": "info", "message": line[:400]})

    async def _save_build_cache(self, session_name: str, gpu: str) -> bool:
        """Persist the llama.cpp build archive locally, streaming pinned builds to avoid CLI RAM spikes."""
        built_arch = (self._last_build_info.get("gpu_arch") or "").strip().lower()
        build_source = (self._last_build_info.get("build_source") or "").strip().lower()
        target_arch = built_arch or (PINNED_RELEASES[gpu]["arch"] if gpu in PINNED_RELEASES else "")

        if build_source == "cache" and target_arch and resolve_local_cache(target_arch) is not None:
            return True

        try:
            settings.cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        except OSError as exc:
            await self.events.publish({
                "type": "log",
                "level": "warning",
                "message": f"The llama.cpp build is running, but its local cache copy could not be saved (cache directory error: {exc}).",
            })
            return False

        if build_source == "pinned-release" and gpu in PINNED_RELEASES:
            if resolve_local_cache(PINNED_RELEASES[gpu]["arch"]) is not None:
                return True
            builds = self.builds or BuildManager()
            try:
                await builds.download_pinned_build(gpu, self.events)
                return True
            except Exception as exc:
                await self.events.publish({
                    "type": "log",
                    "level": "warning",
                    "message": f"The llama.cpp build is running, but its local cache copy could not be saved: {exc}",
                })
                return False

        if built_arch:
            dest_archive, dest_sha, dest_meta = cache_paths_for_arch(built_arch)
        else:
            dest_archive = settings.build_cache
            dest_sha = _build_cache_checksum_path()
            dest_meta = settings.build_cache_metadata
        part_path = dest_archive.with_name(f".{dest_archive.name}.part")
        try:
            download = await self.cli.run(
                "download", "-s", session_name,
                "/content/localcolab/llama-build.tar.gz",
                str(part_path), timeout=600,
                on_line=self._cli_line,
            )
            if not download.ok or not part_path.exists() or part_path.stat().st_size == 0:
                if download.returncode in (-9, 137):
                    reason = f"exit code {download.returncode} (process killed / out of memory)"
                elif not download.ok:
                    tail = next((ln.strip() for ln in reversed((download.stdout or "").splitlines()) if ln.strip()), "")
                    reason = f"exit code {download.returncode}" + (f": {tail[:240]}" if tail else "")
                else:
                    reason = "downloaded file is empty"
                part_path.unlink(missing_ok=True)
                await self.events.publish({
                    "type": "log",
                    "level": "warning",
                    "message": f"The llama.cpp build is running, but its local cache copy could not be saved ({reason}).",
                })
                return False
            os.replace(part_path, dest_archive)
            dest_archive.chmod(0o600)
            digest = _sha256_file(dest_archive)
            dest_sha.write_text(f"{digest}\n", encoding="ascii")
            dest_sha.chmod(0o600)
            metadata = {
                "gpu_arch": built_arch,
                "build_source": self._last_build_info.get("build_source", ""),
                "archive_sha256": digest,
                "llama_cpp_commit": PINNED_COMMIT,
            }
            dest_meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            dest_meta.chmod(0o600)
            return True
        except OSError as exc:
            part_path.unlink(missing_ok=True)
            await self.events.publish({
                "type": "log",
                "level": "warning",
                "message": f"The llama.cpp build is running, but its local cache copy could not be saved ({exc}).",
            })
            return False

    def _check_cli_version_guard(self) -> None:
        ensure_fn = getattr(self.cli, "ensure_supported_version", None)
        if not callable(ensure_fn):
            return
        allow_v1 = bool(self.store.get("settings", "cli_v1_migration_enabled", default=False))
        try:
            ver = ensure_fn(allow_v1_migration=allow_v1)
        except CLIVersionError as exc:
            raise SessionError(str(exc)) from None
        if ver.get("is_v1_or_newer") and self.store.get("auth", "cli_auth_major") != 1:
            raise SessionError(
                "google-colab-cli 1.0.0+ requires one-time 'colab init-gcp-project' (GCP quota project) "
                "and 'colab auth' re-authentication; 0.8.x credentials do not carry over. "
                "Confirm setup in Settings → Account."
            )

    def _get_public_api(self) -> ColabPublicAPIClient:
        return self.public_api or ColabPublicAPIClient()

    async def _stop_runtime(
        self,
        session_name: str,
        *,
        provision_mode: str | None = None,
        runtime_name: str | None = None,
        timeout: float = 180,
    ) -> tuple[bool, bool, bool, str]:
        """Stop a runtime via DeleteRuntime (public API) or legacy `colab stop`.

        Returns (ok, already_gone, auth_required, detail_text).
        """
        if provision_mode == "public_api" and runtime_name:
            quota_project = str(self.store.get("settings", "gcp_quota_project", default="") or "").strip()
            try:
                res = await self._get_public_api().delete_runtime(runtime_name, quota_project=quota_project)
            except ColabPublicAPIError as exc:
                return False, False, bool(exc.auth_required), str(exc)
            except Exception as exc:
                return False, False, False, str(exc)
            if res.get("deleted"):
                remove_cli_session(self.cli.config_path, session_name)
                return True, bool(res.get("already_gone")), False, ""
            return False, False, False, f"Colab DeleteRuntime did not confirm deletion for '{runtime_name}'."

        try:
            result = await self.cli.run("stop", "-s", session_name, timeout=timeout, on_line=self._cli_line)
        except Exception as exc:
            return False, False, False, str(exc)
        if result.ok:
            return True, False, False, ""
        if _is_session_not_found_output(result.stdout):
            return True, True, False, result.stdout
        if _is_auth_error_output(result.stdout):
            return False, False, True, result.stdout
        return False, False, False, result.stdout

    async def _maybe_refresh_public_api_token(self, session_name: str) -> None:
        """Proactively refresh public-API proxy token before colab-cli's 5-min fallback gate."""
        session = self.store.get("session", default={}) or {}
        if session.get("provision_mode") != "public_api":
            return
        runtime_name = session.get("public_api_runtime_name")
        if not runtime_name:
            return
        entry = read_cli_session(self.cli.config_path, session_name)
        needs_refresh = True
        if isinstance(entry, dict) and entry.get("token_expires_at"):
            raw_exp = str(entry["token_expires_at"]).strip()
            if raw_exp.endswith("Z"):
                raw_exp = raw_exp[:-1] + "+00:00"
            try:
                exp_dt = datetime.fromisoformat(raw_exp)
                if exp_dt.tzinfo is None:
                    exp_dt = exp_dt.replace(tzinfo=timezone.utc)
                remaining = (exp_dt - datetime.now(timezone.utc)).total_seconds()
                needs_refresh = remaining <= TOKEN_REFRESH_MARGIN_SECONDS
            except ValueError:
                needs_refresh = True
        if not needs_refresh:
            return
        quota_project = str(self.store.get("settings", "gcp_quota_project", default="") or "").strip()
        try:
            refreshed = await self._get_public_api().get_runtime(runtime_name, quota_project=quota_project)
            update_cli_session_proxy(self.cli.config_path, session_name, refreshed)
            await self.events.publish({
                "type": "log",
                "level": "info",
                "message": "Refreshed Colab runtime proxy token via official Colab API.",
            })
        except ColabPublicAPIError as exc:
            await self.events.publish({
                "type": "log",
                "level": "warning",
                "message": f"Could not refresh Colab runtime proxy token: {str(exc)[:240]}",
            })

    async def _create_gpu_session(
        self,
        *,
        model_size_bytes: int | None = None,
        mmproj_size_bytes: int | None = None,
    ) -> tuple[str, str]:
        self._check_cli_version_guard()
        session_name = "localcolab-" + uuid.uuid4().hex[:8]
        gpu_selection, requested_chain = _build_chain_for_selection(self.store)
        eff_model_size = _clean_positive_int(model_size_bytes)
        if eff_model_size is None:
            eff_model_size = _clean_positive_int(self.store.get("session", "model_size_bytes", default=None))
        eff_mmproj_size = _clean_positive_int(mmproj_size_bytes)
        if eff_mmproj_size is None:
            eff_mmproj_size = _clean_positive_int(self.store.get("session", "mmproj_size_bytes", default=None))

        chain_str = " → ".join(requested_chain)
        attempts: list[dict[str, Any]] = []
        self.store.replace_session({
            "gpu_requested": gpu_selection,
            "gpu_chain": list(requested_chain),
            "gpu_attempts": [],
            "gpu_downgraded": False,
            "gpu_fallback_summary": None,
        })
        await self.events.publish({
            "type": "log",
            "level": "info",
            "message": f"GPU fallback chain for {gpu_selection}: {chain_str} (1 allocation request per tier, no retries).",
        })

        # Pre-allocation VRAM fit check for every tier in the chain.
        fit_map = {
            tier: check_model_fits_tier(tier, eff_model_size, eff_mmproj_size)
            for tier in requested_chain
        }
        if not any(fit_map[t]["fits"] for t in requested_chain):
            for tier in requested_chain:
                reason = fit_map[tier]["reason"] or f"Model does not fit {tier}."
                attempts.append({
                    "tier": tier,
                    "status": "skipped_fit",
                    "reason": "MODEL_TOO_BIG",
                    "message": reason,
                })
                await self.events.publish({
                    "type": "log",
                    "level": "warning",
                    "message": f"Skipping {tier}: {reason}",
                })
            summary = _format_fallback_summary(gpu_selection, requested_chain, attempts, None)
            self.store.replace_session({
                "gpu_attempts": list(attempts),
                "gpu_fallback_summary": summary,
                "gpu_downgraded": False,
            })
            first_reason = fit_map[requested_chain[0]]["reason"] or "Model exceeds available VRAM."
            raise SessionError(
                f"Selected model does not fit any GPU tier in {chain_str}: {first_reason} "
                "Choose a smaller quantization or a higher GPU tier."
            )

        def _next_tier_label(idx: int) -> str | None:
            for cand in requested_chain[idx + 1:]:
                if fit_map[cand]["fits"]:
                    return cand
            return None

        use_public_api = bool(self.store.get("settings", "use_colab_public_api", default=False))
        if use_public_api:
            quota_project = str(self.store.get("settings", "gcp_quota_project", default="") or "").strip()
            pub_api = self._get_public_api()
            accepts_specs = _create_runtime_accepts_specs(pub_api)
            specs: list[dict[str, Any]] | None = None
            if accepts_specs and callable(getattr(pub_api, "list_runtime_specs", None)):
                try:
                    specs = await pub_api.list_runtime_specs(quota_project)
                except ColabPublicAPIError as exc:
                    err_msg = redact(str(exc))
                    attempts.append({
                        "tier": requested_chain[0],
                        "status": "stopped",
                        "reason": exc.reason or "API_ERROR",
                        "message": err_msg,
                    })
                    summary = _format_fallback_summary(gpu_selection, requested_chain, attempts, None)
                    self.store.replace_session({
                        "gpu_attempts": list(attempts),
                        "gpu_fallback_summary": summary,
                        "gpu_downgraded": False,
                    })
                    await self.events.publish({
                        "type": "log",
                        "level": "error",
                        "message": f"Stopping GPU allocation before request ({exc.reason or 'API_ERROR'}): {err_msg}",
                    })
                    raise SessionError(err_msg) from None

            for idx, tier in enumerate(requested_chain):
                if not fit_map[tier]["fits"]:
                    reason = fit_map[tier]["reason"] or f"Model does not fit {tier}."
                    attempts.append({
                        "tier": tier,
                        "status": "skipped_fit",
                        "reason": "MODEL_TOO_BIG",
                        "message": reason,
                    })
                    self.store.replace_session({"gpu_attempts": list(attempts)})
                    await self.events.publish({
                        "type": "log",
                        "level": "warning",
                        "message": f"Skipping {tier}: {reason}",
                    })
                    continue

                await self.events.publish({
                    "type": "log",
                    "level": "info",
                    "message": (
                        f"Requesting Colab {tier} GPU (tier {idx + 1}/{len(requested_chain)} in {chain_str}, "
                        "single request, no retry) via official Colab API..."
                    ),
                })
                create_kwargs: dict[str, Any] = {
                    "requested_gpus": [tier],
                    "strict_gpu": tier,
                    "quota_project": quota_project,
                }
                if specs is not None and accepts_specs:
                    create_kwargs["specs"] = specs
                try:
                    runtime = await pub_api.create_runtime(**create_kwargs)
                except ColabPublicAPIError as exc:
                    err_msg = redact(str(exc))
                    if is_public_api_capacity_error(exc):
                        attempts.append({
                            "tier": tier,
                            "status": "capacity",
                            "reason": exc.reason or "NO_RUNTIMES",
                            "message": err_msg,
                        })
                        self.store.replace_session({"gpu_attempts": list(attempts)})
                        next_tier = _next_tier_label(idx)
                        if next_tier:
                            await self.events.publish({
                                "type": "log",
                                "level": "warning",
                                "message": f"{tier} refused for capacity ({exc.reason or 'NO_RUNTIMES'}); stepping down to {next_tier}.",
                            })
                        else:
                            await self.events.publish({
                                "type": "log",
                                "level": "error",
                                "message": f"{tier} refused for capacity ({exc.reason or 'NO_RUNTIMES'}); no fitting lower tier remains.",
                            })
                        continue
                    if exc.reason == "INELIGIBLE_GPU" and gpu_selection == "AUTO":
                        attempts.append({
                            "tier": tier,
                            "status": "ineligible",
                            "reason": "INELIGIBLE_GPU",
                            "message": err_msg,
                        })
                        self.store.replace_session({"gpu_attempts": list(attempts)})
                        next_tier = _next_tier_label(idx)
                        await self.events.publish({
                            "type": "log",
                            "level": "warning",
                            "message": (
                                f"Account is not eligible for {tier}; stepping down to {next_tier}."
                                if next_tier
                                else f"Account is not eligible for {tier}; no fitting lower tier remains."
                            ),
                        })
                        continue
                    attempts.append({
                        "tier": tier,
                        "status": "stopped",
                        "reason": exc.reason or "API_ERROR",
                        "message": err_msg,
                    })
                    summary = _format_fallback_summary(gpu_selection, requested_chain, attempts, None)
                    self.store.replace_session({
                        "gpu_attempts": list(attempts),
                        "gpu_fallback_summary": summary,
                        "gpu_downgraded": False,
                    })
                    await self.events.publish({
                        "type": "log",
                        "level": "error",
                        "message": f"Stopping GPU allocation at {tier} ({exc.reason or 'API_ERROR'}): {err_msg}",
                    })
                    raise SessionError(err_msg) from None

                obtained_gpu = str(runtime.accelerator or tier).strip().upper()
                downgraded = obtained_gpu != requested_chain[0]
                attempts.append({
                    "tier": obtained_gpu,
                    "status": "allocated",
                    "reason": None,
                    "message": f"Allocated {obtained_gpu} via official Colab API.",
                })
                summary = _format_fallback_summary(gpu_selection, requested_chain, attempts, obtained_gpu)
                register_cli_session(self.cli.config_path, session_name, runtime)
                self.store.replace_session({
                    "session_name": session_name,
                    "gpu": obtained_gpu,
                    "provision_mode": "public_api",
                    "public_api_runtime_name": runtime.name,
                    "gpu_requested": gpu_selection,
                    "gpu_chain": list(requested_chain),
                    "gpu_attempts": list(attempts),
                    "gpu_downgraded": downgraded,
                    "gpu_fallback_summary": summary,
                })
                await self.events.publish({
                    "type": "log",
                    "level": "warning" if downgraded else "info",
                    "message": f"{summary} Sizing/context will be computed for {obtained_gpu}.",
                })
                return session_name, obtained_gpu

            summary = _format_fallback_summary(gpu_selection, requested_chain, attempts, None)
            self.store.replace_session({
                "gpu_attempts": list(attempts),
                "gpu_fallback_summary": summary,
                "gpu_downgraded": False,
            })
            raise SessionError(f"No Colab GPU could be allocated across {chain_str}. {summary}")

        # Legacy CLI path: at most one `colab new` attempt per tier.
        for idx, tier in enumerate(requested_chain):
            if not fit_map[tier]["fits"]:
                reason = fit_map[tier]["reason"] or f"Model does not fit {tier}."
                attempts.append({
                    "tier": tier,
                    "status": "skipped_fit",
                    "reason": "MODEL_TOO_BIG",
                    "message": reason,
                })
                self.store.replace_session({"gpu_attempts": list(attempts)})
                await self.events.publish({
                    "type": "log",
                    "level": "warning",
                    "message": f"Skipping {tier}: {reason}",
                })
                continue

            await self.events.publish({
                "type": "log",
                "level": "info",
                "message": (
                    f"Requesting Colab {tier} GPU (tier {idx + 1}/{len(requested_chain)} in {chain_str}, "
                    "single attempt, no retry) via legacy Colab CLI..."
                ),
            })
            result = await self.cli.run(
                "new", "-s", session_name, "--gpu", tier,
                timeout=240, on_line=self._cli_line,
            )
            if result.ok:
                downgraded = tier != requested_chain[0]
                attempts.append({
                    "tier": tier,
                    "status": "allocated",
                    "reason": None,
                    "message": f"Allocated {tier} via legacy Colab CLI.",
                })
                summary = _format_fallback_summary(gpu_selection, requested_chain, attempts, tier)
                self.store.replace_session({
                    "session_name": session_name,
                    "gpu": tier,
                    "provision_mode": "legacy_cli",
                    "gpu_requested": gpu_selection,
                    "gpu_chain": list(requested_chain),
                    "gpu_attempts": list(attempts),
                    "gpu_downgraded": downgraded,
                    "gpu_fallback_summary": summary,
                })
                await self.events.publish({
                    "type": "log",
                    "level": "warning" if downgraded else "info",
                    "message": f"{summary} Sizing/context will be computed for {tier}.",
                })
                return session_name, tier

            category, reason_code, msg = classify_legacy_allocation_error(result.returncode, result.stdout)
            if category == "capacity":
                attempts.append({
                    "tier": tier,
                    "status": "capacity",
                    "reason": reason_code,
                    "message": msg,
                })
                self.store.replace_session({"gpu_attempts": list(attempts)})
                next_tier = _next_tier_label(idx)
                if next_tier:
                    await self.events.publish({
                        "type": "log",
                        "level": "warning",
                        "message": f"{tier} refused for capacity ({reason_code}); stepping down to {next_tier}.",
                    })
                else:
                    await self.events.publish({
                        "type": "log",
                        "level": "error",
                        "message": f"{tier} refused for capacity ({reason_code}); no fitting lower tier remains.",
                    })
                continue

            attempts.append({
                "tier": tier,
                "status": "stopped",
                "reason": reason_code,
                "message": redact(msg),
            })
            summary = _format_fallback_summary(gpu_selection, requested_chain, attempts, None)
            self.store.replace_session({
                "gpu_attempts": list(attempts),
                "gpu_fallback_summary": summary,
                "gpu_downgraded": False,
            })
            await self.events.publish({
                "type": "log",
                "level": "error",
                "message": f"Stopping GPU allocation at {tier} ({reason_code}): {msg}",
            })
            raise SessionError(msg)

        summary = _format_fallback_summary(gpu_selection, requested_chain, attempts, None)
        self.store.replace_session({
            "gpu_attempts": list(attempts),
            "gpu_fallback_summary": summary,
            "gpu_downgraded": False,
        })
        raise SessionError(f"No requested Colab GPU could be allocated across {chain_str}. {summary}")

    async def _resolve_model_plan(
        self,
        repo_id: str,
        filename: str,
        *,
        mmproj_filename: str | None = None,
        mmproj_size_bytes: int | None = None,
        model_size_bytes: int | None = None,
    ) -> tuple[bool, str | None, int | None, int | None]:
        curated_model_size, curated_mm_size = lookup_curated_model_sizes(repo_id, filename)
        resolved_model_size = _clean_positive_int(model_size_bytes)
        if mmproj_filename:
            try:
                cleaned = validate_gguf_file(mmproj_filename)
                if cleaned == "__auto__":
                    raise ValidationError("Invalid mmproj filename '__auto__'.")
            except ValidationError as exc:
                raise SessionError(str(exc)) from None
            size = _clean_positive_int(mmproj_size_bytes) or curated_mm_size
            return True, cleaned, size, (resolved_model_size or curated_model_size)
        if self.hf is None:
            return False, None, None, (resolved_model_size or curated_model_size)
        try:
            if hasattr(self.hf, "inspect_repo_files"):
                info = await self.hf.inspect_repo_files(repo_id, selected_filename=filename)
            else:
                raw_files = await self.hf.list_gguf_files(repo_id)
                info = build_repo_model_info(repo_id, raw_files, selected_filename=filename)
        except (HuggingFaceError, ValidationError, ValueError) as exc:
            raise SessionError(str(exc)) from None
        except (httpx.HTTPError, OSError) as exc:
            raise SessionError(
                f"Could not inspect Hugging Face repository {repo_id} before starting session: {exc}"
            ) from None
        mm_name = info.get("mmproj_filename") or None
        mm_size = _clean_positive_int(info.get("mmproj_size_bytes")) if mm_name else None
        hf_model_size = _extract_model_size_from_info(info, filename)
        return (
            bool(info.get("vision") and mm_name),
            mm_name,
            mm_size or (curated_mm_size if mm_name else None),
            resolved_model_size or hf_model_size or curated_model_size,
        )

    async def _resolve_vision_plan(
        self,
        repo_id: str,
        filename: str,
        *,
        mmproj_filename: str | None = None,
        mmproj_size_bytes: int | None = None,
    ) -> tuple[bool, str | None, int | None]:
        is_vision, mm_name, mm_size, _ = await self._resolve_model_plan(
            repo_id,
            filename,
            mmproj_filename=mmproj_filename,
            mmproj_size_bytes=mmproj_size_bytes,
        )
        return is_vision, mm_name, mm_size

    async def _start_locked(
        self,
        repo_id: str,
        filename: str,
        *,
        mmproj_filename: str | None = None,
        mmproj_size_bytes: int | None = None,
    ) -> dict[str, Any]:
        if self._active_task and not self._active_task.done():
            raise SessionError("A session operation is already in progress.")
        writable, storage_err = check_token_storage_writable()
        if not writable:
            raise SessionError(storage_err or "token storage is not writable")
        self._check_cli_version_guard()
        if not self.store.get("auth", "authenticated", default=False):
            raise SessionError("Sign in to Google Colab from Settings before starting a GPU session.")
        session = self.store.get("session", default={})
        if session.get("status") in {"running", "provisioning", "bootstrapping", "building", "downloading_model", "connecting_tunnel", "reconnecting"}:
            raise SessionError("A model session is already active. Stop or restart it before starting another.")
        if session.get("status") in {"stale", "error"} and session.get("session_name"):
            raise SessionError("A saved Colab session still needs cleanup. Stop it or use Quick restart first.")
        is_vision, resolved_mmproj, resolved_mmproj_size, resolved_model_size = await self._resolve_model_plan(
            repo_id, filename,
            mmproj_filename=mmproj_filename,
            mmproj_size_bytes=mmproj_size_bytes,
        )
        self.store.replace_session({
            "repo_id": repo_id,
            "filename": filename,
            "model_size_bytes": resolved_model_size,
            "vision": is_vision,
            "mmproj_filename": resolved_mmproj,
            "mmproj_size_bytes": resolved_mmproj_size,
        })
        self._active_task = asyncio.create_task(
            self._start_workflow(
                repo_id,
                filename,
                mmproj_filename=resolved_mmproj,
                mmproj_size_bytes=resolved_mmproj_size,
                model_size_bytes=resolved_model_size,
            )
        )
        return {"accepted": True, "message": "Session startup queued."}

    async def start(
        self,
        repo_id: str,
        filename: str,
        *,
        mmproj_filename: str | None = None,
        mmproj_size_bytes: int | None = None,
    ) -> dict[str, Any]:
        async with self._lock:
            return await self._start_locked(
                repo_id,
                filename,
                mmproj_filename=mmproj_filename,
                mmproj_size_bytes=mmproj_size_bytes,
            )

    def _extract_agent_error_detail(self, result: CommandResult) -> str:
        if self._agent_error_detail:
            return self._agent_error_detail
        stdout = result.stdout or ""
        for line in stdout.splitlines():
            parsed = AgentOutputParser.parse_line(line)
            if parsed and (parsed.get("error_detail") or parsed.get("mmproj_error")):
                detail = str(parsed.get("error_detail") or parsed.get("message") or "").strip()[:500]
                if detail:
                    self._agent_error_detail = detail
                    return detail
        return ""

    def _is_pinned_download_failure(self, result: CommandResult) -> bool:
        if self._build_download_failed:
            return True
        stdout = result.stdout or ""
        for line in stdout.splitlines():
            parsed = AgentOutputParser.parse_line(line)
            if parsed and parsed.get("build_download_failed"):
                self._build_download_failed = True
                self._build_download_failed_arch = str(parsed.get("gpu_arch") or "").strip().lower()
                self._build_download_error = str(parsed.get("message") or "")
                return True
        low = stdout.lower()
        return "pinned " in low and "build download failed" in low and "verification failed" not in low

    def _describe_missing_cache_reason(self, target_arch: str | None) -> str:
        if target_arch:
            archive, _, _ = cache_paths_for_arch(target_arch)
            if archive.is_file():
                return f"local cache for {target_arch} failed integrity verification"
        other_arches: list[str] = []
        if settings.cache_dir.is_dir():
            for path in sorted(settings.cache_dir.glob("llama-build-*.tar.gz")):
                name = path.name
                arch = name[len("llama-build-"):-len(".tar.gz")].strip().lower()
                if arch and arch != (target_arch or ""):
                    other_arches.append(arch)
        if settings.build_cache.is_file():
            legacy_arch = str(_read_build_cache_metadata().get("gpu_arch") or "").strip().lower()
            if target_arch and legacy_arch and legacy_arch != target_arch:
                other_arches.append(legacy_arch)
            elif not _verify_build_cache_integrity():
                return "legacy local cache failed integrity verification"
            elif target_arch and not legacy_arch:
                return f"legacy local cache has unknown arch and cannot be used for {target_arch}"
        if other_arches:
            unique_arches = ", ".join(sorted(set(other_arches)))
            return f"arch mismatch: only local cache for {unique_arches} exists, not {target_arch}"
        return "no local cache downloaded; pre-download in Settings → llama.cpp build to enable fallback"

    async def _start_workflow(
        self,
        repo_id: str,
        filename: str,
        *,
        mmproj_filename: str | None = None,
        mmproj_size_bytes: int | None = None,
        model_size_bytes: int | None = None,
    ) -> None:
        session_name: str | None = None
        history_id: str | None = None
        self._build_download_failed = False
        self._build_download_failed_arch = ""
        self._build_download_error = ""
        self._agent_error_detail = ""
        resolved_model_size = _clean_positive_int(model_size_bytes)
        if mmproj_filename is None and self.hf is not None:
            is_vision, mmproj_filename, mmproj_size_bytes, hf_model_size = await self._resolve_model_plan(
                repo_id,
                filename,
                model_size_bytes=resolved_model_size,
            )
            resolved_model_size = hf_model_size
            self.store.replace_session({
                "model_size_bytes": resolved_model_size,
                "vision": is_vision,
                "mmproj_filename": mmproj_filename,
                "mmproj_size_bytes": mmproj_size_bytes,
            })
        elif resolved_model_size is None:
            curated_model_size, curated_mm_size = lookup_curated_model_sizes(repo_id, filename)
            resolved_model_size = curated_model_size or _clean_positive_int(
                self.store.get("session", "model_size_bytes", default=None)
            )
            if mmproj_filename and mmproj_size_bytes is None:
                mmproj_size_bytes = curated_mm_size
        gpu_selection_setting, initial_chain = _build_chain_for_selection(self.store)
        self.store.replace_session({
            "gpu_requested": gpu_selection_setting,
            "gpu_chain": list(initial_chain),
            "gpu_attempts": [],
            "gpu_downgraded": False,
            "gpu_fallback_summary": None,
        })
        if self.history is not None:
            entry = self.history.add({
                "repo_id": repo_id,
                "filename": filename,
                "quantization": extract_quantization(filename),
                "gpu_selection": gpu_selection_setting,
                "gpu_chain": list(initial_chain),
                "gpu_attempts": [],
                "gpu_downgraded": False,
                "gpu_fallback_summary": None,
                "context_size": str(self.store.get("settings", "context_size", default="AUTO") or "AUTO"),
                "parallel_requests": str(self.store.get("settings", "parallel_requests", default="AUTO") or "AUTO"),
                "usage_preset": str(self.store.get("settings", "usage_preset", default="agent") or "agent"),
                "prompt_caching": bool(self.store.get("settings", "prompt_caching", default=True)),
                "upload_build_to_drive": bool(self.store.get("settings", "upload_build_to_drive", default=False)),
                "started_at": utc_now(),
                "final_status": "provisioning",
                "vision": bool(mmproj_filename or self.store.get("session", "vision", default=False)),
            })
            history_id = entry["id"]
            self._current_history_id = history_id
        try:
            await self.emit("provisioning", f"Requesting a Colab GPU runtime ({' → '.join(initial_chain)}).", 3)
            session_name, gpu = await self._create_gpu_session(
                model_size_bytes=resolved_model_size,
                mmproj_size_bytes=mmproj_size_bytes,
            )
            cur_sess = self.store.get("session", default={}) or {}
            if self.history is not None and history_id:
                self.history.update(history_id, {
                    "session_name": session_name,
                    "gpu_allocated": gpu,
                    "gpu_chain": cur_sess.get("gpu_chain") or list(initial_chain),
                    "gpu_attempts": cur_sess.get("gpu_attempts") or [],
                    "gpu_downgraded": bool(cur_sess.get("gpu_downgraded", False)),
                    "gpu_fallback_summary": cur_sess.get("gpu_fallback_summary"),
                    "provision_mode": cur_sess.get("provision_mode"),
                    "public_api_runtime_name": cur_sess.get("public_api_runtime_name"),
                })
            chain_used = cur_sess.get("gpu_chain") or list(initial_chain)
            if cur_sess.get("gpu_downgraded") and chain_used:
                boot_msg = f"Colab {gpu} allocated (stepped down from {chain_used[0]}). Preparing the in-Colab Agent."
            else:
                boot_msg = f"Colab {gpu} allocated. Preparing the in-Colab Agent."
            await self.emit("bootstrapping", boot_msg, 10)
            pinned_release = PINNED_RELEASES.get(gpu)
            target_arch = pinned_release["arch"] if pinned_release else None
            upload_build_to_drive = bool(self.store.get("settings", "upload_build_to_drive", default=False))
            context_size = str(self.store.get("settings", "context_size", default="AUTO") or "AUTO")
            parallel_requests = str(self.store.get("settings", "parallel_requests", default="AUTO") or "AUTO")
            prompt_caching = bool(self.store.get("settings", "prompt_caching", default=True))
            usage_preset = str(self.store.get("settings", "usage_preset", default="agent") or "agent")
            script = AgentScriptBuilder().build(
                repo_id, filename,
                upload_build_to_drive,
                cached_archive_sha256="",
                cached_arch="",
                context_size=context_size,
                parallel_requests=parallel_requests,
                pinned_release=pinned_release,
                use_cached_fallback=False,
                prompt_caching=prompt_caching,
                usage_preset=usage_preset,
                mmproj_filename=mmproj_filename,
                mmproj_size_bytes=mmproj_size_bytes,
            )
            if pinned_release is not None:
                await self.emit(
                    "downloading_build",
                    f"Downloading pinned build inside Colab ({gpu} / {target_arch}).",
                    15,
                    step_progress=0,
                )
            result = await self.cli.run(
                "exec", "-s", session_name, "-f", str(script),
                "--timeout", str(BOOTSTRAP_EXEC_SILENCE_TIMEOUT_SECONDS),
                timeout=7200, on_line=self._cli_line,
            )
            if not result.ok:
                if pinned_release is not None and self._is_pinned_download_failure(result):
                    fallback_arch = self._build_download_failed_arch or target_arch
                    resolved_cache = resolve_local_cache(fallback_arch) if fallback_arch else None
                    if (
                        resolved_cache is not None
                        and resolved_cache[2]
                        and fallback_arch
                        and resolved_cache[2] != fallback_arch
                    ):
                        resolved_cache = None
                    if resolved_cache is not None:
                        cache_archive_path, expected_cache_sha256, cached_arch = resolved_cache
                        await self.events.publish({
                            "type": "log",
                            "level": "warning",
                            "message": (
                                f"In-Colab pinned build download failed for {gpu} ({fallback_arch}). "
                                f"Falling back to verified local cache for {cached_arch}."
                            ),
                        })
                        await self.emit(
                            "restoring_build",
                            f"Restoring local cache (download failed) for {gpu} ({cached_arch}).",
                            15,
                            step_progress=0,
                        )
                        upload = await self.cli.run(
                            "upload", "-s", session_name, str(cache_archive_path),
                            "/content/llama-build-cache.tar.gz", timeout=600,
                            on_line=self._cli_line,
                        )
                        if not upload.ok:
                            raise SessionError("Could not upload the fallback local llama.cpp build cache.")
                        fallback_script = AgentScriptBuilder().build(
                            repo_id, filename,
                            upload_build_to_drive,
                            cached_archive_sha256=expected_cache_sha256,
                            cached_arch=cached_arch,
                            context_size=context_size,
                            parallel_requests=parallel_requests,
                            pinned_release=pinned_release,
                            use_cached_fallback=True,
                            prompt_caching=prompt_caching,
                            usage_preset=usage_preset,
                            mmproj_filename=mmproj_filename,
                            mmproj_size_bytes=mmproj_size_bytes,
                        )
                        result = await self.cli.run(
                            "exec", "-s", session_name, "-f", str(fallback_script),
                            "--timeout", str(BOOTSTRAP_EXEC_SILENCE_TIMEOUT_SECONDS),
                            timeout=7200, on_line=self._cli_line,
                        )
                        if not result.ok:
                            detail = self._extract_agent_error_detail(result)
                            if detail:
                                raise SessionError(detail)
                            raise SessionError("The Colab Agent failed after restoring the local build cache. Review the live logs for the failed step.")
                    else:
                        reason_detail = self._describe_missing_cache_reason(fallback_arch)
                        err_msg = (
                            f"In-Colab pinned build download failed for {gpu} ({fallback_arch}) and "
                            f"no valid local cache for {fallback_arch} is available ({reason_detail})."
                        )
                        await self.events.publish({
                            "type": "log",
                            "level": "error",
                            "message": err_msg,
                        })
                        raise SessionError(err_msg)
                else:
                    detail = self._extract_agent_error_detail(result)
                    if detail:
                        raise SessionError(detail)
                    raise SessionError("The Colab Agent failed. Review the live logs for the failed step.")
            await self.emit("connecting_tunnel", "Opening the private SSH port forward to llama-server.", 96)
            await self._start_tunnel_attempt(session_name)
            now = utc_now()
            active_filename = self.store.get("session", "filename") or filename
            self.store.replace_session({
                "status": "running", "session_name": session_name, "gpu": gpu,
                "repo_id": repo_id, "filename": active_filename, "error": None, "progress": 100,
                "step_progress": {"provision": 100, "build": 100, "model": 100, "tunnel": 100},
                "message": "Model is ready. Connect with the local Base URL and API key.",
                "idle_warning": False,
                "cache_key": f"{session_name}:{repo_id}:{active_filename}",
                **session_metrics_reset_patch(started_at=now, last_activity=now),
            })
            if self.history is not None and history_id:
                self.history.update(history_id, {
                    "final_status": "running",
                    "gpu_name": self.store.get("session", "gpu_name"),
                    "filename": self.store.get("session", "filename") or filename,
                    "error": None,
                })
            await self.events.publish({"type": "session", "status": "running", "progress": 100,
                                       "message": "Model server is ready."})
            self._ensure_monitor()
        except Exception as exc:
            self.last_error = str(exc)
            # Automatic rollback: stop the Colab runtime if provisioning succeeded
            if session_name:
                cur_sess = self.store.get("session", default={}) or {}
                prov_mode = cur_sess.get("provision_mode")
                rt_name = cur_sess.get("public_api_runtime_name")
                await self.events.publish({"type": "log", "level": "warning",
                                           "message": f"Startup failed. Attempting to stop Colab runtime {session_name}..."})
                try:
                    ok, already_gone, _auth_req, _detail = await self._stop_runtime(
                        session_name,
                        provision_mode=prov_mode,
                        runtime_name=rt_name,
                        timeout=180,
                    )
                    if ok and not already_gone:
                        self.store.replace_session({
                            "session_name": None,
                            "provision_mode": None,
                            "public_api_runtime_name": None,
                        })
                        await self.events.publish({"type": "log", "level": "info",
                                                   "message": f"Colab runtime {session_name} stopped successfully."})
                    elif ok and already_gone:
                        self.store.replace_session({
                            "session_name": None,
                            "provision_mode": None,
                            "public_api_runtime_name": None,
                        })
                        await self.events.publish({"type": "log", "level": "info",
                                                   "message": f"Colab reported session '{session_name}' not found (already stopped or expired). Clearing local session record."})
                    else:
                        await self.events.publish({"type": "log", "level": "warning",
                                                   "message": f"Colab runtime {session_name} stop returned error; "
                                                                "session may still be allocated. Manual stop required."})
                except Exception as stop_exc:
                    await self.events.publish({"type": "log", "level": "error",
                                               "message": f"Failed to stop Colab runtime {session_name}: {stop_exc}"})
            await self.tunnel.stop()
            # Report explicit outcome: if session still exists, error hides it; if gone, clear error.
            remaining = self.store.get("session", default={}).get("session_name")
            if self.history is not None and history_id:
                cur_err_sess = self.store.get("session", default={}) or {}
                self.history.update(history_id, {
                    "final_status": "error",
                    "ended_at": utc_now(),
                    "error": str(exc)[:500],
                    "session_name": remaining,
                    "gpu_chain": cur_err_sess.get("gpu_chain") or list(initial_chain),
                    "gpu_attempts": cur_err_sess.get("gpu_attempts") or [],
                    "gpu_downgraded": bool(cur_err_sess.get("gpu_downgraded", False)),
                    "gpu_fallback_summary": cur_err_sess.get("gpu_fallback_summary"),
                })
            if remaining:
                self.store.replace_session({"status": "error", "error": str(exc)[:500],
                                            "message": "Session startup failed. The Colab runtime may still be allocated; "
                                                       "use Stop to release it.",
                                            "progress": 0,
                                            "step_progress": {"provision": 0, "build": 0, "model": 0, "tunnel": 0}})
            else:
                self.store.replace_session({"status": "error", "error": str(exc)[:500],
                                            "message": "Session startup failed. Colab runtime released.",
                                            "progress": 0,
                                            "step_progress": {"provision": 0, "build": 0, "model": 0, "tunnel": 0}})
            await self.events.publish({"type": "session", "status": "error",
                                       "message": "Session startup failed. " + str(exc)[:300]})

    def _mark_history_stopped_for_session(self, session_name: str | None) -> None:
        if self.history is None:
            self._current_history_id = None
            return
        ended_at = utc_now()
        if self._current_history_id:
            self.history.update(self._current_history_id, {
                "final_status": "stopped",
                "ended_at": ended_at,
                "error": None,
            })
            self._current_history_id = None
        if session_name:
            for entry in self.history.list_entries():
                if (
                    entry.get("session_name") == session_name
                    and entry.get("final_status") in _UNFINISHED_HISTORY_STATUSES
                ):
                    self.history.update(entry["id"], {
                        "final_status": "stopped",
                        "ended_at": ended_at,
                        "error": None,
                    })

    async def stop_unfinished_history_sessions(self) -> tuple[bool, list[str]]:
        async with self._lock:
            if self.history is None:
                return True, []
            unique_entries: list[tuple[str, str | None, str | None]] = []
            seen: set[str] = set()
            for entry in self.history.list_entries():
                sname = entry.get("session_name")
                if (
                    sname
                    and entry.get("final_status") in _UNFINISHED_HISTORY_STATUSES
                    and sname not in seen
                ):
                    seen.add(sname)
                    unique_entries.append((
                        str(sname),
                        entry.get("provision_mode"),
                        entry.get("public_api_runtime_name"),
                    ))
            if not unique_entries:
                return True, []
            if not self.store.get("auth", "authenticated", default=False):
                return False, [item[0] for item in unique_entries]
            failed: list[str] = []
            for sname, prov_mode, rt_name in unique_entries:
                ok, already_gone, _auth_req, _detail = await self._stop_runtime(
                    sname,
                    provision_mode=prov_mode,
                    runtime_name=rt_name,
                    timeout=180,
                )
                if ok:
                    if already_gone:
                        await self.events.publish({
                            "type": "log",
                            "level": "info",
                            "message": f"Colab reported session '{sname}' not found (already stopped or expired). Clearing local history record.",
                        })
                    self._mark_history_stopped_for_session(sname)
                else:
                    failed.append(sname)
            return len(failed) == 0, failed

    async def stop(self) -> dict[str, Any]:
        async with self._lock:
            current = self.store.get("session", default={})
            session_name = current.get("session_name")
            active = self._active_task
            if active and not active.done():
                if not session_name:
                    raise SessionError("GPU provisioning has not completed yet; wait for the CLI allocation result before stopping.")
                active.cancel()
                try:
                    await active
                except asyncio.CancelledError:
                    pass
            current = self.store.get("session", default={})
            session_name = current.get("session_name")
            if self._monitor_task:
                if self._monitor_task is not asyncio.current_task():
                    self._monitor_task.cancel()
                    try:
                        await self._monitor_task
                    except asyncio.CancelledError:
                        pass
                self._monitor_task = None
            await self.emit("stopping", "Closing the SSH tunnel and Colab session.", 10)
            await self.tunnel.stop()
            already_gone = False
            if session_name:
                if not self.store.get("auth", "authenticated", default=False):
                    raise SessionError(f"{_AUTH_SIGNIN_MESSAGE} before stopping a Colab session.")
                ok, found_gone, auth_req, detail = await self._stop_runtime(
                    session_name,
                    provision_mode=current.get("provision_mode"),
                    runtime_name=current.get("public_api_runtime_name"),
                    timeout=180,
                )
                if not ok:
                    if auth_req:
                        err_text = (
                            detail
                            if current.get("provision_mode") == "public_api" and detail
                            else f"Colab authentication is missing or expired. {_AUTH_SIGNIN_MESSAGE}, then retry Stop."
                        )
                        self.store.replace_session({
                            "status": "stale",
                            "error": err_text,
                            "message": err_text,
                            "progress": 0,
                            "idle_auto_stop_deadline": None,
                            "idle_auto_stop_countdown_seconds": None,
                        })
                        if self.history is not None and self._current_history_id:
                            self.history.update(self._current_history_id, {
                                "final_status": "stale",
                                "error": err_text,
                            })
                        await self.events.publish({
                            "type": "session",
                            "status": "stale",
                            "message": err_text,
                        })
                        return {"stopped": False, "auth_required": True}
                    else:
                        # Stop failed — keep a visible error/stale state; do NOT report idle.
                        err_text = (
                            detail
                            if current.get("provision_mode") == "public_api" and detail
                            else ("Colab stop command returned an error; "
                                  "the runtime may still be allocated. Use Quick restart or manual stop.")
                        )
                        self.store.replace_session({"status": "stale", "error": err_text,
                                                    "message": "Colab session stop failed. The GPU runtime may still be active. "
                                                                    "Quick restart is available.",
                                                    "progress": 0,
                                                    "idle_auto_stop_deadline": None,
                                                    "idle_auto_stop_countdown_seconds": None})
                        if self.history is not None and self._current_history_id:
                            self.history.update(self._current_history_id, {
                                "final_status": "stale",
                                "error": err_text,
                            })
                        await self.events.publish({"type": "session", "status": "stale",
                                                  "message": "Colab session stop failed. The GPU runtime may still be active. "
                                                                   "Quick restart is available."})
                        return {"stopped": False}
                if found_gone:
                    already_gone = True
                    await self.events.publish({
                        "type": "log",
                        "level": "info",
                        "message": f"Colab reported session '{session_name}' not found (already stopped or expired). Clearing local session record.",
                    })
            else:
                # No session_name: still try to clean up tunnel and mark idle
                pass
            # If we reach here, either there was no session_name, stop succeeded, or Colab reported it gone
            if self._monitor_task:
                self._monitor_task.cancel()
                self._monitor_task = None
            self._mark_history_stopped_for_session(session_name)
            message = (
                "Colab reported session not found (already stopped). Local record cleared."
                if already_gone
                else "Session stopped. Local cache and sign-in were preserved."
            )
            keep = {"status": "idle", "session_name": None, "gpu": None,
                    "gpu_requested": None, "gpu_chain": [], "gpu_attempts": [],
                    "gpu_downgraded": False, "gpu_fallback_summary": None,
                    "provision_mode": None, "public_api_runtime_name": None,
                    "repo_id": current.get("repo_id"), "filename": current.get("filename"),
                    "vision": bool(current.get("vision", False)),
                    "mmproj_filename": current.get("mmproj_filename"),
                    "mmproj_size_bytes": current.get("mmproj_size_bytes"),
                    "error": None, "progress": 0,
                    "step_progress": {"provision": 0, "build": 0, "model": 0, "tunnel": 0},
                    "message": message,
                    "idle_warning": False, "gpu_name": None, "vram_total_gb": None, "vram_free_gb": None,
                    "context": None, "parallel": None, "per_slot_context": None, "sizing_summary": None,
                    "native_context": None, "native_context_capped": False,
                    "cache_key": None,
                    **session_metrics_reset_patch(started_at=None, last_activity=None)}
            self.store.replace_session(keep)
            await self.events.publish({"type": "session", "status": "idle", "message": keep["message"]})
            if already_gone:
                return {"stopped": True, "already_gone": True}
            return {"stopped": True}

    async def terminate_and_delete(self, entry_id: str) -> dict[str, Any]:
        if self.history is None:
            raise KeyError(entry_id)
        async with self._lock:
            entry = self.history.get(entry_id)
            if entry is None:
                raise KeyError(entry_id)
            session_name = entry.get("session_name")
            current = self.store.get("session", default={}) or {}
            matches_current = bool(
                (session_name and current.get("session_name") == session_name)
                or self._current_history_id == entry_id
            )
            needs_stop = bool(
                session_name
                and (
                    entry.get("final_status") in {
                        "running",
                        "provisioning",
                        "bootstrapping",
                        "building",
                        "downloading_model",
                        "connecting_tunnel",
                        "reconnecting",
                        "stale",
                        "error",
                    }
                    or matches_current
                )
            )
            stopped_runtime = False
            already_gone = False
            if needs_stop:
                if not self.store.get("auth", "authenticated", default=False):
                    raise SessionError(f"{_AUTH_SIGNIN_MESSAGE} before stopping a Colab session.")
                if matches_current and self.tunnel is not None:
                    await self.tunnel.stop()
                prov_mode = entry.get("provision_mode") or (current.get("provision_mode") if matches_current else None)
                rt_name = entry.get("public_api_runtime_name") or (current.get("public_api_runtime_name") if matches_current else None)
                ok, found_gone, auth_req, detail = await self._stop_runtime(
                    session_name,
                    provision_mode=prov_mode,
                    runtime_name=rt_name,
                    timeout=180,
                )
                if not ok:
                    if auth_req:
                        raise SessionError(
                            detail
                            if prov_mode == "public_api" and detail
                            else f"Colab authentication is missing or expired. {_AUTH_SIGNIN_MESSAGE}, then retry."
                        )
                    raise SessionError(
                        f"Failed to stop Colab runtime '{session_name}'. "
                        "The record was kept so you do not orphan a running GPU. Stop it manually or retry."
                    )
                if found_gone:
                    already_gone = True
                    await self.events.publish({
                        "type": "log",
                        "level": "info",
                        "message": f"Colab reported session '{session_name}' not found (already stopped or expired). Deleting local history record.",
                    })
                else:
                    stopped_runtime = True

            self.history.delete(entry_id)
            if matches_current:
                if self._monitor_task:
                    self._monitor_task.cancel()
                    self._monitor_task = None
                self._current_history_id = None
                self.store.replace_session({
                    "status": "idle",
                    "session_name": None,
                    "gpu": None,
                    "gpu_requested": None,
                    "gpu_chain": [],
                    "gpu_attempts": [],
                    "gpu_downgraded": False,
                    "gpu_fallback_summary": None,
                    "provision_mode": None,
                    "public_api_runtime_name": None,
                    "error": None,
                    "progress": 0,
                    "step_progress": {"provision": 0, "build": 0, "model": 0, "tunnel": 0},
                    "message": "Session terminated and removed from history.",
                    "idle_warning": False,
                    "gpu_name": None,
                    "vram_total_gb": None,
                    "vram_free_gb": None,
                    **session_metrics_reset_patch(started_at=None, last_activity=None),
                })
            res: dict[str, Any] = {"deleted": True, "entry_id": entry_id, "stopped_runtime": stopped_runtime}
            if already_gone:
                res["already_gone"] = True
            return res

    async def restart(self) -> dict[str, Any]:
        async with self._lock:
            self._check_cli_version_guard()
            if not self.store.get("auth", "authenticated", default=False):
                raise SessionError(f"{_AUTH_SIGNIN_MESSAGE} before restarting a GPU session.")
            current = self.store.get("session", default={})
            repo_id, filename = current.get("repo_id"), current.get("filename")
            if not repo_id or not filename:
                raise SessionError("There is no previous model selection to restart.")
            active = self._active_task
            if active and not active.done():
                raise SessionError("A session operation is already in progress.")
            if self._monitor_task:
                if self._monitor_task is not asyncio.current_task():
                    self._monitor_task.cancel()
                    try:
                        await self._monitor_task
                    except asyncio.CancelledError:
                        pass
                self._monitor_task = None
            await self.tunnel.stop()
            if current.get("session_name"):
                await self._stop_runtime(
                    current["session_name"],
                    provision_mode=current.get("provision_mode"),
                    runtime_name=current.get("public_api_runtime_name"),
                    timeout=90,
                )
            self.store.replace_session({
                "status": "idle", "session_name": None, "error": None,
                "gpu_requested": None, "gpu_chain": [], "gpu_attempts": [],
                "gpu_downgraded": False, "gpu_fallback_summary": None,
                "provision_mode": None, "public_api_runtime_name": None,
                "cache_key": None,
                **session_metrics_reset_patch(started_at=None, last_activity=None),
            })
            if self.hf is None and current.get("mmproj_filename"):
                return await self._start_locked(
                    repo_id,
                    filename,
                    mmproj_filename=current.get("mmproj_filename"),
                    mmproj_size_bytes=current.get("mmproj_size_bytes"),
                )
            return await self._start_locked(repo_id, filename)

    def _ensure_monitor(self) -> None:
        if not self._monitor_task or self._monitor_task.done():
            self._monitor_task = asyncio.create_task(self._monitor())

    async def _confirm_tunnel_needs_reconnect(self) -> bool:
        """Require consecutive probe failures (or process exit) before restarting SSH."""
        if not self.tunnel.is_running:
            return True
        if await self.tunnel.probe():
            return False
        threshold = max(1, int(self._probe_failure_threshold))
        for _ in range(threshold - 1):
            if self._probe_retry_delay > 0:
                await asyncio.sleep(self._probe_retry_delay)
            if self.store.get("session", "status") not in {"running", "reconnecting"}:
                return False
            if not self.tunnel.is_running:
                return True
            if await self.tunnel.probe():
                await self.events.publish({
                    "type": "log",
                    "level": "info",
                    "message": "SSH tunnel health probe recovered after transient delay; keeping active tunnel.",
                })
                return False
        return True

    async def _start_tunnel_attempt(self, name: str, *, force: bool = False) -> None:
        allow_v1 = bool(self.store.get("settings", "cli_v1_migration_enabled", default=False))
        kwargs: dict[str, Any] = {}
        try:
            sig = inspect.signature(self.tunnel.start)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            accepts_force = "force" in sig.parameters or has_var_kw
            accepts_allow_v1 = "allow_v1_migration" in sig.parameters or has_var_kw
        except (TypeError, ValueError):
            accepts_force = False
            accepts_allow_v1 = False
        if force and accepts_force:
            kwargs["force"] = True
        if allow_v1 and accepts_allow_v1:
            kwargs["allow_v1_migration"] = True
        await self.tunnel.start(name, **kwargs)

    async def _reconnect_tunnel(self, name: str) -> bool:
        """Retry tunnel reconnection with backoff and verify server health before resuming."""
        await self._maybe_refresh_public_api_token(name)
        max_attempts = max(1, int(self._reconnect_max_attempts))
        use_force = False
        last_exc: Exception | None = None

        initial_msg = f"Private SSH tunnel was interrupted. Reconnecting (attempt 1/{max_attempts})..."
        self.store.replace_session({"status": "reconnecting", "message": initial_msg})
        await self.events.publish({"type": "tunnel", "status": "reconnecting", "message": initial_msg})
        await self.events.publish({"type": "session", "status": "reconnecting", "message": initial_msg})

        for attempt in range(1, max_attempts + 1):
            if attempt > 1:
                delay = (
                    float(self._reconnect_backoff[min(attempt - 2, len(self._reconnect_backoff) - 1)])
                    if self._reconnect_backoff
                    else 0.0
                )
                wait_msg = f"SSH tunnel reconnect failed; retrying attempt {attempt}/{max_attempts} in {delay:g}s..."
                self.store.replace_session({"status": "reconnecting", "message": wait_msg})
                await self.events.publish({"type": "log", "level": "warning", "message": wait_msg})
                if delay > 0:
                    await asyncio.sleep(delay)
                if (
                    self.store.get("session", "status") != "reconnecting"
                    or self.store.get("session", "session_name") != name
                ):
                    return False
                retry_msg = f"Retrying private SSH tunnel connection (attempt {attempt}/{max_attempts})..."
                self.store.replace_session({"status": "reconnecting", "message": retry_msg})
                await self.events.publish({"type": "tunnel", "status": "reconnecting", "message": retry_msg})

            try:
                await self._start_tunnel_attempt(name, force=use_force)
                if not await self.tunnel.probe():
                    raise RuntimeError("Model server health check failed through the reconnected tunnel.")
                self.store.replace_session({
                    "status": "running",
                    "error": None,
                    "progress": 100,
                    "step_progress": {"provision": 100, "build": 100, "model": 100, "tunnel": 100},
                    "message": "Private SSH tunnel restored. Model is ready.",
                })
                await self.events.publish({
                    "type": "tunnel",
                    "status": "connected",
                    "message": "Private SSH tunnel restored and model server health verified.",
                })
                await self.events.publish({
                    "type": "session",
                    "status": "running",
                    "progress": 100,
                    "message": "Private SSH tunnel restored. Model is ready.",
                })
                return True
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_exc = exc
                err_text = f"{exc} {getattr(self.tunnel, 'last_error', '') or ''}".lower()
                if any(tok in err_text for tok in ("429", "already-active-session", "session limit")):
                    use_force = True
                await self.events.publish({
                    "type": "log",
                    "level": "warning",
                    "message": f"SSH tunnel reconnect attempt {attempt}/{max_attempts} failed: {str(exc)[:240]}",
                })

        await self.tunnel.stop()
        err_msg = f"The private SSH tunnel could not be restored after {max_attempts} attempts. Use Quick restart."
        last_err = str(last_exc)[:500] if last_exc else err_msg
        self.store.replace_session({"status": "stale", "error": last_err, "message": err_msg})
        if self.history is not None and self._current_history_id:
            self.history.update(self._current_history_id, {"final_status": "stale", "error": last_err})
        await self.events.publish({"type": "session", "status": "stale", "message": err_msg})
        return False

    async def _evaluate_idle_state(
        self,
        previous_warning: bool | None,
        now: datetime | None = None,
    ) -> tuple[bool | None, bool]:
        """Evaluate idle warning or optional idle auto-stop countdown/stop.

        Returns (updated_previous_warning, did_auto_stop).
        """
        now_dt = now or datetime.now(timezone.utc)
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)
        last_activity = self.store.get("session", "last_activity")
        try:
            dt = datetime.fromisoformat(str(last_activity).replace("Z", "+00:00")) if last_activity else None
            if dt is not None and dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            idle_seconds = max(0.0, (now_dt - dt).total_seconds()) if dt else 0.0
        except (TypeError, ValueError):
            idle_seconds = 0.0

        auto_stop_enabled = bool(self.store.get("settings", "idle_auto_stop_enabled", default=True))
        auto_stop_minutes = int(self.store.get("settings", "idle_auto_stop_minutes", default=30) or 30)

        if not auto_stop_enabled:
            if self.store.get("session", "idle_auto_stop_deadline"):
                self.store.replace_session({
                    "idle_auto_stop_deadline": None,
                    "idle_auto_stop_countdown_seconds": None,
                })
            idle_minutes = idle_seconds / 60.0
            warning = idle_minutes >= settings.idle_warning_minutes
            # Only publish on transition (False->True or True->False).
            if warning != previous_warning:
                previous_warning = warning
                self.store.replace_session({"idle_warning": warning})
                if warning:
                    await self.events.publish({"type": "idle_warning", "status": "warning",
                                               "message": "The model has been idle for a while. LocalColab will not stop it automatically."})
            else:
                self.store.replace_session({"idle_warning": warning})
            return previous_warning, False

        threshold_seconds = max(1.0, auto_stop_minutes * 60.0)
        countdown_window = min(float(self._auto_stop_countdown_seconds), threshold_seconds / 2.0)
        warn_at_seconds = threshold_seconds - countdown_window
        deadline_raw = self.store.get("session", "idle_auto_stop_deadline")
        deadline: datetime | None = None
        if deadline_raw:
            try:
                deadline = datetime.fromisoformat(str(deadline_raw).replace("Z", "+00:00"))
                if deadline.tzinfo is None:
                    deadline = deadline.replace(tzinfo=timezone.utc)
            except (TypeError, ValueError):
                deadline = None

        if idle_seconds < warn_at_seconds:
            if deadline is not None:
                self.store.replace_session({
                    "idle_warning": False,
                    "idle_auto_stop_deadline": None,
                    "idle_auto_stop_countdown_seconds": None,
                })
                cancel_msg = "Activity resumed; idle auto-stop countdown cancelled."
                await self.events.publish({"type": "log", "level": "info", "message": cancel_msg})
                await self.events.publish({"type": "idle_auto_stop", "status": "cancelled", "message": cancel_msg})
            else:
                self.store.replace_session({"idle_warning": False})
            return False, False

        if deadline is None:
            remaining = max(countdown_window, threshold_seconds - idle_seconds)
            deadline = now_dt + timedelta(seconds=remaining)
            rem_int = max(1, int(round(remaining)))
            rem_label = f"{rem_int // 60} min" if rem_int >= 60 and rem_int % 60 == 0 else f"{rem_int}s"
            self.store.replace_session({
                "idle_warning": True,
                "idle_auto_stop_deadline": deadline.isoformat(),
                "idle_auto_stop_countdown_seconds": rem_int,
            })
            msg = f"Session idle ({auto_stop_minutes} min auto-stop enabled). Stopping in {rem_label} unless a new request arrives."
            await self.events.publish({"type": "log", "level": "warning", "message": msg})
            await self.events.publish({
                "type": "idle_auto_stop",
                "status": "countdown",
                "deadline": deadline.isoformat(),
                "remaining_seconds": rem_int,
                "message": msg,
            })
            return True, False

        remaining = (deadline - now_dt).total_seconds()
        if remaining > 0:
            self.store.replace_session({
                "idle_warning": True,
                "idle_auto_stop_countdown_seconds": max(1, int(math.ceil(remaining))),
            })
            return True, False

        stopping_msg = f"Idle timeout ({auto_stop_minutes} min) reached. Auto-stopping Colab session..."
        await self.events.publish({"type": "log", "level": "warning", "message": stopping_msg})
        await self.events.publish({"type": "idle_auto_stop", "status": "stopping", "message": stopping_msg})
        result = await self.stop()
        if result.get("stopped"):
            done_msg = "Session was auto-stopped after inactivity. Colab runtime released."
            await self.events.publish({"type": "log", "level": "info", "message": done_msg})
            await self.events.publish({"type": "idle_auto_stop", "status": "stopped", "message": done_msg})
        else:
            fail_msg = (
                "Idle auto-stop could not confirm Colab runtime release. "
                "Check Colab or use Stop / Quick restart so no runtime is orphaned."
            )
            await self.events.publish({"type": "log", "level": "error", "message": fail_msg})
            await self.events.publish({"type": "idle_auto_stop", "status": "stop_failed", "message": fail_msg})
        return False, True

    async def _monitor(self) -> None:
        status_script = AgentScriptBuilder.status_script()
        # Track warning state across ticks to publish only on transition.
        previous_warning: bool | None = None
        consecutive_status_failures = 0
        status_threshold = max(1, int(self._status_failure_threshold))
        while self.store.get("session", "status") in {"running", "reconnecting"}:
            sleep_for = self._monitor_interval
            deadline_raw = self.store.get("session", "idle_auto_stop_deadline")
            if deadline_raw:
                try:
                    dl = datetime.fromisoformat(str(deadline_raw).replace("Z", "+00:00"))
                    if dl.tzinfo is None:
                        dl = dl.replace(tzinfo=timezone.utc)
                    rem = (dl - datetime.now(timezone.utc)).total_seconds()
                    if rem <= sleep_for:
                        sleep_for = max(0.01, rem)
                except (TypeError, ValueError):
                    pass
            await asyncio.sleep(sleep_for)
            if self.store.get("session", "status") not in {"running", "reconnecting"}:
                return
            name = self.store.get("session", "session_name")
            if not name:
                return
            await self._maybe_refresh_public_api_token(name)
            if await self._confirm_tunnel_needs_reconnect():
                restored = await self._reconnect_tunnel(name)
                if not restored:
                    return
            if not self.store.get("auth", "authenticated", default=False):
                await self.tunnel.stop()
                return
            result = await self.cli.run("exec", "-s", name, "-f", str(status_script), timeout=45)
            if not result.ok:
                low_out = (result.stdout or "").lower()
                is_terminal = any(k in low_out for k in ("appears to be lost", "not found", "404", "401"))
                consecutive_status_failures += 1
                if not is_terminal and consecutive_status_failures < status_threshold:
                    await self.events.publish({
                        "type": "log",
                        "level": "warning",
                        "message": (
                            f"Colab status check failed ({consecutive_status_failures}/{status_threshold}); "
                            "keeping active session."
                        ),
                    })
                    continue
                self.store.replace_session({"status": "stale", "message": "Colab connection lost. Use Quick restart to reconnect."})
                await self.events.publish({"type": "session", "status": "stale",
                                           "message": "Colab connection lost. Quick restart is available."})
                await self.tunnel.stop()
                return
            consecutive_status_failures = 0
            match = re.search(r"LOCALCOLAB_STATUS=(\{.*\})", result.stdout)
            if match:
                try:
                    info = json.loads(match.group(1))
                    self.store.replace_session({k: info.get(k) for k in
                                                ("gpu_name", "vram_total_gb", "vram_free_gb")})
                    await self.events.publish({"type": "metrics", **info})
                    if not info.get("server_ready"):
                        self.store.replace_session({"status": "stale", "message": "Model server is not responding. Use Quick restart."})
                        await self.tunnel.stop()
                        return
                except json.JSONDecodeError:
                    pass
            previous_warning, did_stop = await self._evaluate_idle_state(previous_warning)
            if did_stop:
                return
