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

from app.agent.runner import AgentOutputParser, AgentScriptBuilder
from app.colab.auth import AuthManager
from app.colab.cli import ColabCLI, CommandResult
from app.colab.keyring_backend import check_token_storage_writable
from app.config import settings
from app.core.events import EventBus
from app.core.history import HistoryStore, extract_quantization
from app.core.state import StateStore, session_metrics_reset_patch, utc_now
from app.services.build_manager import BuildManager, PINNED_RELEASES, cache_paths_for_arch, resolve_local_cache
from app.tunnel.ssh import SSHTunnel


GPU_FALLBACKS = ("T4", "L4")  # default attempts only; G4/A100/H100 require explicit setting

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
EXPLICIT_GPU_TIERS = ("G4", "A100", "H100")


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
        "llama_cpp_commit": "1579b02545274244eb159d204218d8dfab37baf0",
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


class SessionManager:
    def __init__(self, cli: ColabCLI, auth: AuthManager, tunnel: SSHTunnel,
                 store: StateStore, events: EventBus,
                 history: HistoryStore | None = None,
                 builds: BuildManager | None = None) -> None:
        self.cli, self.auth, self.tunnel = cli, auth, tunnel
        self.store, self.events = store, events
        self.history = history
        self.builds = builds
        self._lock = asyncio.Lock()
        self._monitor_task: asyncio.Task | None = None
        self._active_task: asyncio.Task | None = None
        self.last_error: str | None = None
        self._last_build_info: dict[str, str] = {}
        self._current_history_id: str | None = None
        self._build_download_failed = False
        self._build_download_failed_arch = ""
        self._build_download_error = ""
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
                self.store.replace_session({
                    "gpu_name": result.get("gpu_name"),
                    "vram_total_gb": result.get("vram_total_gb"),
                    "vram_free_gb": result.get("vram_free_gb"),
                    "context": result.get("context"),
                    "parallel": result.get("parallel"),
                    "per_slot_context": result.get("per_slot_context"),
                    "sizing_summary": result.get("sizing_summary"),
                    "filename": result.get("filename") or self.store.get("session", "filename"),
                })
                await self.events.publish({"type": "metrics", **result})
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
                "llama_cpp_commit": "1579b02545274244eb159d204218d8dfab37baf0",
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

    async def _create_gpu_session(self) -> tuple[str, str]:
        session_name = "localcolab-" + uuid.uuid4().hex[:8]
        gpu_selection = str(self.store.get("settings", "gpu_selection", default="AUTO") or "AUTO").upper()
        if gpu_selection in ("T4", "L4"):
            requested_tries = [gpu_selection]
            allowed_tiers = ("T4", "L4")
        else:
            # Parse the user-configured GPU attempt order; default to T4,L4.
            requested_tries = [t.strip() for t in self.store.get("settings", "gpu_tier_attempts", default="T4,L4").split(",") if t.strip()]
            # Expensive tiers are attempted only with explicit user consent.
            explicit = bool(self.store.get("settings", "gpu_tier_attempts_explicit", default=False))
            allowed_tiers = GPU_FALLBACKS + EXPLICIT_GPU_TIERS if explicit else GPU_FALLBACKS
            if not explicit:
                requested_tries = [t for t in requested_tries if t in GPU_FALLBACKS] or list(GPU_FALLBACKS)

        last_output = ""
        for gpu in requested_tries:
            if gpu not in allowed_tiers:
                await self.events.publish({"type": "log", "level": "warning",
                                           "message": f"GPU tier '{gpu}' is not a supported auto-attempt; skipping."})
                continue
            await self.events.publish({"type": "log", "level": "info", "message": f"Requesting a Colab {gpu} GPU."})
            result = await self.cli.run("new", "-s", session_name, "--gpu", gpu,
                                        timeout=240, on_line=self._cli_line)
            last_output = result.stdout
            if result.ok:
                self.store.replace_session({"session_name": session_name, "gpu": gpu})
                return session_name, gpu
            # Do not keep trying when the failure is authentication/configuration related.
            low = last_output.lower()
            if any(x in low for x in ("unauthorized", "401", "403", "not authenticated", "oauth")):
                raise SessionError("Colab authentication is missing or expired. Sign in again from Settings.")
            await self.events.publish({"type": "log", "level": "warning",
                                       "message": f"{gpu} was unavailable; trying the next supported option."})
        raise SessionError("No requested Colab GPU could be allocated. " + (last_output[-300:] if last_output else "Check Colab availability and account limits."))

    async def _start_locked(self, repo_id: str, filename: str) -> dict[str, Any]:
        if self._active_task and not self._active_task.done():
            raise SessionError("A session operation is already in progress.")
        writable, storage_err = check_token_storage_writable()
        if not writable:
            raise SessionError(storage_err or "token storage is not writable")
        if not self.store.get("auth", "authenticated", default=False):
            raise SessionError("Sign in to Google Colab from Settings before starting a GPU session.")
        session = self.store.get("session", default={})
        if session.get("status") in {"running", "provisioning", "bootstrapping", "building", "downloading_model", "connecting_tunnel", "reconnecting"}:
            raise SessionError("A model session is already active. Stop or restart it before starting another.")
        if session.get("status") in {"stale", "error"} and session.get("session_name"):
            raise SessionError("A saved Colab session still needs cleanup. Stop it or use Quick restart first.")
        self.store.replace_session({"repo_id": repo_id, "filename": filename})
        self._active_task = asyncio.create_task(self._start_workflow(repo_id, filename))
        return {"accepted": True, "message": "Session startup queued."}

    async def start(self, repo_id: str, filename: str) -> dict[str, Any]:
        async with self._lock:
            return await self._start_locked(repo_id, filename)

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

    async def _start_workflow(self, repo_id: str, filename: str) -> None:
        session_name: str | None = None
        history_id: str | None = None
        self._build_download_failed = False
        self._build_download_failed_arch = ""
        self._build_download_error = ""
        if self.history is not None:
            entry = self.history.add({
                "repo_id": repo_id,
                "filename": filename,
                "quantization": extract_quantization(filename),
                "gpu_selection": str(self.store.get("settings", "gpu_selection", default="AUTO") or "AUTO"),
                "context_size": str(self.store.get("settings", "context_size", default="AUTO") or "AUTO"),
                "parallel_requests": str(self.store.get("settings", "parallel_requests", default="AUTO") or "AUTO"),
                "usage_preset": str(self.store.get("settings", "usage_preset", default="agent") or "agent"),
                "prompt_caching": bool(self.store.get("settings", "prompt_caching", default=True)),
                "upload_build_to_drive": bool(self.store.get("settings", "upload_build_to_drive", default=False)),
                "started_at": utc_now(),
                "final_status": "provisioning",
            })
            history_id = entry["id"]
            self._current_history_id = history_id
        try:
            await self.emit("provisioning", "Requesting a Colab GPU runtime.", 3)
            session_name, gpu = await self._create_gpu_session()
            if self.history is not None and history_id:
                self.history.update(history_id, {
                    "session_name": session_name,
                    "gpu_allocated": gpu,
                })
            await self.emit("bootstrapping", f"Colab {gpu} allocated. Preparing the in-Colab Agent.", 10)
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
                        )
                        result = await self.cli.run(
                            "exec", "-s", session_name, "-f", str(fallback_script),
                            "--timeout", str(BOOTSTRAP_EXEC_SILENCE_TIMEOUT_SECONDS),
                            timeout=7200, on_line=self._cli_line,
                        )
                        if not result.ok:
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
                    raise SessionError("The Colab Agent failed. Review the live logs for the failed step.")
            await self.emit("connecting_tunnel", "Opening the private SSH port forward to llama-server.", 96)
            await self.tunnel.start(session_name)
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
                await self.events.publish({"type": "log", "level": "warning",
                                           "message": f"Startup failed. Attempting to stop Colab runtime {session_name}..."})
                try:
                    stop_result = await self.cli.run("stop", "-s", session_name, timeout=180,
                                                     on_line=self._cli_line)
                    if stop_result.ok:
                        self.store.replace_session({"session_name": None})
                        await self.events.publish({"type": "log", "level": "info",
                                                   "message": f"Colab runtime {session_name} stopped successfully."})
                    elif _is_session_not_found_output(stop_result.stdout):
                        self.store.replace_session({"session_name": None})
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
                self.history.update(history_id, {
                    "final_status": "error",
                    "ended_at": utc_now(),
                    "error": str(exc)[:500],
                    "session_name": remaining,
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
            unique_names: list[str] = []
            seen: set[str] = set()
            for entry in self.history.list_entries():
                sname = entry.get("session_name")
                if (
                    sname
                    and entry.get("final_status") in _UNFINISHED_HISTORY_STATUSES
                    and sname not in seen
                ):
                    seen.add(sname)
                    unique_names.append(str(sname))
            if not unique_names:
                return True, []
            if not self.store.get("auth", "authenticated", default=False):
                return False, unique_names
            failed: list[str] = []
            for sname in unique_names:
                try:
                    result = await self.cli.run("stop", "-s", sname, timeout=180, on_line=self._cli_line)
                except Exception:
                    failed.append(sname)
                    continue
                if result.ok:
                    self._mark_history_stopped_for_session(sname)
                elif _is_session_not_found_output(result.stdout):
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
                result = await self.cli.run("stop", "-s", session_name, timeout=180,
                                            on_line=self._cli_line)
                if not result.ok:
                    if _is_session_not_found_output(result.stdout):
                        already_gone = True
                        await self.events.publish({
                            "type": "log",
                            "level": "info",
                            "message": f"Colab reported session '{session_name}' not found (already stopped or expired). Clearing local session record.",
                        })
                    elif _is_auth_error_output(result.stdout):
                        err_text = (
                            f"Colab authentication is missing or expired. {_AUTH_SIGNIN_MESSAGE}, then retry Stop."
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
                        err_text = ("Colab stop command returned an error; "
                                    "the runtime may still be allocated. Use Quick restart or manual stop.")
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
                    "repo_id": current.get("repo_id"), "filename": current.get("filename"),
                    "error": None, "progress": 0,
                    "step_progress": {"provision": 0, "build": 0, "model": 0, "tunnel": 0},
                    "message": message,
                    "idle_warning": False, "gpu_name": None, "vram_total_gb": None, "vram_free_gb": None,
                    "context": None, "parallel": None, "per_slot_context": None, "sizing_summary": None,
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
                try:
                    result = await self.cli.run("stop", "-s", session_name, timeout=180, on_line=self._cli_line)
                except Exception as exc:
                    raise SessionError(
                        f"Failed to stop Colab runtime '{session_name}'. "
                        "The record was kept so you do not orphan a running GPU. Stop it manually or retry."
                    ) from exc
                if not result.ok:
                    if _is_session_not_found_output(result.stdout):
                        already_gone = True
                        await self.events.publish({
                            "type": "log",
                            "level": "info",
                            "message": f"Colab reported session '{session_name}' not found (already stopped or expired). Deleting local history record.",
                        })
                    elif _is_auth_error_output(result.stdout):
                        raise SessionError(
                            f"Colab authentication is missing or expired. {_AUTH_SIGNIN_MESSAGE}, then retry."
                        )
                    else:
                        raise SessionError(
                            f"Failed to stop Colab runtime '{session_name}'. "
                            "The record was kept so you do not orphan a running GPU. Stop it manually or retry."
                        )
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
                await self.cli.run("stop", "-s", current["session_name"], timeout=90)
            self.store.replace_session({
                "status": "idle", "session_name": None, "error": None,
                "cache_key": None,
                **session_metrics_reset_patch(started_at=None, last_activity=None),
            })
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
        if force:
            try:
                sig = inspect.signature(self.tunnel.start)
                accepts_force = "force" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
            except (TypeError, ValueError):
                accepts_force = False
            if accepts_force:
                await self.tunnel.start(name, force=True)
                return
        await self.tunnel.start(name)

    async def _reconnect_tunnel(self, name: str) -> bool:
        """Retry tunnel reconnection with backoff and verify server health before resuming."""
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

        auto_stop_enabled = bool(self.store.get("settings", "idle_auto_stop_enabled", default=False))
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
