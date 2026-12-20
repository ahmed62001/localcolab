from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import secrets
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.agent.runner import AgentOutputParser, AgentScriptBuilder
from app.colab.auth import AuthManager
from app.colab.cli import ColabCLI, CommandResult
from app.colab.keyring_backend import check_token_storage_writable
from app.config import settings
from app.core.events import EventBus
from app.core.history import HistoryStore, extract_quantization
from app.core.state import StateStore, utc_now
from app.services.build_manager import BuildManager, PINNED_RELEASES, cache_paths_for_arch, resolve_local_cache
from app.tunnel.ssh import SSHTunnel


GPU_FALLBACKS = ("T4", "L4")  # default attempts only; G4/A100/H100 require explicit setting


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
            p["build"] = clamped if clamped is not None else max(p["build"], 50)
        elif phase in {"selecting_quant", "downloading_model"}:
            p["provision"] = 100
            p["build"] = 100
            p["model"] = clamped if clamped is not None else max(p["model"], 50)
        elif phase in {"starting_server", "saving_build"}:
            p["provision"] = 100
            p["build"] = 100
            p["model"] = 100
        elif phase == "connecting_tunnel":
            p["provision"] = 100
            p["build"] = 100
            p["model"] = 100
            p["tunnel"] = clamped if clamped is not None else max(p["tunnel"], 50)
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
                "saving_build", "connecting_tunnel", "running",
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
                    "filename": result.get("filename") or self.store.get("session", "filename"),
                })
                await self.events.publish({"type": "metrics", **result})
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
        if session.get("status") in {"running", "provisioning", "bootstrapping", "building", "downloading_model", "connecting_tunnel"}:
            raise SessionError("A model session is already active. Stop or restart it before starting another.")
        if session.get("status") in {"stale", "error"} and session.get("session_name"):
            raise SessionError("A saved Colab session still needs cleanup. Stop it or use Quick restart first.")
        self.store.replace_session({"repo_id": repo_id, "filename": filename})
        self._active_task = asyncio.create_task(self._start_workflow(repo_id, filename))
        return {"accepted": True, "message": "Session startup queued."}

    async def start(self, repo_id: str, filename: str) -> dict[str, Any]:
        async with self._lock:
            return await self._start_locked(repo_id, filename)

    async def _start_workflow(self, repo_id: str, filename: str) -> None:
        session_name: str | None = None
        history_id: str | None = None
        if self.history is not None:
            entry = self.history.add({
                "repo_id": repo_id,
                "filename": filename,
                "quantization": extract_quantization(filename),
                "gpu_selection": str(self.store.get("settings", "gpu_selection", default="AUTO") or "AUTO"),
                "context_size": str(self.store.get("settings", "context_size", default="AUTO") or "AUTO"),
                "parallel_requests": str(self.store.get("settings", "parallel_requests", default="AUTO") or "AUTO"),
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
            cache_valid = False
            expected_cache_sha256 = ""
            cached_arch = ""
            cache_archive_path = settings.build_cache
            target_arch = PINNED_RELEASES[gpu]["arch"] if gpu in PINNED_RELEASES else None
            resolved_cache = resolve_local_cache(target_arch)
            if resolved_cache is not None:
                cache_archive_path, expected_cache_sha256, cached_arch = resolved_cache
                cache_valid = True
            elif settings.build_cache.exists():
                if _verify_build_cache_integrity():
                    cache_valid = True
                    expected_cache_sha256 = _build_cache_checksum_path().read_text("ascii").strip().split()[0].lower()
                    cached_arch = str(_read_build_cache_metadata().get("gpu_arch") or "")
                else:
                    await self.events.publish({
                        "type": "log",
                        "level": "warning",
                        "message": "Local llama.cpp build cache failed integrity verification and will be rebuilt.",
                    })
            script = AgentScriptBuilder().build(
                repo_id, filename,
                bool(self.store.get("settings", "upload_build_to_drive", default=False)),
                cached_archive_sha256=expected_cache_sha256 if cache_valid else "",
                cached_arch=cached_arch if cache_valid else "",
                context_size=str(self.store.get("settings", "context_size", default="AUTO") or "AUTO"),
                parallel_requests=str(self.store.get("settings", "parallel_requests", default="AUTO") or "AUTO"),
            )
            if cache_valid:
                await self.emit("restoring_build", "Uploading the verified cached llama.cpp build to the Colab VM.", 15)
                upload = await self.cli.run("upload", "-s", session_name, str(cache_archive_path),
                                            "/content/llama-build-cache.tar.gz", timeout=600,
                                            on_line=self._cli_line)
                if not upload.ok:
                    raise SessionError("Could not restore the local llama.cpp build cache.")
            result = await self.cli.run("exec", "-s", session_name, "-f", str(script),
                                        timeout=7200, on_line=self._cli_line)
            if not result.ok:
                raise SessionError("The Colab Agent failed. Review the live logs for the failed step.")
            # The archive is built remotely and saved locally for future Colab sessions.
            await self.emit("saving_build", "Saving the llama.cpp build archive to the local cache volume.", 94)
            await self._save_build_cache(session_name, gpu)
            await self.emit("connecting_tunnel", "Opening the private SSH port forward to llama-server.", 96)
            await self.tunnel.start(session_name)
            now = utc_now()
            self.store.replace_session({
                "status": "running", "session_name": session_name, "gpu": gpu,
                "repo_id": repo_id, "filename": self.store.get("session", "filename") or filename, "started_at": now,
                "last_activity": now, "error": None, "progress": 100,
                "step_progress": {"provision": 100, "build": 100, "model": 100, "tunnel": 100},
                "message": "Model is ready. Connect with the local Base URL and API key.",
                "idle_warning": False,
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
            await self.emit("stopping", "Closing the SSH tunnel and Colab session.", 10)
            await self.tunnel.stop()
            if session_name:
                result = await self.cli.run("stop", "-s", session_name, timeout=180,
                                            on_line=self._cli_line)
                if not result.ok:
                    # Stop failed — keep a visible error/stale state; do NOT report idle.
                    err_text = ("Colab stop command returned an error; "
                                "the runtime may still be allocated. Use Quick restart or manual stop.")
                    self.store.replace_session({"status": "stale", "error": err_text,
                                                "message": "Colab session stop failed. The GPU runtime may still be active. "
                                                                "Quick restart is available.",
                                                "progress": 0})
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
            # If we reach here, either there was no session_name or stop succeeded
            if self._monitor_task:
                self._monitor_task.cancel()
                self._monitor_task = None
            if self.history is not None and self._current_history_id:
                self.history.update(self._current_history_id, {
                    "final_status": "stopped",
                    "ended_at": utc_now(),
                    "error": None,
                })
                self._current_history_id = None
            keep = {"status": "idle", "session_name": None, "gpu": None,
                    "repo_id": current.get("repo_id"), "filename": current.get("filename"),
                    "error": None, "progress": 0,
                    "step_progress": {"provision": 0, "build": 0, "model": 0, "tunnel": 0},
                    "message": "Session stopped. Local cache and sign-in were preserved.",
                    "idle_warning": False, "gpu_name": None, "vram_total_gb": None, "vram_free_gb": None}
            self.store.replace_session(keep)
            await self.events.publish({"type": "session", "status": "idle", "message": keep["message"]})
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
                        "stale",
                        "error",
                    }
                    or matches_current
                )
            )
            stopped_runtime = False
            if needs_stop:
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
                    raise SessionError(
                        f"Failed to stop Colab runtime '{session_name}'. "
                        "The record was kept so you do not orphan a running GPU. Stop it manually or retry."
                    )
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
                })
            return {"deleted": True, "entry_id": entry_id, "stopped_runtime": stopped_runtime}

    async def restart(self) -> dict[str, Any]:
        async with self._lock:
            current = self.store.get("session", default={})
            repo_id, filename = current.get("repo_id"), current.get("filename")
            if not repo_id or not filename:
                raise SessionError("There is no previous model selection to restart.")
            active = self._active_task
            if active and not active.done():
                raise SessionError("A session operation is already in progress.")
            await self.tunnel.stop()
            if current.get("session_name"):
                await self.cli.run("stop", "-s", current["session_name"], timeout=90)
            self.store.replace_session({"status": "idle", "session_name": None, "error": None})
            return await self._start_locked(repo_id, filename)

    def _ensure_monitor(self) -> None:
        if not self._monitor_task or self._monitor_task.done():
            self._monitor_task = asyncio.create_task(self._monitor())

    async def _monitor(self) -> None:
        status_script = AgentScriptBuilder.status_script()
        # Track warning state across ticks to publish only on transition.
        previous_warning: bool | None = None
        while self.store.get("session", "status") == "running":
            await asyncio.sleep(20)
            name = self.store.get("session", "session_name")
            if not name:
                return
            if not await self.tunnel.probe():
                await self.events.publish({"type": "tunnel", "status": "reconnecting",
                                           "message": "Private SSH tunnel was interrupted. Attempting to reconnect."})
                try:
                    await self.tunnel.start(name)
                except Exception:
                    self.store.replace_session({"status": "stale", "message": "The SSH tunnel could not be restored. Use Quick restart."})
                    await self.events.publish({"type": "session", "status": "stale",
                                               "message": "The private SSH tunnel could not be restored."})
                    return
            result = await self.cli.run("exec", "-s", name, "-f", str(status_script), timeout=45)
            if not result.ok:
                self.store.replace_session({"status": "stale", "message": "Colab connection lost. Use Quick restart to reconnect."})
                await self.events.publish({"type": "session", "status": "stale",
                                           "message": "Colab connection lost. Quick restart is available."})
                await self.tunnel.stop()
                return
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
            last_activity = self.store.get("session", "last_activity")
            try:
                dt = datetime.fromisoformat(last_activity) if last_activity else None
                idle_minutes = (datetime.now(timezone.utc) - dt).total_seconds() / 60 if dt else 0
            except (TypeError, ValueError):
                idle_minutes = 0
            warning = idle_minutes >= settings.idle_warning_minutes
            # Only publish on transition (False->True or True->False).
            if warning != previous_warning:
                previous_warning = warning
                self.store.replace_session({"idle_warning": warning})
                if warning:
                    await self.events.publish({"type": "idle_warning", "status": "warning",
                                               "message": "The model has been idle for a while. LocalColab will not stop it automatically."})
            else:
                # Still update the stored state even if no event published.
                self.store.replace_session({"idle_warning": warning})
