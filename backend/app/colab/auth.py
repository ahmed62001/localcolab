from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path
from typing import Any

from app.colab.cli import CLIVersionError, ColabCLI, SUPPORTED_CLI_RANGE
from app.colab.keyring_backend import PersistentFileKeyring, TokenStorageError, check_token_storage_writable
from app.colab.public_api import inspect_colaboratory_scope
from app.core.events import EventBus
from app.core.security import redact, validate_google_auth_url
from app.core.state import StateStore

_URL_RE = re.compile(r"https://[^\s<>]+", re.IGNORECASE)
_CODE_PROMPT_RE = re.compile(r"(?i)(authorization code|verification code|paste.*code|enter.*code)")
_PASSWORD_PROMPT_RE = re.compile(r"(?i)(google )?password\s*[:?]?")


class AuthManager:
    """Browser-assisted official CLI OAuth flow; never handles passwords/cookies."""

    def __init__(self, cli: ColabCLI, store: StateStore, events: EventBus) -> None:
        self.cli, self.store, self.events = cli, store, events
        self.process: asyncio.subprocess.Process | None = None
        self.reader_task: asyncio.Task | None = None
        self._lock = asyncio.Lock()
        self.auth_url: str | None = None
        self.awaiting_code = False

    def _cli_version_status(self, *, refresh: bool = False) -> dict[str, Any]:
        fn = getattr(self.cli, "version_status", None)
        if not callable(fn):
            return {
                "installed_version": None,
                "supported_range": SUPPORTED_CLI_RANGE,
                "supported": True,
                "is_v1_or_newer": False,
                "migration_required": False,
                "migration_enabled": False,
                "error": None,
                "migration_steps": [],
            }
        allow_v1 = bool(self.store.get("settings", "cli_v1_migration_enabled", default=False))
        return fn(allow_v1_migration=allow_v1, refresh=refresh)

    async def status(self) -> dict[str, Any]:
        auth = self.store.get("auth", default={})
        writable, storage_error = check_token_storage_writable()
        ver = self._cli_version_status()
        v1_reauth_required = bool(ver["is_v1_or_newer"] and auth.get("cli_auth_major") != 1)
        authenticated = False if v1_reauth_required else bool(auth.get("authenticated"))
        status_label = auth.get("status", "signed_out")
        if ver["is_v1_or_newer"] and v1_reauth_required and status_label == "authenticated":
            status_label = "migration_required"
        return {
            "authenticated": authenticated,
            "status": status_label,
            "auth_url": self.auth_url,
            "awaiting_code": self.awaiting_code,
            "storage_writable": writable,
            "storage_error": storage_error,
            "error": auth.get("error"),
            "cli_version": ver["installed_version"],
            "cli_supported_range": ver["supported_range"],
            "cli_supported": ver["supported"],
            "cli_v1_detected": ver["is_v1_or_newer"],
            "cli_v1_migration_enabled": ver["migration_enabled"],
            "cli_v1_migration_required": ver["migration_required"],
            "cli_v1_reauth_required": v1_reauth_required,
            "cli_version_error": ver["error"],
            "cli_migration_steps": ver["migration_steps"],
            "has_colaboratory_scope": inspect_colaboratory_scope(),
        }

    async def start(self) -> dict[str, Any]:
        async with self._lock:
            writable, err = check_token_storage_writable()
            if not writable:
                self.store.update("auth", {"authenticated": False, "status": "error", "error": err})
                await self.events.publish({"type": "auth", "status": "error", "error": err, "message": err})
                raise RuntimeError(err)
            if self.process and self.process.returncode is None:
                return await self.status()
            if not self.cli.available():
                raise RuntimeError("Google Colab CLI is not installed in this container.")
            ensure_fn = getattr(self.cli, "ensure_supported_version", None)
            if callable(ensure_fn):
                allow_v1 = bool(self.store.get("settings", "cli_v1_migration_enabled", default=False))
                try:
                    ver = ensure_fn(allow_v1_migration=allow_v1)
                except CLIVersionError as exc:
                    msg = str(exc)
                    await self.events.publish({"type": "auth", "status": "error", "error": msg, "message": msg})
                    raise
                if ver.get("is_v1_or_newer"):
                    raise RuntimeError(
                        "google-colab-cli 1.0.0+ requires running 'colab init-gcp-project' (GCP quota project) "
                        "and 'colab auth' directly in your terminal. LocalColab never runs auth/init commands "
                        "silently or captures codes/tokens. After completing them, confirm 1.0.0 setup in Settings → Account."
                    )
            self.auth_url = None
            self.awaiting_code = False
            self.store.update("auth", {"authenticated": False, "status": "authenticating", "error": None})
            await self.events.publish({"type": "auth", "status": "authenticating",
                                       "message": "Starting the official Google Colab CLI sign-in flow."})
            self.process = await asyncio.create_subprocess_exec(
                *self.cli._argv("sessions"), stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                env=self.cli._env(),
            )
            self.reader_task = asyncio.create_task(self._read_auth_output(self.process))
            deadline = asyncio.get_running_loop().time() + 3.0
            while self.auth_url is None and self.process and self.process.returncode is None:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    break
                await asyncio.sleep(min(0.1, remaining))
            return await self.status()

    async def _read_auth_output(self, proc: asyncio.subprocess.Process) -> None:
        assert proc.stdout is not None
        last_line = ""
        try:
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                text = redact(line.decode("utf-8", errors="replace").rstrip())
                if text:
                    last_line = text
                if _PASSWORD_PROMPT_RE.search(text):
                    await self.events.publish({"type": "auth", "status": "blocked",
                                               "message": "The CLI requested a password. LocalColab blocked the prompt; never enter a Google password here."})
                    proc.kill()
                    break
                match = _URL_RE.search(text)
                validated_url = validate_google_auth_url(match.group(0)) if match else None
                if validated_url:
                    self.auth_url = validated_url
                    # The official CLI's input() prompt has no trailing newline, so
                    # readline() cannot observe the prompt until the code is sent.
                    # Showing the code field as soon as the URL arrives avoids that deadlock.
                    self.awaiting_code = True
                    await self.events.publish({"type": "auth", "status": "awaiting_code",
                                               "auth_url": self.auth_url,
                                               "message": "Open the Google authorization URL, approve access, then paste only the authorization code."})
                if _CODE_PROMPT_RE.search(text):
                    self.awaiting_code = True
                    await self.events.publish({"type": "auth", "status": "awaiting_code",
                                               "auth_url": self.auth_url,
                                               "message": "Paste the authorization code from Google's official page. Do not paste a password or cookies."})
                if text:
                    await self.events.publish({"type": "log", "level": "info", "message": text})
            code = await proc.wait()
            if code == 0:
                self.store.update("auth", {"authenticated": True, "status": "authenticated", "cli_auth_major": 0, "error": None})
                await self.events.publish({"type": "auth", "status": "authenticated",
                                           "message": "Google Colab CLI authentication completed."})
            else:
                low_line = last_line.lower()
                is_abort = code < 0 or any(
                    marker in low_line
                    for marker in ("eof when reading a line", "eoferror", "aborted", "cancelled")
                )
                if is_abort:
                    self.store.update("auth", {"authenticated": False, "status": "signed_out", "error": None})
                    await self.events.publish({
                        "type": "auth",
                        "status": "signed_out",
                        "message": "Sign-in was cancelled. Sign in to Google Colab from Settings when ready.",
                    })
                else:
                    err_msg = last_line or "Sign-in did not complete. Review the log and try again."
                    self.store.update("auth", {"authenticated": False, "status": "error", "error": err_msg})
                    await self.events.publish({"type": "auth", "status": "error",
                                               "error": err_msg,
                                               "message": err_msg})
        except asyncio.CancelledError:
            raise
        finally:
            self.awaiting_code = False
            self.auth_url = None

    async def submit_code(self, code: str) -> None:
        cleaned = (code or "").strip()
        if not cleaned or len(cleaned) > 4096 or any(ord(ch) < 32 for ch in cleaned):
            raise ValueError("Enter the authorization code shown by Google's official sign-in page.")
        async with self._lock:
            if not self.process or self.process.returncode is not None or not self.process.stdin:
                raise RuntimeError("There is no active sign-in prompt. Start authentication again.")
            if not self.awaiting_code:
                raise RuntimeError("The CLI has not requested an authorization code yet.")
            self.process.stdin.write(cleaned.encode("utf-8") + b"\n")
            await self.process.stdin.drain()
            self.awaiting_code = False
        await self.events.publish({"type": "auth", "status": "verifying",
                                   "message": "Verifying the authorization code through the official CLI."})

    async def _stop_auth_process(self) -> None:
        task = self.reader_task
        self.reader_task = None
        if task and not task.done():
            task.cancel()
        if self.process and self.process.returncode is None:
            self.process.terminate()
            try:
                await asyncio.wait_for(self.process.wait(), timeout=3)
            except asyncio.TimeoutError:
                self.process.kill()
                await self.process.wait()
        if task and not task.done():
            try:
                await task
            except asyncio.CancelledError:
                pass
        elif task and task.cancelled():
            pass

    async def cancel(self) -> None:
        async with self._lock:
            was_authenticated = self.store.get("auth", "authenticated", default=False)
            await self._stop_auth_process()
            # Only mark signed out if we were already tracking an active session;
            # if the user was already fully authenticated outside this flow, keep them authenticated.
            if was_authenticated:
                # Preserve authenticated status; just clean up the process.
                pass
            else:
                self.store.update("auth", {"authenticated": False, "status": "signed_out", "error": None})
            self.auth_url = None
            self.awaiting_code = False
        await self.events.publish({"type": "auth", "status": "signed_out" if not was_authenticated else "authenticated", "message": "Sign-in cancelled."})

    async def set_v1_migration(self, *, enabled: bool, confirm_authenticated: bool = False) -> dict[str, Any]:
        async with self._lock:
            ver = self._cli_version_status(refresh=True)
            if enabled:
                if not ver["is_v1_or_newer"]:
                    raise RuntimeError(
                        f"google-colab-cli 1.0.0+ is not detected (installed: {ver['installed_version'] or 'unknown'}). "
                        f"Keep using the supported {SUPPORTED_CLI_RANGE} flow."
                    )
                self.store.update("settings", {"cli_v1_migration_enabled": True})
                if confirm_authenticated:
                    self.store.update("auth", {
                        "authenticated": True,
                        "status": "authenticated",
                        "cli_auth_major": 1,
                        "error": None,
                    })
                    await self.events.publish({
                        "type": "auth",
                        "status": "authenticated",
                        "message": "google-colab-cli 1.0.0 migration mode confirmed after manual 'colab init-gcp-project' and 'colab auth' setup.",
                    })
                else:
                    if self.store.get("auth", "cli_auth_major") != 1:
                        self.store.update("auth", {
                            "authenticated": False,
                            "status": "migration_required",
                            "error": None,
                        })
                    await self.events.publish({
                        "type": "log",
                        "level": "info",
                        "message": "Enabled google-colab-cli 1.0.0 migration mode. Run 'colab init-gcp-project' and 'colab auth' in your terminal, then confirm.",
                    })
            else:
                self.store.update("settings", {"cli_v1_migration_enabled": False})
                if self.store.get("auth", "cli_auth_major") == 1:
                    self.store.update("auth", {
                        "authenticated": False,
                        "status": "signed_out",
                        "cli_auth_major": None,
                        "error": None,
                    })
                await self.events.publish({
                    "type": "auth",
                    "status": "signed_out",
                    "message": "Disabled google-colab-cli 1.0.0 migration mode.",
                })
            return await self.status()

    async def signout(self) -> None:
        async with self._lock:
            await self._stop_auth_process()
            keyring_dir = Path(os.environ.get("HOME", "/home/localcolab")) / ".config" / "localcolab"
            keyring_path = keyring_dir / "keyring.json"
            if keyring_path.exists():
                try:
                    keyring = PersistentFileKeyring()
                    if keyring.path.exists():
                        keyring.path.unlink()
                except TokenStorageError as exc:
                    raise RuntimeError(str(exc)) from exc
                except OSError as exc:
                    raise RuntimeError(f"token storage is not writable: {keyring_dir}") from exc
            self.store.update("auth", {
                "authenticated": False,
                "status": "signed_out",
                "email": None,
                "cli_auth_major": None,
                "error": None,
            })
            self.auth_url = None
            self.awaiting_code = False
            is_v1 = bool(self._cli_version_status()["is_v1_or_newer"])
        await self.events.publish({"type": "auth", "status": "signed_out", "message": "Signed out of Google Colab."})
        if is_v1:
            await self.events.publish({
                "type": "log",
                "level": "info",
                "message": "Under google-colab-cli 1.0.0+, run 'colab logout', 'colab init-gcp-project' (if changing GCP project), and 'colab auth' in your terminal when switching accounts.",
            })
