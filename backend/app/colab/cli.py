from __future__ import annotations

import asyncio
import importlib.metadata
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

from app.config import settings
from app.core.security import redact

LineCallback = Callable[[str], Awaitable[None]]

SUPPORTED_CLI_MIN_VERSION = (0, 8, 0)
SUPPORTED_CLI_MAX_EXCLUSIVE = (1, 0, 0)
SUPPORTED_CLI_RANGE = ">=0.8.0,<1.0.0"
CLI_V1_MIGRATION_STEPS: tuple[str, ...] = (
    "1. Create or select a GCP quota project and run 'colab init-gcp-project' (enables colaboratory.googleapis.com).",
    "2. Run 'colab auth' in your terminal to re-authenticate with Colab public-API scopes (0.8.x tokens do not carry over).",
    "3. Confirm completion below to enable 1.0.0 mode. LocalColab never runs auth/init commands silently or captures codes/tokens.",
)

_CLI_VERSION_RE = re.compile(r"\b(\d+\.\d+\.\d+(?:[A-Za-z0-9._-]*)?)")
_CLI_VERSION_TUPLE_RE = re.compile(r"\b(\d+)\.(\d+)\.(\d+)(?:[A-Za-z0-9._-]*)?")


class CLIVersionError(RuntimeError):
    """Raised when the installed google-colab-cli version is unsupported."""


def parse_cli_version(raw: str | None) -> tuple[int, int, int] | None:
    if not raw:
        return None
    match = _CLI_VERSION_TUPLE_RE.search(str(raw))
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


@dataclass
class CommandResult:
    returncode: int
    stdout: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0


class ColabCLI:
    """Thin process adapter. All CLI calls are argv-based, never shell strings."""

    def __init__(self, binary: str | None = None, config_path: Path | None = None) -> None:
        self.binary = binary or settings.cli_binary
        self.config_path = config_path or settings.colab_config
        self._version_checked = False
        self._cached_version: str | None = None

    def available(self) -> bool:
        return shutil.which(self.binary) is not None

    def clear_version_cache(self) -> None:
        self._version_checked = False
        self._cached_version = None

    def detect_version(self, *, refresh: bool = False) -> str | None:
        if not self.available():
            return None
        if not refresh and self._version_checked:
            return self._cached_version
        detected: str | None = None
        try:
            proc = subprocess.run(
                [self.binary, "version"],
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                env=self._env(),
                timeout=5,
            )
            if proc.returncode == 0:
                combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
                match = _CLI_VERSION_RE.search(combined)
                if match:
                    detected = match.group(1)
        except (OSError, subprocess.SubprocessError):
            detected = None
        if detected is None and self.binary == "colab":
            try:
                detected = importlib.metadata.version("google-colab-cli")
            except importlib.metadata.PackageNotFoundError:
                detected = None
        self._cached_version = detected
        self._version_checked = True
        return detected

    def version_status(self, *, allow_v1_migration: bool = False, refresh: bool = False) -> dict[str, Any]:
        if not self.available():
            return {
                "installed_version": None,
                "supported_range": SUPPORTED_CLI_RANGE,
                "supported": False,
                "is_v1_or_newer": False,
                "migration_required": False,
                "migration_enabled": False,
                "error": None,
                "migration_steps": [],
            }
        ver = self.detect_version(refresh=refresh)
        parsed = parse_cli_version(ver)
        if parsed is None:
            return {
                "installed_version": ver,
                "supported_range": SUPPORTED_CLI_RANGE,
                "supported": False,
                "is_v1_or_newer": False,
                "migration_required": False,
                "migration_enabled": False,
                "error": (
                    f"Could not determine google-colab-cli version. "
                    f"LocalColab supports {SUPPORTED_CLI_RANGE} (recommended: google-colab-cli==0.8.1)."
                ),
                "migration_steps": [],
            }
        if SUPPORTED_CLI_MIN_VERSION <= parsed < SUPPORTED_CLI_MAX_EXCLUSIVE:
            return {
                "installed_version": ver,
                "supported_range": SUPPORTED_CLI_RANGE,
                "supported": True,
                "is_v1_or_newer": False,
                "migration_required": False,
                "migration_enabled": False,
                "error": None,
                "migration_steps": [],
            }
        if parsed >= SUPPORTED_CLI_MAX_EXCLUSIVE:
            if allow_v1_migration:
                return {
                    "installed_version": ver,
                    "supported_range": SUPPORTED_CLI_RANGE,
                    "supported": False,
                    "is_v1_or_newer": True,
                    "migration_required": False,
                    "migration_enabled": True,
                    "error": None,
                    "migration_steps": list(CLI_V1_MIGRATION_STEPS),
                }
            return {
                "installed_version": ver,
                "supported_range": SUPPORTED_CLI_RANGE,
                "supported": False,
                "is_v1_or_newer": True,
                "migration_required": True,
                "migration_enabled": False,
                "error": (
                    f"Unsupported google-colab-cli version {ver}. LocalColab supports {SUPPORTED_CLI_RANGE} by default; "
                    f"1.0.0+ requires one-time 'colab init-gcp-project' (GCP quota project) and 'colab auth' "
                    f"re-authentication. Downgrade to google-colab-cli==0.8.1 or enable 1.0.0 migration mode explicitly "
                    f"in Settings → Account."
                ),
                "migration_steps": list(CLI_V1_MIGRATION_STEPS),
            }
        return {
            "installed_version": ver,
            "supported_range": SUPPORTED_CLI_RANGE,
            "supported": False,
            "is_v1_or_newer": False,
            "migration_required": False,
            "migration_enabled": False,
            "error": (
                f"Unsupported google-colab-cli version {ver}. "
                f"LocalColab requires {SUPPORTED_CLI_RANGE} (recommended: google-colab-cli==0.8.1)."
            ),
            "migration_steps": [],
        }

    def ensure_supported_version(self, *, allow_v1_migration: bool = False, refresh: bool = False) -> dict[str, Any]:
        status = self.version_status(allow_v1_migration=allow_v1_migration, refresh=refresh)
        if status["error"]:
            raise CLIVersionError(status["error"])
        return status

    def _argv(self, *args: str) -> list[str]:
        return [self.binary, "--config", str(self.config_path), *map(str, args)]

    def _env(self) -> dict[str, str]:
        env = os.environ.copy()
        env.setdefault("HOME", str(settings.home_dir))
        env.setdefault("PYTHONUNBUFFERED", "1")
        # The container is headless. The official CLI falls back to its remote
        # OAuth copy/paste flow when no interactive keyring backend is available.
        env["PYTHON_KEYRING_BACKEND"] = "app.colab.keyring_backend.PersistentFileKeyring"
        return env

    async def run(
        self, *args: str, timeout: float = 1800,
        on_line: LineCallback | None = None,
        stdin_text: str | None = None,
    ) -> CommandResult:
        proc = await asyncio.create_subprocess_exec(
            *self._argv(*args), stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            stdin=asyncio.subprocess.PIPE if stdin_text is not None else asyncio.subprocess.DEVNULL,
            env=self._env(),
        )
        output: list[str] = []

        async def read_output() -> None:
            assert proc.stdout is not None
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                safe = redact(line.decode("utf-8", errors="replace").rstrip("\r\n"))
                output.append(safe)
                if on_line:
                    await on_line(safe)

        reader = asyncio.create_task(read_output())
        try:
            if stdin_text is not None and proc.stdin:
                proc.stdin.write(stdin_text.encode("utf-8"))
                await proc.stdin.drain()
                proc.stdin.close()
            await asyncio.wait_for(proc.wait(), timeout=timeout)
            await reader
        except asyncio.TimeoutError:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            await reader
            output.append("Command timed out.")
            return CommandResult(124, "\n".join(output))
        except asyncio.CancelledError:
            if proc.returncode is None:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=3)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
            await reader
            raise
        return CommandResult(proc.returncode or 0, "\n".join(output))

