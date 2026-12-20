from __future__ import annotations

import asyncio
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable

from app.config import settings
from app.core.security import redact

LineCallback = Callable[[str], Awaitable[None]]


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

    def available(self) -> bool:
        return shutil.which(self.binary) is not None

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

