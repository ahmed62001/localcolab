"""Explicit self-update support for LocalColab (`localcolab update`)."""

from __future__ import annotations

import shutil
import subprocess
import sys
import sysconfig
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Any, TextIO

from localcolab import __version__
from localcolab.errors import ErrorCategory, LocalColabError

REPO_GIT_URL = "git+https://github.com/ahmed62001/localcolab.git"


class InstallMethod(StrEnum):
    """Detected LocalColab installation method."""

    UV_TOOL = "uv_tool"
    PIPX = "pipx"
    PIP_VENV = "pip_venv"
    PIP_SYSTEM = "pip_system"
    UNKNOWN = "unknown"


def _has_marker_in_ancestors(path: Path, filename: str, *, max_depth: int = 3) -> bool:
    current = path
    for _ in range(max_depth + 1):
        if (current / filename).is_file():
            return True
        if current.parent == current:
            break
        current = current.parent
    return False


def detect_install_method(
    *,
    executable: str | Path | None = None,
    prefix: str | Path | None = None,
    base_prefix: str | Path | None = None,
    which_localcolab: str | None = None,
    stdlib_dir: Path | None = None,
) -> InstallMethod:
    """Detect how LocalColab was installed from interpreter/executable paths."""
    exe_str = str(executable if executable is not None else sys.executable)
    exe_path = Path(exe_str)
    prefix_path = Path(str(prefix if prefix is not None else sys.prefix))
    base_prefix_path = Path(str(base_prefix if base_prefix is not None else sys.base_prefix))
    bin_path = Path(which_localcolab) if which_localcolab else None

    candidates = [exe_path.as_posix().lower(), prefix_path.as_posix().lower()]
    if bin_path is not None:
        candidates.append(bin_path.as_posix().lower())

    if any("/uv/tools/" in c or "/.local/share/uv/tools/" in c for c in candidates) or (
        _has_marker_in_ancestors(prefix_path, "uv-receipt.toml")
    ):
        return InstallMethod.UV_TOOL

    if any("/pipx/venvs/" in c or "/.local/pipx/venvs/" in c for c in candidates) or (
        _has_marker_in_ancestors(prefix_path, "pipx_metadata.json")
    ):
        return InstallMethod.PIPX

    if prefix_path != base_prefix_path:
        return InstallMethod.PIP_VENV

    resolved_stdlib = (
        stdlib_dir if stdlib_dir is not None else Path(sysconfig.get_path("stdlib") or "")
    )
    if (resolved_stdlib / "EXTERNALLY-MANAGED").is_file() or exe_path.as_posix().startswith(
        ("/usr/", "/bin/")
    ):
        return InstallMethod.PIP_SYSTEM

    return InstallMethod.UNKNOWN


def run_update(
    *,
    method: InstallMethod | None = None,
    executable: str | None = None,
    subprocess_run: Callable[..., Any] = subprocess.run,
    which_fn: Callable[[str], str | None] = shutil.which,
    out: TextIO | None = None,
) -> int:
    """Update LocalColab via uv/pipx or print exact manual instructions for pip/unknown."""
    stream = out if out is not None else sys.stdout
    detected = (
        method
        if method is not None
        else detect_install_method(
            executable=executable,
            which_localcolab=which_fn("localcolab"),
        )
    )
    exe_str = executable or sys.executable

    def _emit(text: str) -> None:
        stream.write(text + "\n")
        stream.flush()

    if detected == InstallMethod.UV_TOOL:
        uv_bin = which_fn("uv")
        if not uv_bin:
            raise LocalColabError(
                category=ErrorCategory.INTERNAL_ERROR,
                summary="Detected `uv tool` install, but `uv` executable was not found on PATH.",
                suggested_fix=(
                    f"Install `uv` or run `uv tool install --force --python >=3.12 {REPO_GIT_URL}`."
                ),
            )
        cmd = [uv_bin, "tool", "install", "--force", "--python", ">=3.12", REPO_GIT_URL]
        _emit(f"Detected install method: uv tool (current: {__version__})")
        _emit(f"Running: {' '.join(cmd)}")
        result = subprocess_run(cmd, shell=False, check=False)
        if result.returncode != 0:
            raise LocalColabError(
                category=ErrorCategory.INTERNAL_ERROR,
                summary=f"`uv tool install` failed with exit code {result.returncode}.",
                suggested_fix=f"Retry manually: {' '.join(cmd)}",
            )
        _print_new_version(which_fn=which_fn, subprocess_run=subprocess_run, emit=_emit)
        return 0

    if detected == InstallMethod.PIPX:
        pipx_bin = which_fn("pipx")
        if not pipx_bin:
            raise LocalColabError(
                category=ErrorCategory.INTERNAL_ERROR,
                summary="Detected `pipx` install, but `pipx` executable was not found on PATH.",
                suggested_fix=f"Run `pipx install --force {REPO_GIT_URL}` manually.",
            )
        cmd = [pipx_bin, "install", "--force", REPO_GIT_URL]
        _emit(f"Detected install method: pipx (current: {__version__})")
        _emit(f"Running: {' '.join(cmd)}")
        result = subprocess_run(cmd, shell=False, check=False)
        if result.returncode != 0:
            raise LocalColabError(
                category=ErrorCategory.INTERNAL_ERROR,
                summary=f"`pipx install` failed with exit code {result.returncode}.",
                suggested_fix=f"Retry manually: {' '.join(cmd)}",
            )
        _print_new_version(which_fn=which_fn, subprocess_run=subprocess_run, emit=_emit)
        return 0

    if detected == InstallMethod.PIP_VENV:
        _emit(f"Detected install method: virtual environment ({exe_str})")
        _emit("No automatic changes made. Update inside this virtualenv with:")
        _emit(f"  {exe_str} -m pip install --upgrade --force-reinstall {REPO_GIT_URL}")
        return 0

    if detected == InstallMethod.PIP_SYSTEM:
        _emit(f"Detected install method: system Python ({exe_str})")
        _emit("No automatic changes made.")
        _emit(
            "Warning (PEP 668): System Python on Debian/Kali is externally managed. "
            "Use `uv` or `pipx` instead of modifying system Python packages."
        )
        _emit("Install or update LocalColab in an isolated tool environment using `uv` or `pipx`:")
        _emit(f"  uv tool install --force --python '>=3.12' {REPO_GIT_URL}")
        _emit(f"  pipx install --force {REPO_GIT_URL}")
        return 0

    _emit(f"Install method could not be determined automatically ({exe_str}).")
    _emit("No automatic changes made. Choose the command matching how you installed LocalColab:")
    _emit(f"  uv tool:  uv tool install --force --python '>=3.12' {REPO_GIT_URL}")
    _emit(f"  pipx:     pipx install --force {REPO_GIT_URL}")
    _emit(f"  venv pip: {exe_str} -m pip install --upgrade --force-reinstall {REPO_GIT_URL}")
    _emit(
        "Note (PEP 668): On Debian/Kali system Python, prefer `uv` or `pipx` rather than "
        "system `pip`."
    )
    return 0


def _print_new_version(
    *,
    which_fn: Callable[[str], str | None],
    subprocess_run: Callable[..., Any],
    emit: Callable[[str], None],
) -> None:
    lc_bin = which_fn("localcolab") or "localcolab"
    try:
        ver_res = subprocess_run(
            [lc_bin, "--version"],
            shell=False,
            capture_output=True,
            text=True,
            check=False,
        )
        ver_text = (ver_res.stdout or "").strip() or (ver_res.stderr or "").strip()
        if ver_res.returncode == 0 and ver_text:
            emit(f"Updated version: {ver_text}")
            return
    except OSError:
        pass
    emit("Update completed. Run `localcolab --version` in a new shell to verify.")
