"""In-Colab runtime hardware and software environment inspection."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from localcolab.errors import BuildFailureError
from localcolab.models import CommandResult, CommandRunner
from localcolab.protocol import RuntimeEnvironmentInfo

_COMPUTE_CAP_RE = re.compile(r"^(\d+)\.(\d+)$")
_NVCC_RELEASE_RE = re.compile(r"release\s+([0-9]+\.[0-9]+)")
_NVIDIA_SMI_CUDA_RE = re.compile(r"CUDA Version:\s*([0-9]+\.[0-9]+)")
_LDD_VERSION_RE = re.compile(r"([0-9]+\.[0-9]+(?:\.[0-9]+)?)\s*$")


class AgentSubprocessRunner:
    """Subprocess runner for in-Colab Agent commands (never uses ``shell=True``)."""

    def run(
        self,
        args: Sequence[str],
        *,
        input_text: str | None = None,
        timeout: float | None = None,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        cmd = list(args)
        completed = subprocess.run(
            cmd,
            shell=False,
            input=input_text,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=dict(env) if env is not None else None,
            check=False,
        )
        return CommandResult(
            args=tuple(cmd),
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )


def parse_compute_cap_to_cuda_arch(compute_cap: str) -> str:
    """Convert an NVIDIA compute capability like ``'7.5'`` to CUDA arch ``'75'``."""
    stripped = compute_cap.strip()
    match = _COMPUTE_CAP_RE.fullmatch(stripped)
    if match is None:
        raise BuildFailureError(
            summary=f"Invalid GPU compute capability '{compute_cap}'.",
            cause="Expected '<major>.<minor>' numeric format such as '7.5' or '8.9'.",
            suggested_fix="Verify GPU detection with `nvidia-smi` inside the Colab runtime.",
            runtime_may_be_active=True,
        )
    major, minor = match.groups()
    return f"{major}{minor}"


def _run_optional(
    runner: CommandRunner,
    args: Sequence[str],
    *,
    timeout: float = 15.0,
) -> CommandResult | None:
    try:
        return runner.run(args, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None


def _detect_cuda_version(runner: CommandRunner) -> str:
    nvcc_res = _run_optional(runner, ["nvcc", "--version"])
    if nvcc_res is not None and nvcc_res.returncode == 0:
        combined = f"{nvcc_res.stdout}\n{nvcc_res.stderr}"
        match = _NVCC_RELEASE_RE.search(combined)
        if match is not None:
            return match.group(1)

    smi_res = _run_optional(runner, ["nvidia-smi"])
    if smi_res is not None and smi_res.returncode == 0:
        combined = f"{smi_res.stdout}\n{smi_res.stderr}"
        match = _NVIDIA_SMI_CUDA_RE.search(combined)
        if match is not None:
            return match.group(1)

    raise BuildFailureError(
        summary="Failed to detect CUDA version inside the Colab runtime.",
        cause="Neither `nvcc --version` nor `nvidia-smi` reported a parseable CUDA version.",
        suggested_fix="Ensure the Colab runtime has a GPU and CUDA toolkit installed.",
        runtime_may_be_active=True,
    )


def _first_nonempty_line(text: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def _detect_glibc_version(runner: CommandRunner) -> str | None:
    libc_name, libc_ver = platform.libc_ver()
    if libc_name.lower() == "glibc" and libc_ver:
        return libc_ver

    ldd_res = _run_optional(runner, ["ldd", "--version"])
    if ldd_res is not None and ldd_res.returncode == 0:
        first_line = _first_nonempty_line(ldd_res.stdout)
        if first_line is not None:
            match = _LDD_VERSION_RE.search(first_line)
            if match is not None:
                return match.group(1)
    return None


def _parse_meminfo_mib(meminfo_path: Path) -> tuple[int, int]:
    if not meminfo_path.is_file():
        return (0, 0)
    try:
        text = meminfo_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return (0, 0)

    values_kb: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.strip().split()
        if not parts:
            continue
        try:
            values_kb[key.strip()] = int(parts[0])
        except ValueError:
            continue

    total_kb = values_kb.get("MemTotal", 0)
    avail_kb = values_kb.get("MemAvailable", values_kb.get("MemFree", 0))
    return (total_kb // 1024, avail_kb // 1024)


def inspect_runtime(
    *,
    runner: CommandRunner | None = None,
    disk_path: Path = Path("/content"),
    meminfo_path: Path = Path("/proc/meminfo"),
) -> RuntimeEnvironmentInfo:
    """Inspect GPU, CUDA, toolchain, CPU, RAM, and disk inside the Colab runtime."""
    active_runner: CommandRunner = runner if runner is not None else AgentSubprocessRunner()

    query_cmd = [
        "nvidia-smi",
        "--query-gpu=name,compute_cap,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        smi_query = active_runner.run(query_cmd, timeout=20.0)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise BuildFailureError(
            summary="Failed to execute `nvidia-smi` to inspect the Colab GPU.",
            cause=str(exc),
            suggested_fix="Verify that the Colab runtime is attached to a GPU accelerator.",
            runtime_may_be_active=True,
        ) from exc

    if smi_query.returncode != 0:
        raise BuildFailureError(
            summary="Failed to query NVIDIA GPU metadata via `nvidia-smi`.",
            cause=smi_query.stderr.strip() or smi_query.stdout.strip() or "Non-zero exit code.",
            suggested_fix="Verify that the Colab runtime is attached to a GPU accelerator.",
            runtime_may_be_active=True,
        )

    gpu_line = _first_nonempty_line(smi_query.stdout)
    if gpu_line is None:
        raise BuildFailureError(
            summary="`nvidia-smi` returned no GPU rows.",
            cause="Empty stdout from `nvidia-smi --query-gpu=...`.",
            suggested_fix="Provision a Colab GPU runtime (e.g. T4, L4, A100, H100).",
            runtime_may_be_active=True,
        )

    fields = [part.strip() for part in gpu_line.split(",")]
    if len(fields) < 5:
        raise BuildFailureError(
            summary="Unexpected `nvidia-smi` CSV output format.",
            cause=f"Expected 5 comma-separated fields, got {len(fields)}: {gpu_line!r}",
            suggested_fix="Inspect `nvidia-smi` output inside the Colab runtime.",
            runtime_may_be_active=True,
        )

    gpu_name, compute_cap, vram_total_raw, vram_free_raw, driver_version = fields[:5]
    cuda_arch = parse_compute_cap_to_cuda_arch(compute_cap)

    try:
        vram_total_mib = int(float(vram_total_raw))
        vram_free_mib = int(float(vram_free_raw))
    except ValueError as exc:
        raise BuildFailureError(
            summary="Failed to parse GPU VRAM values from `nvidia-smi`.",
            cause=f"memory.total={vram_total_raw!r}, memory.free={vram_free_raw!r}",
            suggested_fix="Inspect `nvidia-smi` output inside the Colab runtime.",
            runtime_may_be_active=True,
        ) from exc

    cuda_version = _detect_cuda_version(active_runner)

    gpp_res = _run_optional(active_runner, ["g++", "--version"])
    compiler_version = (
        _first_nonempty_line(gpp_res.stdout)
        if gpp_res is not None and gpp_res.returncode == 0
        else None
    )

    cmake_res = _run_optional(active_runner, ["cmake", "--version"])
    cmake_version = (
        _first_nonempty_line(cmake_res.stdout)
        if cmake_res is not None and cmake_res.returncode == 0
        else None
    )

    glibc_version = _detect_glibc_version(active_runner)
    cpu_count = max(1, os.cpu_count() or 1)
    ram_total_mib, ram_available_mib = _parse_meminfo_mib(meminfo_path)

    effective_disk_path = disk_path if disk_path.exists() else Path("/")
    usage = shutil.disk_usage(effective_disk_path)
    disk_total_mib = usage.total // (1024 * 1024)
    disk_free_mib = usage.free // (1024 * 1024)

    os_info = f"{platform.system()} {platform.release()} ({platform.machine()})"

    return RuntimeEnvironmentInfo(
        gpu_name=gpu_name,
        gpu_compute_capability=compute_cap,
        cuda_arch=cuda_arch,
        vram_total_mib=vram_total_mib,
        vram_free_mib=vram_free_mib,
        driver_version=driver_version,
        cuda_version=cuda_version,
        compiler_version=compiler_version,
        cmake_version=cmake_version,
        os_info=os_info,
        glibc_version=glibc_version,
        cpu_count=cpu_count,
        ram_total_mib=ram_total_mib,
        ram_available_mib=ram_available_mib,
        disk_total_mib=disk_total_mib,
        disk_free_mib=disk_free_mib,
    )
