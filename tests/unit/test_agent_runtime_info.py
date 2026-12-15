"""Unit tests for `localcolab.agent.runtime_info`."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from localcolab.agent.runtime_info import (
    AgentSubprocessRunner,
    inspect_runtime,
    parse_compute_cap_to_cuda_arch,
)
from localcolab.errors import BuildFailureError
from localcolab.models import CommandResult


class FakeRunner:
    """Deterministic fake `CommandRunner` keyed by command prefix."""

    def __init__(self, responses: dict[tuple[str, ...], CommandResult | Exception]) -> None:
        self._responses = responses
        self.calls: list[tuple[str, ...]] = []

    def run(
        self,
        args: Sequence[str],
        *,
        input_text: str | None = None,
        timeout: float | None = None,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        cmd = tuple(args)
        self.calls.append(cmd)
        for prefix, outcome in self._responses.items():
            if cmd[: len(prefix)] == prefix:
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome
        return CommandResult(args=cmd, returncode=1, stdout="", stderr="unmatched command")


@pytest.mark.parametrize(
    ("compute_cap", "expected"),
    [
        ("7.5", "75"),
        ("8.9", "89"),
        ("8.0", "80"),
        ("9.0", "90"),
        (" 8.6 ", "86"),
    ],
)
def test_parse_compute_cap_to_cuda_arch_valid(compute_cap: str, expected: str) -> None:
    assert parse_compute_cap_to_cuda_arch(compute_cap) == expected


@pytest.mark.parametrize("bad_value", ["", "7", "7.5.1", "abc", "-7.5", "7.x"])
def test_parse_compute_cap_to_cuda_arch_invalid(bad_value: str) -> None:
    with pytest.raises(BuildFailureError):
        parse_compute_cap_to_cuda_arch(bad_value)


def test_agent_subprocess_runner_executes_without_shell() -> None:
    runner = AgentSubprocessRunner()
    res = runner.run(
        [sys.executable, "-c", "import os, sys; print(sys.stdin.read().strip(), os.environ['K'])"],
        input_text="hello\n",
        timeout=10.0,
        env={"K": "world"},
    )
    assert res.returncode == 0
    assert res.stdout.strip() == "hello world"
    assert res.stderr == ""


def test_inspect_runtime_happy_path(tmp_path: Path) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:       16384000 kB\nMemFree:         2048000 kB\nMemAvailable:   12288000 kB\n",
        encoding="utf-8",
    )
    disk_dir = tmp_path / "content"
    disk_dir.mkdir()

    runner = FakeRunner(
        {
            (
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.total,memory.free,driver_version",
            ): (
                CommandResult(
                    args=("nvidia-smi",),
                    returncode=0,
                    stdout="Tesla T4, 7.5, 15360, 15101, 550.54.15\n",
                    stderr="",
                )
            ),
            ("nvcc", "--version"): CommandResult(
                args=("nvcc", "--version"),
                returncode=0,
                stdout="Cuda compilation tools, release 12.4, V12.4.131\n",
                stderr="",
            ),
            ("g++", "--version"): CommandResult(
                args=("g++", "--version"),
                returncode=0,
                stdout="g++ (Ubuntu 11.4.0-1ubuntu1~22.04) 11.4.0\nCopyright...\n",
                stderr="",
            ),
            ("cmake", "--version"): CommandResult(
                args=("cmake", "--version"),
                returncode=0,
                stdout="cmake version 3.31.2\nCMake suite...\n",
                stderr="",
            ),
        }
    )

    info = inspect_runtime(runner=runner, disk_path=disk_dir, meminfo_path=meminfo)
    assert info.gpu_name == "Tesla T4"
    assert info.gpu_compute_capability == "7.5"
    assert info.cuda_arch == "75"
    assert info.vram_total_mib == 15360
    assert info.vram_free_mib == 15101
    assert info.driver_version == "550.54.15"
    assert info.cuda_version == "12.4"
    assert info.compiler_version == "g++ (Ubuntu 11.4.0-1ubuntu1~22.04) 11.4.0"
    assert info.cmake_version == "cmake version 3.31.2"
    assert info.ram_total_mib == 16384000 // 1024
    assert info.ram_available_mib == 12288000 // 1024
    assert info.disk_total_mib > 0
    assert info.cpu_count >= 1


def test_inspect_runtime_falls_back_to_nvidia_smi_cuda_and_root_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("localcolab.agent.runtime_info.platform.libc_ver", lambda: ("", ""))
    runner = FakeRunner(
        {
            (
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.total,memory.free,driver_version",
            ): (
                CommandResult(
                    args=("nvidia-smi",),
                    returncode=0,
                    stdout="NVIDIA L4, 8.9, 23034, 22800, 550.90.07\n",
                    stderr="",
                )
            ),
            ("nvcc", "--version"): FileNotFoundError("nvcc not found"),
            ("nvidia-smi",): CommandResult(
                args=("nvidia-smi",),
                returncode=0,
                stdout=(
                    "| NVIDIA-SMI 550.90.07   Driver Version: 550.90.07   CUDA Version: 12.2 |\n"
                ),
                stderr="",
            ),
            ("g++", "--version"): FileNotFoundError("g++ missing"),
            ("cmake", "--version"): FileNotFoundError("cmake missing"),
            ("ldd", "--version"): CommandResult(
                args=("ldd", "--version"),
                returncode=0,
                stdout="ldd (Ubuntu GLIBC 2.35-0ubuntu3.8) 2.35\n",
                stderr="",
            ),
        }
    )

    info = inspect_runtime(
        runner=runner,
        disk_path=tmp_path / "does_not_exist",
        meminfo_path=tmp_path / "missing_meminfo",
    )
    assert info.gpu_name == "NVIDIA L4"
    assert info.cuda_arch == "89"
    assert info.cuda_version == "12.2"
    assert info.compiler_version is None
    assert info.cmake_version is None
    assert info.glibc_version == "2.35"
    assert info.ram_total_mib == 0
    assert info.disk_total_mib > 0


def test_inspect_runtime_raises_on_nvidia_smi_failure() -> None:
    runner = FakeRunner(
        {
            ("nvidia-smi",): CommandResult(
                args=("nvidia-smi",),
                returncode=1,
                stdout="",
                stderr="NVIDIA-SMI has failed because it couldn't communicate with the driver.",
            )
        }
    )
    with pytest.raises(BuildFailureError) as exc_info:
        inspect_runtime(runner=runner)
    assert "nvidia-smi" in exc_info.value.summary


def test_inspect_runtime_raises_when_cuda_version_undetectable() -> None:
    runner = FakeRunner(
        {
            (
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.total,memory.free,driver_version",
            ): (
                CommandResult(
                    args=("nvidia-smi",),
                    returncode=0,
                    stdout="Tesla T4, 7.5, 15360, 15000, 550.54.15\n",
                    stderr="",
                )
            ),
            ("nvcc", "--version"): CommandResult(
                args=("nvcc", "--version"), returncode=1, stdout="", stderr="not found"
            ),
            ("nvidia-smi",): CommandResult(
                args=("nvidia-smi",), returncode=0, stdout="no cuda header here", stderr=""
            ),
        }
    )
    with pytest.raises(BuildFailureError) as exc_info:
        inspect_runtime(runner=runner)
    assert "CUDA version" in exc_info.value.summary
