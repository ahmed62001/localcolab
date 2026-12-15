"""Unit tests for `localcolab.agent.build_llama`."""

from __future__ import annotations

import hashlib
import io
import os
import tarfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pytest

from localcolab.agent.build_llama import (
    assert_colab_build_environment,
    build_and_package_llama,
    build_cmake_flags,
    compute_file_sha256,
    is_colab_runtime,
    make_build_id,
    package_llama_build,
    parse_ldd_output,
    safe_extract_tar,
    verify_and_smoke_test_archive,
)
from localcolab.errors import BuildFailureError, CacheCorruptError
from localcolab.models import CommandResult
from localcolab.protocol import (
    PINNED_LLAMA_CPP_COMMIT,
    PINNED_LLAMA_CPP_REPO,
    PINNED_LLAMA_CPP_TAG,
    BuildProfile,
    RuntimeEnvironmentInfo,
)


def _sample_runtime_info() -> RuntimeEnvironmentInfo:
    return RuntimeEnvironmentInfo(
        gpu_name="Tesla T4",
        gpu_compute_capability="7.5",
        cuda_arch="75",
        vram_total_mib=15360,
        vram_free_mib=15000,
        driver_version="550.54.15",
        cuda_version="12.4",
        compiler_version="g++ 11.4.0",
        cmake_version="cmake version 3.31.2",
        os_info="Linux 6.1 (x86_64)",
        glibc_version="2.35",
        cpu_count=4,
        ram_total_mib=12800,
        ram_available_mib=10240,
        disk_total_mib=100000,
        disk_free_mib=80000,
    )


class ScriptedRunner:
    """Fake `CommandRunner` delegating to a handler callback and recording all commands."""

    def __init__(self, handler: Callable[[tuple[str, ...]], CommandResult]) -> None:
        self._handler = handler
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
        return self._handler(cmd)


def test_compute_file_sha256_streams_large_file(tmp_path: Path) -> None:
    payload = os.urandom(150_000)
    target = tmp_path / "blob.bin"
    target.write_bytes(payload)
    assert compute_file_sha256(target) == hashlib.sha256(payload).hexdigest()


def test_colab_environment_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delenv("COLAB_GPU", raising=False)
    monkeypatch.setattr("localcolab.agent.build_llama.Path.is_dir", lambda self: False)

    assert is_colab_runtime() is False
    with pytest.raises(BuildFailureError) as exc_info:
        assert_colab_build_environment()
    assert exc_info.value.runtime_may_be_active is False

    # Explicit test override passes
    assert_colab_build_environment(allow_non_colab_for_tests=True)

    # Env var marks Colab runtime
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-colab-20260101")
    assert is_colab_runtime() is True
    assert_colab_build_environment()


def test_build_cmake_flags_exact() -> None:
    info = _sample_runtime_info()
    flags = build_cmake_flags(info)
    assert flags == [
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_CUDA=ON",
        "-DGGML_NATIVE=OFF",
        "-DCMAKE_CUDA_ARCHITECTURES=75",
        "-DLLAMA_BUILD_COMMON=ON",
        "-DLLAMA_BUILD_TOOLS=ON",
        "-DLLAMA_BUILD_SERVER=ON",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_APP=OFF",
        "-DLLAMA_BUILD_UI=OFF",
        "-DLLAMA_USE_PREBUILT_UI=OFF",
        "-DCMAKE_INSTALL_RPATH=$ORIGIN",
        "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
    ]


def test_parse_ldd_output() -> None:
    output = """
        linux-vdso.so.1 (0x00007fff12340000)
        libllama.so => /content/build/bin/libllama.so (0x00007f0000001000)
        libcublas.so.12 => not found
        libcudart.so.12 => /usr/local/cuda/lib64/libcudart.so.12 (0x00007f0000002000)
        libcublas.so.12 => not found
    """
    all_libs, missing = parse_ldd_output(output)
    assert all_libs == [
        "linux-vdso.so.1",
        "libllama.so",
        "libcublas.so.12",
        "libcudart.so.12",
    ]
    assert missing == ["libcublas.so.12"]


def _make_tar_with_member(archive: Path, info: tarfile.TarInfo, data: bytes = b"x") -> None:
    with tarfile.open(archive, mode="w:gz") as tf:
        if info.isreg():
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        else:
            tf.addfile(info)


def test_safe_extract_tar_rejects_malicious_members(tmp_path: Path) -> None:
    dest = tmp_path / "out"

    # 1. Absolute path
    abs_tar = tmp_path / "abs.tar.gz"
    _make_tar_with_member(abs_tar, tarfile.TarInfo(name="/etc/passwd"))
    with pytest.raises(CacheCorruptError):
        safe_extract_tar(abs_tar, dest)

    # 2. Path traversal
    trav_tar = tmp_path / "trav.tar.gz"
    _make_tar_with_member(trav_tar, tarfile.TarInfo(name="bin/../../escape.txt"))
    with pytest.raises(CacheCorruptError):
        safe_extract_tar(trav_tar, dest)

    # 3. Symlink
    sym_tar = tmp_path / "sym.tar.gz"
    sym_info = tarfile.TarInfo(name="bin/link")
    sym_info.type = tarfile.SYMTYPE
    sym_info.linkname = "/etc/passwd"
    _make_tar_with_member(sym_tar, sym_info)
    with pytest.raises(CacheCorruptError):
        safe_extract_tar(sym_tar, dest)

    # 4. Hardlink
    lnk_tar = tmp_path / "lnk.tar.gz"
    lnk_info = tarfile.TarInfo(name="bin/hardlink")
    lnk_info.type = tarfile.LNKTYPE
    lnk_info.linkname = "bin/llama-server"
    _make_tar_with_member(lnk_tar, lnk_info)
    with pytest.raises(CacheCorruptError):
        safe_extract_tar(lnk_tar, dest)

    # 5. FIFO
    fifo_tar = tmp_path / "fifo.tar.gz"
    fifo_info = tarfile.TarInfo(name="bin/pipe")
    fifo_info.type = tarfile.FIFOTYPE
    _make_tar_with_member(fifo_tar, fifo_info)
    with pytest.raises(CacheCorruptError):
        safe_extract_tar(fifo_tar, dest)

    assert not dest.exists()


def test_package_llama_build_and_safe_extract(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    server_bin = bin_dir / "llama-server"
    server_bin.write_bytes(b"#!/bin/sh\necho llama-server v1.1.1\n")
    os.chmod(server_bin, 0o755)
    (bin_dir / "libggml.so").write_bytes(b"ELF-ggml")
    (bin_dir / "libllama.so.0").write_bytes(b"ELF-llama")
    (bin_dir / "README.txt").write_text("ignored", encoding="utf-8")

    info = _sample_runtime_info()
    profile = BuildProfile(
        gpu_name=info.gpu_name,
        gpu_compute_capability=info.gpu_compute_capability,
        cuda_arch=info.cuda_arch,
        cuda_version=info.cuda_version,
        driver_version=info.driver_version,
    )
    archive_out = tmp_path / "dist" / "build.tar.gz"
    archive_path, metadata = package_llama_build(
        bin_dir,
        archive_out,
        build_id=make_build_id(info),
        profile=profile,
    )

    assert archive_path == archive_out
    assert metadata.archive_sha256 == compute_file_sha256(archive_out)
    assert metadata.binary_sha256 == compute_file_sha256(server_bin)
    assert metadata.archive_size_bytes == archive_out.stat().st_size

    extract_dir = tmp_path / "extracted"
    safe_extract_tar(archive_path, extract_dir)
    assert (extract_dir / "bin" / "llama-server").is_file()
    assert (extract_dir / "bin" / "libggml.so").is_file()
    assert (extract_dir / "bin" / "libllama.so.0").is_file()
    assert (extract_dir / "metadata.json").is_file()
    assert not (extract_dir / "bin" / "README.txt").exists()


def test_build_and_package_llama_happy_path(tmp_path: Path) -> None:
    info = _sample_runtime_info()
    work_dir = tmp_path / "work"

    def handler(cmd: tuple[str, ...]) -> CommandResult:
        if cmd[:2] == ("cmake", "--build"):
            bin_dir = work_dir / "build" / "bin"
            bin_dir.mkdir(parents=True, exist_ok=True)
            srv = bin_dir / "llama-server"
            srv.write_bytes(b"fake-llama-server-binary")
            os.chmod(srv, 0o755)
            (bin_dir / "libggml-cuda.so").write_bytes(b"fake-cuda-so")
            return CommandResult(
                args=cmd, returncode=0, stdout="Built target llama-server\n", stderr=""
            )
        if cmd[0] == "ldd":
            return CommandResult(
                args=cmd,
                returncode=0,
                stdout=(
                    "libggml-cuda.so => /tmp/libggml-cuda.so (0x1)\n"
                    "libc.so.6 => /lib/libc.so.6 (0x2)\n"
                ),
                stderr="",
            )
        if cmd[-1] == "--version":
            return CommandResult(
                args=cmd, returncode=0, stdout="version: 1.1.1 (1579b025)\n", stderr=""
            )
        return CommandResult(args=cmd, returncode=0, stdout="ok\n", stderr="")

    runner = ScriptedRunner(handler)
    archive_path, metadata = build_and_package_llama(
        info,
        work_dir,
        runner=runner,
        allow_non_colab_for_tests=True,
    )

    assert archive_path.is_file()
    assert (work_dir / "build.log").is_file()
    expected_id = f"llama-{PINNED_LLAMA_CPP_TAG}-sm75-cuda12.4-{PINNED_LLAMA_CPP_COMMIT[:8]}"
    assert metadata.build_id == expected_id
    assert metadata.profile.llama_cpp_repo == PINNED_LLAMA_CPP_REPO
    assert metadata.profile.llama_cpp_commit == PINNED_LLAMA_CPP_COMMIT
    assert metadata.profile.required_shared_libs == ["libggml-cuda.so", "libc.so.6"]
    assert metadata.smoke_test_passed is True

    # Ensure pinned commit was fetched and checked out
    assert any(PINNED_LLAMA_CPP_COMMIT in c and "fetch" in c for c in runner.calls)
    assert any(PINNED_LLAMA_CPP_COMMIT in c and "checkout" in c for c in runner.calls)
    assert any("-j" in c and "4" in c for c in runner.calls)


def test_build_and_package_llama_preserves_log_on_failure(tmp_path: Path) -> None:
    info = _sample_runtime_info()
    work_dir = tmp_path / "work"

    def handler(cmd: tuple[str, ...]) -> CommandResult:
        if cmd[:2] == ("cmake", "--build"):
            return CommandResult(
                args=cmd, returncode=2, stdout="", stderr="nvcc fatal: unsupported gpu"
            )
        return CommandResult(args=cmd, returncode=0, stdout="ok\n", stderr="")

    runner = ScriptedRunner(handler)
    with pytest.raises(BuildFailureError) as exc_info:
        build_and_package_llama(
            info,
            work_dir,
            runner=runner,
            allow_non_colab_for_tests=True,
        )

    assert exc_info.value.build_log_path == str(work_dir / "build.log")
    log_text = (work_dir / "build.log").read_text(encoding="utf-8")
    assert "nvcc fatal: unsupported gpu" in log_text


def test_verify_and_smoke_test_archive_happy_and_security_failures(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    srv = bin_dir / "llama-server"
    srv.write_bytes(b"verified-binary-content")
    os.chmod(srv, 0o755)
    info = _sample_runtime_info()
    profile = BuildProfile(
        gpu_name=info.gpu_name,
        gpu_compute_capability=info.gpu_compute_capability,
        cuda_arch=info.cuda_arch,
        cuda_version=info.cuda_version,
        driver_version=info.driver_version,
    )
    archive_path, metadata = package_llama_build(
        bin_dir,
        tmp_path / "build.tar.gz",
        build_id=make_build_id(info),
        profile=profile,
    )

    # 1. Happy path
    def ok_handler(cmd: tuple[str, ...]) -> CommandResult:
        if cmd[0] == "ldd":
            return CommandResult(
                args=cmd, returncode=0, stdout="libc.so.6 => /lib/libc.so.6\n", stderr=""
            )
        return CommandResult(args=cmd, returncode=0, stdout="llama-server v1.1.1\n", stderr="")

    ok_runner = ScriptedRunner(ok_handler)
    res = verify_and_smoke_test_archive(
        archive_path,
        tmp_path / "extract_ok",
        expected_archive_sha256=metadata.archive_sha256,
        expected_binary_sha256=metadata.binary_sha256,
        runner=ok_runner,
    )
    assert res.passed is True
    assert res.binary_sha256 == metadata.binary_sha256
    assert res.version_output == "llama-server v1.1.1"
    assert len(ok_runner.calls) == 2

    # 2. Archive SHA mismatch -> does NOT extract and NEVER runs commands
    never_runner = ScriptedRunner(
        lambda cmd: CommandResult(args=cmd, returncode=0, stdout="", stderr="")
    )
    bad_arch_dir = tmp_path / "extract_bad_arch"
    res_bad_arch = verify_and_smoke_test_archive(
        archive_path,
        bad_arch_dir,
        expected_archive_sha256="0" * 64,
        expected_binary_sha256=metadata.binary_sha256,
        runner=never_runner,
    )
    assert res_bad_arch.passed is False
    assert "Archive SHA-256 mismatch" in (res_bad_arch.error or "")
    assert not bad_arch_dir.exists()
    assert never_runner.calls == []

    # 3. Binary SHA mismatch -> NEVER executes ldd or llama-server
    res_bad_bin = verify_and_smoke_test_archive(
        archive_path,
        tmp_path / "extract_bad_bin",
        expected_archive_sha256=metadata.archive_sha256,
        expected_binary_sha256="f" * 64,
        runner=never_runner,
    )
    assert res_bad_bin.passed is False
    assert "Binary SHA-256 mismatch" in (res_bad_bin.error or "")
    assert never_runner.calls == []

    # 4. Missing shared library -> NEVER executes llama-server --version
    def missing_lib_handler(cmd: tuple[str, ...]) -> CommandResult:
        if cmd[0] == "ldd":
            return CommandResult(
                args=cmd,
                returncode=0,
                stdout="libcublas.so.12 => not found\n",
                stderr="",
            )
        raise AssertionError("Binary must not be executed when shared libraries are missing")

    missing_runner = ScriptedRunner(missing_lib_handler)
    res_missing = verify_and_smoke_test_archive(
        archive_path,
        tmp_path / "extract_missing_lib",
        expected_archive_sha256=metadata.archive_sha256,
        expected_binary_sha256=metadata.binary_sha256,
        runner=missing_runner,
    )
    assert res_missing.passed is False
    assert res_missing.missing_shared_libs == ["libcublas.so.12"]
    assert len(missing_runner.calls) == 1
    assert missing_runner.calls[0][0] == "ldd"
