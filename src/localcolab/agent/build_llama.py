"""Pinned in-Colab `llama.cpp` CUDA builder, packager, and archive verifier."""

from __future__ import annotations

import hashlib
import hmac
import http.client
import io
import os
import re
import ssl
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from localcolab.agent.runtime_info import AgentSubprocessRunner
from localcolab.errors import BuildFailureError, CacheCorruptError, InvalidInputError
from localcolab.models import CommandResult, CommandRunner
from localcolab.protocol import (
    DEFAULT_BUILD_DEADLINE_SECONDS,
    PINNED_LLAMA_CPP_COMMIT,
    PINNED_LLAMA_CPP_REPO,
    PINNED_LLAMA_CPP_TAG,
    BuildProfile,
    CacheEntryMetadata,
    ReleaseDownloadResult,
    RemoteSmokeTestResult,
    RuntimeEnvironmentInfo,
)

_CHUNK_SIZE = 65536
_BUILD_ID_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_ARCHIVE_MEMBERS = 4096
_MAX_ARCHIVE_UNCOMPRESSED_BYTES = 2 * 1024 * 1024 * 1024
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _normalize_ascii_sha256(value: str) -> str | None:
    if not isinstance(value, str) or not value.isascii():
        return None
    lowered = value.strip().lower()
    if not _SHA256_HEX_RE.fullmatch(lowered):
        return None
    return lowered


def compute_file_sha256(path: Path) -> str:
    """Compute the lowercase hex SHA-256 digest of ``path`` using 64 KiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def is_colab_runtime() -> bool:
    """Return True when running inside a Google Colab runtime environment."""
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        return True
    return Path("/content").is_dir() and Path("/usr/local/cuda").exists()


def assert_colab_build_environment(*, allow_non_colab_for_tests: bool = False) -> None:
    """Ensure `llama.cpp` is never compiled on the user's local device for Colab use."""
    if allow_non_colab_for_tests:
        return
    if not is_colab_runtime():
        raise BuildFailureError(
            summary="Refusing to build llama.cpp outside a Google Colab GPU runtime.",
            cause="LocalColab only compiles llama.cpp inside Colab, never on the local host.",
            suggested_fix=(
                "Start a Colab GPU runtime via LocalColab so the in-Colab Agent performs the build."
            ),
            runtime_may_be_active=False,
        )


def build_cmake_flags(runtime_info: RuntimeEnvironmentInfo) -> list[str]:
    """Return the verified CMake flags for pinned `llama.cpp v1.1.1` CUDA builds."""
    return [
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_CUDA=ON",
        "-DGGML_NATIVE=OFF",
        f"-DCMAKE_CUDA_ARCHITECTURES={runtime_info.cuda_arch}",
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


def parse_ldd_output(output: str) -> tuple[list[str], list[str]]:
    """Parse ``ldd`` output into ``(all_libs, missing_libs)`` preserving order."""
    all_libs: list[str] = []
    missing_libs: list[str] = []
    seen_all: set[str] = set()
    seen_missing: set[str] = set()

    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "=>" in line:
            lib_name = line.split("=>", 1)[0].strip()
        else:
            lib_name = line.split(None, 1)[0].strip()
        if not lib_name:
            continue
        if lib_name not in seen_all:
            seen_all.add(lib_name)
            all_libs.append(lib_name)
        if "not found" in line.lower() and lib_name not in seen_missing:
            seen_missing.add(lib_name)
            missing_libs.append(lib_name)

    return all_libs, missing_libs


def safe_extract_tar(
    archive_path: Path,
    dest_dir: Path,
    *,
    max_members: int | None = None,
    max_total_bytes: int | None = None,
) -> None:
    """Safely extract a ``.tar.gz`` archive, rejecting traversal, links, and bombs."""
    dest_root = dest_dir.resolve()
    member_limit = _MAX_ARCHIVE_MEMBERS if max_members is None else max_members
    byte_limit = _MAX_ARCHIVE_UNCOMPRESSED_BYTES if max_total_bytes is None else max_total_bytes
    try:
        with tarfile.open(archive_path, mode="r:gz") as tf:
            members = tf.getmembers()
            if len(members) > member_limit:
                raise CacheCorruptError(
                    summary=(
                        f"Archive {archive_path.name} exceeds maximum member count "
                        f"({member_limit})."
                    ),
                    cause=f"Archive contains {len(members)} members (limit {member_limit}).",
                )
            validated: list[tuple[tarfile.TarInfo, Path]] = []
            declared_total_bytes = 0
            for member in members:
                raw_name = member.name
                if not raw_name:
                    raise CacheCorruptError(
                        summary="Archive contains an empty member path.",
                        cause=f"Archive: {archive_path}",
                    )
                if "\x00" in raw_name or "\\" in raw_name:
                    raise CacheCorruptError(
                        summary=(
                            f"Archive contains forbidden NUL or backslash in member path: "
                            f"{raw_name!r}."
                        ),
                        cause="NUL bytes and backslashes are forbidden in tar member paths.",
                    )
                if raw_name.startswith("/") or Path(raw_name).is_absolute():
                    raise CacheCorruptError(
                        summary=f"Archive contains an absolute path member: {raw_name!r}.",
                        cause="Absolute paths are forbidden in cached build archives.",
                    )
                if ".." in Path(raw_name).parts:
                    raise CacheCorruptError(
                        summary=f"Archive contains path traversal member: {raw_name!r}.",
                        cause="Parent directory traversal ('..') is forbidden.",
                    )
                if member.issym() or member.islnk():
                    raise CacheCorruptError(
                        summary=f"Archive contains forbidden link member: {raw_name!r}.",
                        cause="Symlinks and hardlinks are forbidden in cached build archives.",
                    )
                if member.isdev() or member.ischr() or member.isblk() or member.isfifo():
                    raise CacheCorruptError(
                        summary=f"Archive contains forbidden special file: {raw_name!r}.",
                        cause="Device nodes and FIFOs are forbidden in cached build archives.",
                    )
                if not (member.isreg() or member.isdir()):
                    raise CacheCorruptError(
                        summary=f"Archive contains unsupported member type: {raw_name!r}.",
                        cause=f"Unsupported tar member type: {member.type!r}",
                    )

                target = (dest_root / raw_name).resolve()
                if target != dest_root and dest_root not in target.parents:
                    raise CacheCorruptError(
                        summary=f"Archive member escapes extraction directory: {raw_name!r}.",
                        cause=f"Resolved path {target} is outside {dest_root}.",
                    )
                if member.isreg():
                    if member.size < 0:
                        raise CacheCorruptError(
                            summary=f"Archive member has negative size: {raw_name!r}.",
                            cause=f"Member size {member.size} is invalid.",
                        )
                    declared_total_bytes += member.size
                    if declared_total_bytes > byte_limit:
                        raise CacheCorruptError(
                            summary=(
                                f"Archive {archive_path.name} exceeds uncompressed size limit "
                                f"({byte_limit} bytes)."
                            ),
                            cause=(
                                f"Declared uncompressed total ({declared_total_bytes} bytes) "
                                f"exceeds {byte_limit} bytes."
                            ),
                        )
                validated.append((member, target))

            dest_root.mkdir(parents=True, exist_ok=True)
            actual_total_bytes = 0
            for member, target in validated:
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        raise CacheCorruptError(
                            summary=f"Failed to read archive member {member.name!r}.",
                            cause="extractfile() returned None for regular file member.",
                        )
                    with extracted, target.open("wb") as out_fh:
                        while True:
                            chunk = extracted.read(_CHUNK_SIZE)
                            if not chunk:
                                break
                            actual_total_bytes += len(chunk)
                            if actual_total_bytes > byte_limit:
                                raise CacheCorruptError(
                                    summary=(
                                        f"Archive {archive_path.name} exceeded uncompressed size "
                                        f"limit ({byte_limit} bytes) during extraction."
                                    ),
                                    cause=(
                                        f"Extracted bytes ({actual_total_bytes}) exceeded "
                                        f"{byte_limit} bytes."
                                    ),
                                )
                            out_fh.write(chunk)
                    mode = 0o755 if (member.mode & 0o111) else 0o644
                    os.chmod(target, mode)
    except CacheCorruptError:
        raise
    except (tarfile.TarError, OSError, ValueError) as exc:
        raise CacheCorruptError(
            summary=f"Failed to extract build archive {archive_path.name}.",
            cause=str(exc),
        ) from exc


def make_build_id(runtime_info: RuntimeEnvironmentInfo) -> str:
    """Construct the deterministic, path-safe build identifier for a runtime."""
    raw = (
        f"llama-{PINNED_LLAMA_CPP_TAG}-sm{runtime_info.cuda_arch}"
        f"-cuda{runtime_info.cuda_version}-{PINNED_LLAMA_CPP_COMMIT[:8]}"
    )
    return _BUILD_ID_SANITIZE_RE.sub("-", raw).strip("-")


def _is_shared_lib(path: Path) -> bool:
    name = path.name
    return name.endswith(".so") or ".so." in name


def package_llama_build(
    build_bin_dir: Path,
    output_archive: Path,
    *,
    build_id: str,
    profile: BuildProfile,
    smoke_test_passed: bool = True,
    created_at: datetime | None = None,
) -> tuple[Path, CacheEntryMetadata]:
    """Package ``bin/llama-server``, co-located ``.so*`` libs, and ``metadata.json``."""
    binary_path = build_bin_dir / "llama-server"
    if not binary_path.is_file():
        raise BuildFailureError(
            summary="Cannot package build: `llama-server` binary is missing.",
            cause=f"Expected binary at {binary_path}",
            runtime_may_be_active=True,
        )

    binary_sha256 = compute_file_sha256(binary_path)
    timestamp = created_at if created_at is not None else datetime.now(UTC)

    files_to_pack: list[tuple[str, Path]] = [("bin/llama-server", binary_path.resolve())]
    shared_lib_sha256s: dict[str, str] = {}
    for candidate in sorted(build_bin_dir.iterdir(), key=lambda p: p.name):
        if candidate.name == "llama-server":
            continue
        if _is_shared_lib(candidate) and candidate.is_file():
            resolved_lib = candidate.resolve()
            arcname = f"bin/{candidate.name}"
            files_to_pack.append((arcname, resolved_lib))
            shared_lib_sha256s[arcname] = compute_file_sha256(resolved_lib)

    embedded_metadata = CacheEntryMetadata(
        build_id=build_id,
        created_at=timestamp,
        archive_filename=output_archive.name,
        archive_sha256="",
        archive_size_bytes=0,
        binary_sha256=binary_sha256,
        shared_lib_sha256s=shared_lib_sha256s,
        profile=profile,
        verified_at=timestamp if smoke_test_passed else None,
        smoke_test_passed=smoke_test_passed,
    )
    metadata_bytes = embedded_metadata.model_dump_json(indent=2).encode("utf-8")

    output_archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output_archive, mode="w:gz") as tf:
        for arcname, src_path in files_to_pack:
            stat = src_path.stat()
            info = tarfile.TarInfo(name=arcname)
            info.size = stat.st_size
            info.mode = 0o755 if (stat.st_mode & 0o111) else 0o644
            info.mtime = 0
            with src_path.open("rb") as fh:
                tf.addfile(info, fh)

        meta_info = tarfile.TarInfo(name="metadata.json")
        meta_info.size = len(metadata_bytes)
        meta_info.mode = 0o644
        meta_info.mtime = 0
        tf.addfile(meta_info, io.BytesIO(metadata_bytes))

    archive_sha256 = compute_file_sha256(output_archive)
    archive_size_bytes = output_archive.stat().st_size

    final_metadata = embedded_metadata.model_copy(
        update={
            "archive_sha256": archive_sha256,
            "archive_size_bytes": archive_size_bytes,
        }
    )
    return output_archive, final_metadata


def _append_build_log(
    log_path: Path,
    *,
    step: str,
    args: Sequence[str],
    returncode: int | None,
    stdout: str,
    stderr: str,
) -> None:
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"=== {step} ===\n")
        fh.write(f"CMD: {' '.join(args)}\n")
        fh.write(f"EXIT: {returncode}\n")
        if stdout:
            fh.write("--- STDOUT ---\n")
            fh.write(stdout)
            if not stdout.endswith("\n"):
                fh.write("\n")
        if stderr:
            fh.write("--- STDERR ---\n")
            fh.write(stderr)
            if not stderr.endswith("\n"):
                fh.write("\n")
        fh.write("\n")


def _stream_subprocess_to_log(
    args: Sequence[str],
    *,
    log_path: Path,
    step: str,
    timeout: float | None = None,
    on_line: Callable[[str], None] | None = None,
) -> CommandResult:
    """Run a command with `shell=False`, streaming combined output line-by-line to `log_path`."""
    cmd = list(args)
    captured: list[str] = []
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"=== {step} ===\n")
        fh.write(f"CMD: {' '.join(cmd)}\n")
        fh.flush()

        proc = subprocess.Popen(
            cmd,
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        try:
            if proc.stdout is not None:
                for raw_line in proc.stdout:
                    fh.write(raw_line)
                    fh.flush()
                    captured.append(raw_line)
                    if on_line is not None:
                        stripped = raw_line.rstrip("\r\n")
                        if stripped:
                            on_line(stripped)
            returncode = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            fh.write(f"EXIT: None (timed out after {timeout}s)\n\n")
            fh.flush()
            raise
        fh.write(f"EXIT: {returncode}\n\n")
        fh.flush()

    return CommandResult(
        args=tuple(cmd),
        returncode=returncode,
        stdout="".join(captured),
        stderr="",
    )


def build_and_package_llama(
    runtime_info: RuntimeEnvironmentInfo,
    work_dir: Path,
    *,
    runner: CommandRunner | None = None,
    allow_non_colab_for_tests: bool = False,
    on_stage: Callable[[str, str], None] | None = None,
) -> tuple[Path, CacheEntryMetadata]:
    """Build pinned `llama.cpp v1.1.1` inside Colab, verify it, and package to `.tar.gz`."""
    assert_colab_build_environment(allow_non_colab_for_tests=allow_non_colab_for_tests)
    use_streaming = runner is None
    active_runner: CommandRunner = runner if runner is not None else AgentSubprocessRunner()

    work_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / "build.log"
    src_dir = work_dir / "llama.cpp"
    build_dir = work_dir / "build"

    def _notify(step: str, detail: str) -> None:
        if on_stage is not None:
            on_stage(step, detail)

    def _run_logged(
        args: Sequence[str],
        *,
        step: str,
        timeout: float | None = None,
    ) -> CommandResult:
        _notify(step, f"Running {step}...")
        try:
            if use_streaming:
                res = _stream_subprocess_to_log(
                    args,
                    log_path=log_path,
                    step=step,
                    timeout=timeout,
                    on_line=lambda line: _notify(step, line),
                )
            else:
                res = active_runner.run(args, timeout=timeout)
                _append_build_log(
                    log_path,
                    step=step,
                    args=args,
                    returncode=res.returncode,
                    stdout=res.stdout,
                    stderr=res.stderr,
                )
        except (OSError, subprocess.TimeoutExpired) as exc:
            if not use_streaming or isinstance(exc, OSError):
                _append_build_log(
                    log_path,
                    step=step,
                    args=args,
                    returncode=None,
                    stdout="",
                    stderr=str(exc),
                )
            raise BuildFailureError(
                summary=f"llama.cpp build step failed: {step}.",
                cause=str(exc),
                build_log_path=str(log_path),
                runtime_may_be_active=True,
            ) from exc

        if res.returncode != 0:
            detail = res.stderr.strip() or res.stdout.strip() or f"Exit code {res.returncode}"
            raise BuildFailureError(
                summary=f"llama.cpp build step failed: {step}.",
                cause=detail,
                build_log_path=str(log_path),
                runtime_may_be_active=True,
            )
        return res

    src_dir.mkdir(parents=True, exist_ok=True)
    if not (src_dir / ".git").exists():
        _run_logged(["git", "init", str(src_dir)], step="git init", timeout=60.0)
        _run_logged(
            ["git", "-C", str(src_dir), "remote", "add", "origin", PINNED_LLAMA_CPP_REPO],
            step="git remote add",
            timeout=60.0,
        )
    _run_logged(
        ["git", "-C", str(src_dir), "fetch", "--depth", "1", "origin", PINNED_LLAMA_CPP_COMMIT],
        step="git fetch pinned commit",
        timeout=300.0,
    )
    _run_logged(
        ["git", "-C", str(src_dir), "checkout", "--detach", PINNED_LLAMA_CPP_COMMIT],
        step="git checkout pinned commit",
        timeout=60.0,
    )

    cmake_flags = build_cmake_flags(runtime_info)
    _run_logged(
        ["cmake", "-S", str(src_dir), "-B", str(build_dir), *cmake_flags],
        step="cmake configure",
        timeout=300.0,
    )

    jobs = str(max(1, runtime_info.cpu_count))
    _run_logged(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--config",
            "Release",
            "--target",
            "llama-server",
            "-j",
            jobs,
        ],
        step="cmake build llama-server",
        timeout=DEFAULT_BUILD_DEADLINE_SECONDS,
    )

    bin_dir = build_dir / "bin"
    binary_path = bin_dir / "llama-server"
    if not binary_path.is_file():
        _append_build_log(
            log_path,
            step="verify binary exists",
            args=[str(binary_path)],
            returncode=1,
            stdout="",
            stderr=f"Expected llama-server binary at {binary_path}",
        )
        raise BuildFailureError(
            summary="Built `llama-server` binary was not found after CMake build.",
            cause=f"Missing expected binary at {binary_path}",
            build_log_path=str(log_path),
            runtime_may_be_active=True,
        )

    ldd_res = _run_logged(["ldd", str(binary_path)], step="ldd shared library check", timeout=30.0)
    all_libs, missing_libs = parse_ldd_output(ldd_res.stdout)
    if missing_libs:
        _append_build_log(
            log_path,
            step="ldd missing libraries",
            args=["ldd", str(binary_path)],
            returncode=1,
            stdout="",
            stderr=f"Missing shared libraries: {', '.join(missing_libs)}",
        )
        raise BuildFailureError(
            summary="Built `llama-server` has unresolved shared library dependencies.",
            cause=f"Missing shared libraries: {', '.join(missing_libs)}",
            build_log_path=str(log_path),
            runtime_may_be_active=True,
        )

    _run_logged(
        [str(binary_path), "--version"],
        step="llama-server --version smoke test",
        timeout=30.0,
    )

    build_id = make_build_id(runtime_info)
    archive_path = work_dir / "dist" / f"{build_id}.tar.gz"
    profile = BuildProfile(
        gpu_name=runtime_info.gpu_name,
        gpu_compute_capability=runtime_info.gpu_compute_capability,
        cuda_arch=runtime_info.cuda_arch,
        cuda_version=runtime_info.cuda_version,
        driver_version=runtime_info.driver_version,
        compiler_version=runtime_info.compiler_version,
        cmake_version=runtime_info.cmake_version,
        glibc_version=runtime_info.glibc_version,
        cmake_flags=cmake_flags,
        targets=["llama-server"],
        required_shared_libs=all_libs,
    )
    return package_llama_build(
        bin_dir,
        archive_path,
        build_id=build_id,
        profile=profile,
        smoke_test_passed=True,
    )


def verify_and_smoke_test_archive(
    archive_path: Path,
    extract_dir: Path,
    *,
    expected_archive_sha256: str,
    expected_binary_sha256: str,
    runner: CommandRunner | None = None,
) -> RemoteSmokeTestResult:
    """Verify archive/binary hashes, safely extract, check ``ldd``, and smoke-test."""
    active_runner: CommandRunner = runner if runner is not None else AgentSubprocessRunner()

    if not archive_path.is_file():
        return RemoteSmokeTestResult(
            passed=False,
            error=f"Archive file does not exist: {archive_path}",
        )

    expected_archive_hex = _normalize_ascii_sha256(expected_archive_sha256)
    if expected_archive_hex is None:
        return RemoteSmokeTestResult(
            passed=False,
            error="Expected archive SHA-256 must be a valid 64-character ASCII hex digest.",
        )
    expected_binary_hex = _normalize_ascii_sha256(expected_binary_sha256)
    if expected_binary_hex is None:
        return RemoteSmokeTestResult(
            passed=False,
            error="Expected binary SHA-256 must be a valid 64-character ASCII hex digest.",
        )

    actual_archive_sha = compute_file_sha256(archive_path)
    if not hmac.compare_digest(actual_archive_sha.lower(), expected_archive_hex):
        return RemoteSmokeTestResult(
            passed=False,
            error=(
                f"Archive SHA-256 mismatch: expected {expected_archive_sha256}, "
                f"got {actual_archive_sha}."
            ),
        )

    try:
        safe_extract_tar(archive_path, extract_dir)
    except CacheCorruptError as exc:
        return RemoteSmokeTestResult(
            passed=False,
            error=f"Archive extraction failed: {exc.summary}",
        )

    binary_path = extract_dir / "bin" / "llama-server"
    if not binary_path.is_file():
        return RemoteSmokeTestResult(
            passed=False,
            error="Extracted archive is missing `bin/llama-server`.",
        )

    actual_binary_sha = compute_file_sha256(binary_path)
    if not hmac.compare_digest(actual_binary_sha.lower(), expected_binary_hex):
        return RemoteSmokeTestResult(
            passed=False,
            binary_sha256=actual_binary_sha,
            error=(
                f"Binary SHA-256 mismatch: expected {expected_binary_sha256}, "
                f"got {actual_binary_sha}."
            ),
        )

    try:
        ldd_res = active_runner.run(["ldd", str(binary_path)], timeout=30.0)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return RemoteSmokeTestResult(
            passed=False,
            binary_sha256=actual_binary_sha,
            error=f"Failed to run `ldd` on extracted binary: {exc}",
        )

    if ldd_res.returncode != 0:
        return RemoteSmokeTestResult(
            passed=False,
            binary_sha256=actual_binary_sha,
            error=(
                f"`ldd` exited with code {ldd_res.returncode}: "
                f"{ldd_res.stderr.strip() or ldd_res.stdout.strip()}"
            ),
        )

    _, missing_libs = parse_ldd_output(ldd_res.stdout)
    if missing_libs:
        return RemoteSmokeTestResult(
            passed=False,
            binary_sha256=actual_binary_sha,
            missing_shared_libs=missing_libs,
            error=f"Missing shared libraries: {', '.join(missing_libs)}",
        )

    try:
        ver_res = active_runner.run([str(binary_path), "--version"], timeout=30.0)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return RemoteSmokeTestResult(
            passed=False,
            binary_sha256=actual_binary_sha,
            error=f"Failed to execute `llama-server --version`: {exc}",
        )

    version_output = (ver_res.stdout or ver_res.stderr).strip()
    if ver_res.returncode != 0:
        return RemoteSmokeTestResult(
            passed=False,
            binary_sha256=actual_binary_sha,
            version_output=version_output,
            error=f"`llama-server --version` exited with code {ver_res.returncode}.",
        )

    return RemoteSmokeTestResult(
        passed=True,
        binary_sha256=actual_binary_sha,
        missing_shared_libs=[],
        version_output=version_output,
    )


def _validate_https_release_url(url: str) -> str:
    if not isinstance(url, str) or not url.strip():
        raise InvalidInputError(
            summary="Release download URL must not be empty.",
            suggested_fix="Provide a pinned https:// release archive URL.",
        )
    parsed = urlsplit(url)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise InvalidInputError(
            summary=f"Refusing non-HTTPS release download URL: {url!r}.",
            cause="Pinned release archives must be downloaded strictly over https://.",
            suggested_fix="Provide an https:// release URL or pass --build-transfer ssh-upload.",
        )
    if "@" in parsed.netloc:
        raise InvalidInputError(
            summary="Release download URL must not embed credentials.",
            cause="Userinfo in release download URLs is forbidden.",
            suggested_fix="Use an unauthenticated public https:// release URL.",
        )
    return url


def _is_allowed_release_redirect_host(target_host: str, *, initial_host: str) -> bool:
    """Return True if `target_host` matches the initial pinned host or GitHub CDN hosts."""
    if not target_host:
        return False
    if target_host == initial_host:
        return True
    if target_host == "github.com":
        return True
    return target_host.endswith(".githubusercontent.com") and len(target_host) > len(
        ".githubusercontent.com"
    )


class _PinnedReleaseRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler enforcing HTTPS-only redirects to pinned/GitHub CDN hosts."""

    def __init__(self, initial_host: str) -> None:
        self._initial_host = initial_host.lower().rstrip(".")

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        _validate_https_release_url(newurl)
        target_host = (urlsplit(newurl).hostname or "").lower().rstrip(".")
        if not _is_allowed_release_redirect_host(target_host, initial_host=self._initial_host):
            raise BuildFailureError(
                summary=f"Refusing pinned release redirect to untrusted host {target_host!r}.",
                cause=f"Redirect target {newurl!r} is outside allowed release hosts.",
                suggested_fix="Retry or explicitly use --build-transfer ssh-upload.",
                runtime_may_be_active=True,
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_pinned_release_archive(
    url: str,
    dest_path: Path,
    *,
    build_id: str,
    expected_archive_sha256: str,
    expected_size_bytes: int | None = None,
    timeout: float = 300.0,
    ssl_context: ssl.SSLContext | None = None,
    allow_non_colab_for_tests: bool = False,
) -> ReleaseDownloadResult:
    """Download a pinned prebuilt release archive over HTTPS inside Colab and verify SHA-256."""
    assert_colab_build_environment(allow_non_colab_for_tests=allow_non_colab_for_tests)
    validated_url = _validate_https_release_url(url)

    expected_sha = _normalize_ascii_sha256(expected_archive_sha256)
    if expected_sha is None:
        raise InvalidInputError(
            summary="expected_archive_sha256 must be a valid 64-character ASCII hex digest.",
            suggested_fix="Provide the pinned SHA-256 digest for the release archive.",
        )
    if expected_size_bytes is not None and expected_size_bytes < 0:
        raise InvalidInputError(
            summary=f"expected_size_bytes must be non-negative (got {expected_size_bytes}).",
            suggested_fix="Provide a valid byte count or None.",
        )

    if dest_path.is_symlink() or dest_path.parent.is_symlink():
        raise CacheCorruptError(
            summary=f"Refusing symlinked release destination path: {dest_path}.",
            cause="Destination path or parent directory is a symbolic link.",
            runtime_may_be_active=True,
        )
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    effective_ctx = ssl_context if ssl_context is not None else ssl.create_default_context()

    hasher = hashlib.sha256()
    actual_size = 0
    started = time.monotonic()
    tmp_path: Path | None = None

    try:
        initial_host = (urlsplit(validated_url).hostname or "").lower().rstrip(".")
        opener = urllib.request.build_opener(
            urllib.request.HTTPSHandler(context=effective_ctx),
            _PinnedReleaseRedirectHandler(initial_host),
        )
        request = urllib.request.Request(
            validated_url,
            method="GET",
            headers={"User-Agent": "localcolab-agent"},
        )
        with (
            opener.open(request, timeout=timeout) as resp,
            tempfile.NamedTemporaryFile(
                mode="wb",
                dir=dest_path.parent,
                prefix=f".{dest_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as out_fh,
        ):
            tmp_path = Path(out_fh.name)
            raw_content_length = resp.headers.get("Content-Length") if resp.headers else None
            if (
                expected_size_bytes is not None
                and isinstance(raw_content_length, str)
                and raw_content_length.strip().isdigit()
                and int(raw_content_length.strip()) > expected_size_bytes
            ):
                raise CacheCorruptError(
                    summary=(
                        f"Release archive '{build_id}' Content-Length "
                        f"({raw_content_length.strip()} bytes) exceeds expected size "
                        f"({expected_size_bytes} bytes)."
                    ),
                    cause=(
                        f"expected_size_bytes={expected_size_bytes}, "
                        f"content_length={raw_content_length.strip()}"
                    ),
                    recovery_attempted=f"Removed unverified temporary file '{tmp_path.name}'.",
                    runtime_may_be_active=True,
                )
            while True:
                chunk = resp.read(_CHUNK_SIZE)
                if not chunk:
                    break
                actual_size += len(chunk)
                if expected_size_bytes is not None and actual_size > expected_size_bytes:
                    raise CacheCorruptError(
                        summary=(
                            f"Downloaded release archive '{build_id}' exceeded expected size "
                            f"({expected_size_bytes} bytes)."
                        ),
                        cause=(
                            f"expected_size_bytes={expected_size_bytes}, "
                            f"actual_size_bytes>{expected_size_bytes}"
                        ),
                        recovery_attempted=f"Removed unverified temporary file '{tmp_path.name}'.",
                        runtime_may_be_active=True,
                    )
                out_fh.write(chunk)
                hasher.update(chunk)
            out_fh.flush()
            os.fsync(out_fh.fileno())
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        http.client.HTTPException,
        ssl.SSLError,
        TimeoutError,
        OSError,
    ) as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise BuildFailureError(
            summary=f"Failed to download pinned release build '{build_id}' over HTTPS: {exc}",
            cause=str(exc),
            suggested_fix="Retry or explicitly use --build-transfer ssh-upload.",
            runtime_may_be_active=True,
        ) from exc
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise

    assert tmp_path is not None

    elapsed = round(max(0.0, time.monotonic() - started), 3)
    actual_sha = hasher.hexdigest().lower()

    if expected_size_bytes is not None and actual_size != expected_size_bytes:
        tmp_path.unlink(missing_ok=True)
        raise CacheCorruptError(
            summary=(
                f"Downloaded release archive '{build_id}' size mismatch: "
                f"expected {expected_size_bytes} bytes, got {actual_size} bytes."
            ),
            cause=f"expected_size_bytes={expected_size_bytes}, actual_size_bytes={actual_size}",
            recovery_attempted=f"Removed unverified temporary file '{tmp_path.name}'.",
            runtime_may_be_active=True,
        )

    if not hmac.compare_digest(actual_sha, expected_sha):
        tmp_path.unlink(missing_ok=True)
        raise CacheCorruptError(
            summary=(
                f"Downloaded release archive '{build_id}' SHA-256 mismatch: "
                f"expected {expected_sha}, got {actual_sha}."
            ),
            cause=f"expected_sha256={expected_sha}, actual_sha256={actual_sha}",
            recovery_attempted=f"Removed unverified temporary file '{tmp_path.name}'.",
            runtime_may_be_active=True,
        )

    os.replace(tmp_path, dest_path)
    return ReleaseDownloadResult(
        build_id=build_id,
        url=validated_url,
        archive_sha256=actual_sha,
        archive_size_bytes=actual_size,
        elapsed_seconds=elapsed,
        verified=True,
    )
