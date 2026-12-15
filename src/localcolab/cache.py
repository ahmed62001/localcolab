"""Local `llama.cpp` build cache store with integrity and compatibility verification."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import tarfile
import tempfile
import zlib
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from filelock import FileLock
from packaging.version import InvalidVersion, Version
from pydantic import ValidationError

from localcolab.config import ensure_secure_dir
from localcolab.errors import CacheCorruptError, InvalidInputError
from localcolab.protocol import (
    BUILD_PROFILE_VERSION,
    PINNED_LLAMA_CPP_COMMIT,
    CacheEntryMetadata,
    CacheVerificationResult,
    CompatibilityResult,
    RuntimeEnvironmentInfo,
)

BUILD_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_HASH_CHUNK_BYTES = 65536
_METADATA_FILENAME = "metadata.json"
_REQUIRED_BINARY_MEMBER = "bin/llama-server"
_EMBEDDED_METADATA_MEMBER = "metadata.json"
_MAX_ARCHIVE_MEMBERS = 4096
_MAX_ARCHIVE_UNCOMPRESSED_BYTES = 2 * 1024 * 1024 * 1024
_MAX_EMBEDDED_METADATA_BYTES = 1024 * 1024


def validate_build_id(build_id: str) -> str:
    """Validate `build_id` against strict allowlist to prevent path traversal."""
    if not build_id or build_id in {".", ".."} or not BUILD_ID_RE.fullmatch(build_id):
        raise InvalidInputError(
            summary=f"Invalid build_id: {build_id!r}.",
            cause=("build_id must be non-empty, not '.' or '..', and match ^[A-Za-z0-9._-]+$."),
            suggested_fix=(
                "Provide a build_id containing only ASCII letters, digits, '.', '_', and '-'."
            ),
        )
    return build_id


def _validate_archive_filename(filename: str) -> str:
    """Ensure an archive filename is a single safe path segment."""
    if (
        not filename
        or filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
        or Path(filename).name != filename
    ):
        raise InvalidInputError(
            summary=f"Invalid archive filename: {filename!r}.",
            cause="Archive filename must be a plain filename without directory separators.",
            suggested_fix="Use a safe archive filename such as 'build.tar.gz'.",
        )
    return filename


def compute_file_sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file using 64 KiB streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_tar_member_name(raw_name: str) -> tuple[str | None, str | None]:
    """Validate and normalize a tar member path without touching the filesystem.

    Returns `(normalized_path, issue_message)`.
    """
    if not raw_name:
        return None, "Archive contains an entry with an empty path."
    if "\\" in raw_name:
        return None, f"Archive entry contains backslash path separator: {raw_name!r}."
    posix = PurePosixPath(raw_name)
    if raw_name.startswith("/") or posix.is_absolute():
        return None, f"Archive entry uses an absolute path: {raw_name!r}."
    parts = posix.parts
    if any(part == ".." for part in parts):
        return None, f"Archive entry contains path traversal ('..'): {raw_name!r}."
    clean_parts = [part for part in parts if part != "."]
    if not clean_parts:
        return ".", None
    return "/".join(clean_parts), None


def _is_shared_lib_member(normalized: str) -> bool:
    posix = PurePosixPath(normalized)
    return (
        len(posix.parts) == 2
        and posix.parts[0] == "bin"
        and posix.name != "llama-server"
        and (posix.name.endswith(".so") or ".so." in posix.name)
    )


def _inspect_archive_details(
    archive_path: Path,
    *,
    max_members: int | None = None,
    max_total_bytes: int | None = None,
) -> tuple[bool, str | None, CacheEntryMetadata | None, dict[str, str], list[str]]:
    """Inspect a `.tar.gz` archive in-memory for path/type/bomb safety and embedded manifest."""
    issues: list[str] = []
    binary_sha256: str | None = None
    binary_seen = False
    embedded_metadata: CacheEntryMetadata | None = None
    embedded_metadata_seen = False
    shared_lib_sha256s: dict[str, str] = {}

    member_limit = _MAX_ARCHIVE_MEMBERS if max_members is None else max_members
    byte_limit = _MAX_ARCHIVE_UNCOMPRESSED_BYTES if max_total_bytes is None else max_total_bytes
    member_count = 0
    declared_total_bytes = 0
    actual_streamed_bytes = 0

    try:
        with tarfile.open(archive_path, mode="r:gz") as tar:
            for member in tar:
                member_count += 1
                if member_count > member_limit:
                    issues.append(f"Archive exceeds maximum member count ({member_limit}).")
                    return False, None, None, {}, issues

                normalized, path_issue = _normalize_tar_member_name(member.name)
                if path_issue is not None:
                    issues.append(path_issue)

                if member.issym():
                    issues.append(
                        f"Archive entry {member.name!r} is a symlink (symlinks are forbidden)."
                    )
                    continue
                if member.islnk():
                    issues.append(
                        f"Archive entry {member.name!r} is a hardlink (hardlinks are forbidden)."
                    )
                    continue
                if member.isfifo():
                    issues.append(f"Archive entry {member.name!r} is a FIFO (forbidden).")
                    continue
                if member.ischr() or member.isblk() or member.isdev():
                    issues.append(f"Archive entry {member.name!r} is a device node (forbidden).")
                    continue
                if not (member.isfile() or member.isdir()):
                    issues.append(f"Archive entry {member.name!r} has unsupported tar member type.")
                    continue

                if member.isfile():
                    if member.size < 0:
                        issues.append(
                            f"Archive entry {member.name!r} has negative size ({member.size})."
                        )
                        return False, None, None, {}, issues
                    declared_total_bytes += member.size
                    if declared_total_bytes > byte_limit:
                        issues.append(
                            f"Archive exceeds maximum uncompressed byte limit ({byte_limit} bytes)."
                        )
                        return False, None, None, {}, issues

                if normalized == _REQUIRED_BINARY_MEMBER:
                    if binary_seen:
                        issues.append(
                            f"Archive contains duplicate '{_REQUIRED_BINARY_MEMBER}' entries."
                        )
                        continue
                    binary_seen = True
                    if not member.isfile():
                        issues.append(
                            f"Archive member '{_REQUIRED_BINARY_MEMBER}' is not a regular file."
                        )
                        continue
                    extracted = tar.extractfile(member)
                    if extracted is None:
                        issues.append(f"Could not read archive member '{_REQUIRED_BINARY_MEMBER}'.")
                        continue
                    digest = hashlib.sha256()
                    with extracted:
                        while chunk := extracted.read(_HASH_CHUNK_BYTES):
                            actual_streamed_bytes += len(chunk)
                            if actual_streamed_bytes > byte_limit:
                                issues.append(
                                    f"Archive exceeds maximum uncompressed byte limit "
                                    f"({byte_limit} bytes) on '{_REQUIRED_BINARY_MEMBER}'."
                                )
                                return False, None, None, {}, issues
                            digest.update(chunk)
                    binary_sha256 = digest.hexdigest()
                elif normalized is not None and _is_shared_lib_member(normalized):
                    if normalized in shared_lib_sha256s:
                        issues.append(f"Archive contains duplicate shared library '{normalized}'.")
                        continue
                    if not member.isfile():
                        issues.append(f"Archive member '{normalized}' is not a regular file.")
                        continue
                    extracted_lib = tar.extractfile(member)
                    if extracted_lib is None:
                        issues.append(f"Could not read archive member '{normalized}'.")
                        continue
                    lib_digest = hashlib.sha256()
                    with extracted_lib:
                        while chunk := extracted_lib.read(_HASH_CHUNK_BYTES):
                            actual_streamed_bytes += len(chunk)
                            if actual_streamed_bytes > byte_limit:
                                issues.append(
                                    f"Archive exceeds maximum uncompressed byte limit "
                                    f"({byte_limit} bytes) on '{normalized}'."
                                )
                                return False, None, None, {}, issues
                            lib_digest.update(chunk)
                    shared_lib_sha256s[normalized] = lib_digest.hexdigest()
                elif normalized == _EMBEDDED_METADATA_MEMBER:
                    if embedded_metadata_seen:
                        issues.append(
                            f"Archive contains duplicate '{_EMBEDDED_METADATA_MEMBER}' entries."
                        )
                        continue
                    embedded_metadata_seen = True
                    if not member.isfile():
                        issues.append(
                            f"Archive member '{_EMBEDDED_METADATA_MEMBER}' is not a regular file."
                        )
                        continue
                    if member.size > _MAX_EMBEDDED_METADATA_BYTES:
                        issues.append(f"Embedded '{_EMBEDDED_METADATA_MEMBER}' exceeds size limit.")
                        continue
                    extracted_meta = tar.extractfile(member)
                    if extracted_meta is None:
                        issues.append(
                            f"Could not read archive member '{_EMBEDDED_METADATA_MEMBER}'."
                        )
                        continue
                    chunks: list[bytes] = []
                    meta_bytes_read = 0
                    with extracted_meta:
                        while chunk := extracted_meta.read(_HASH_CHUNK_BYTES):
                            actual_streamed_bytes += len(chunk)
                            meta_bytes_read += len(chunk)
                            if actual_streamed_bytes > byte_limit:
                                issues.append(
                                    "Archive exceeds maximum uncompressed byte limit "
                                    f"({byte_limit} bytes)."
                                )
                                return False, None, None, {}, issues
                            if meta_bytes_read > _MAX_EMBEDDED_METADATA_BYTES:
                                issues.append(
                                    f"Embedded '{_EMBEDDED_METADATA_MEMBER}' exceeds size limit."
                                )
                                break
                            chunks.append(chunk)
                    if meta_bytes_read <= _MAX_EMBEDDED_METADATA_BYTES:
                        try:
                            raw_meta = b"".join(chunks).decode("utf-8")
                            embedded_metadata = CacheEntryMetadata.model_validate_json(raw_meta)
                        except (UnicodeDecodeError, ValidationError, ValueError) as exc:
                            issues.append(
                                f"Embedded '{_EMBEDDED_METADATA_MEMBER}' is invalid: {exc}"
                            )
    except (tarfile.TarError, OSError, EOFError, zlib.error) as exc:
        return (
            False,
            None,
            None,
            {},
            [f"Archive cannot be opened or read as a valid .tar.gz: {exc}"],
        )

    if not binary_seen:
        issues.append(f"Archive is missing required binary member '{_REQUIRED_BINARY_MEMBER}'.")

    return len(issues) == 0, binary_sha256, embedded_metadata, shared_lib_sha256s, issues


def inspect_archive_safety_and_binary_hash(
    archive_path: Path,
    *,
    max_members: int | None = None,
    max_total_bytes: int | None = None,
) -> tuple[bool, str | None, list[str]]:
    """Inspect a `.tar.gz` archive in-memory for path/type/bomb safety and hash `bin/llama-server`.

    Never extracts files to disk. Rejects absolute paths, `..` traversal, symlinks,
    hardlinks, device nodes, FIFOs, decompression bombs, and missing/non-regular `bin/llama-server`.
    """
    is_safe, binary_sha256, _embedded_meta, _shared_libs, issues = _inspect_archive_details(
        archive_path,
        max_members=max_members,
        max_total_bytes=max_total_bytes,
    )
    return is_safe, binary_sha256, issues


def _created_at_sort_key(entry: CacheEntryMetadata) -> tuple[float, str]:
    ts = (
        entry.created_at.timestamp()
        if entry.created_at.tzinfo is not None
        else entry.created_at.replace(tzinfo=UTC).timestamp()
    )
    return (ts, entry.build_id)


def _write_text_atomic(target: Path, content: str) -> None:
    ensure_secure_dir(target.parent)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _copy_file_atomic(src: Path, dst: Path) -> None:
    ensure_secure_dir(dst.parent)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dst.parent,
            prefix=f".{dst.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            with src.open("rb") as reader:
                while chunk := reader.read(_HASH_CHUNK_BYTES):
                    tmp.write(chunk)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, dst)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _validate_entry_policy(
    entry: CacheEntryMetadata,
    *,
    expected_build_id: str | None = None,
    embedded_metadata: CacheEntryMetadata | None = None,
    actual_shared_lib_sha256s: dict[str, str] | None = None,
    require_embedded_metadata: bool = False,
) -> list[str]:
    """Validate pinned commit, profile version, smoke test, build_id, and embedded manifest."""
    reasons: list[str] = []
    if expected_build_id is not None and entry.build_id != expected_build_id:
        reasons.append(
            f"Metadata build_id ({entry.build_id!r}) does not match directory "
            f"({expected_build_id!r})."
        )
    if entry.profile.build_profile_version != BUILD_PROFILE_VERSION:
        reasons.append(
            f"build_profile_version mismatch: got {entry.profile.build_profile_version}, "
            f"expected {BUILD_PROFILE_VERSION}."
        )
    if entry.profile.llama_cpp_commit != PINNED_LLAMA_CPP_COMMIT:
        reasons.append(
            f"llama_cpp_commit mismatch: got {entry.profile.llama_cpp_commit}, "
            f"expected pinned {PINNED_LLAMA_CPP_COMMIT}."
        )
    if entry.smoke_test_passed is not True:
        reasons.append("Cached build smoke_test_passed is False; untested builds are rejected.")
    if (
        actual_shared_lib_sha256s is not None
        and actual_shared_lib_sha256s != entry.shared_lib_sha256s
    ):
        reasons.append("Archive shared library SHA-256 digests do not match cached entry.")
    if require_embedded_metadata and embedded_metadata is None:
        reasons.append(f"Archive is missing required embedded '{_EMBEDDED_METADATA_MEMBER}'.")
    if embedded_metadata is not None:
        if embedded_metadata.build_id != entry.build_id:
            reasons.append(
                f"Embedded metadata build_id ({embedded_metadata.build_id!r}) does not match "
                f"{entry.build_id!r}."
            )
        if embedded_metadata.binary_sha256 != entry.binary_sha256:
            reasons.append(
                "Embedded metadata binary_sha256 does not match cached entry binary_sha256."
            )
        if embedded_metadata.shared_lib_sha256s != entry.shared_lib_sha256s:
            reasons.append("Embedded metadata shared_lib_sha256s does not match cached entry.")
        if embedded_metadata.smoke_test_passed is not True:
            reasons.append("Embedded metadata smoke_test_passed is False.")
        if embedded_metadata.profile != entry.profile:
            reasons.append("Embedded metadata build profile does not match cached entry profile.")
        if (
            embedded_metadata.archive_sha256
            and embedded_metadata.archive_sha256 != entry.archive_sha256
        ):
            reasons.append(
                "Embedded metadata archive_sha256 does not match cached entry archive_sha256."
            )
    return reasons


class BuildCacheStore:
    """Locked, permission-hardened local cache store for compiled `llama.cpp` builds."""

    def __init__(self, cache_dir: Path, logger: logging.Logger | None = None) -> None:
        self.cache_dir = cache_dir
        self.builds_dir = cache_dir / "builds"
        self.lock_file = self.builds_dir / ".cache.lock"
        self._logger = logger or logging.getLogger(__name__)

    def _acquire_lock(self) -> FileLock:
        ensure_secure_dir(self.cache_dir)
        ensure_secure_dir(self.builds_dir)
        return FileLock(str(self.lock_file))

    def _build_dir(self, build_id: str) -> Path:
        safe_id = validate_build_id(build_id)
        return self.builds_dir / safe_id

    def archive_path_for(self, entry: CacheEntryMetadata) -> Path:
        """Return the local archive path for a cached build entry."""
        safe_id = validate_build_id(entry.build_id)
        safe_filename = _validate_archive_filename(entry.archive_filename)
        return self.builds_dir / safe_id / safe_filename

    def _read_metadata_file(self, metadata_path: Path) -> CacheEntryMetadata:
        raw = metadata_path.read_text(encoding="utf-8")
        return CacheEntryMetadata.model_validate_json(raw)

    def list_builds(self) -> list[CacheEntryMetadata]:
        """Return all readable cached builds sorted newest `created_at` first."""
        with self._acquire_lock():
            entries: list[CacheEntryMetadata] = []
            if not self.builds_dir.exists():
                return entries
            for child in self.builds_dir.iterdir():
                if child.is_symlink() or not child.is_dir() or child.name.startswith("."):
                    continue
                try:
                    validate_build_id(child.name)
                except InvalidInputError as exc:
                    self._logger.warning(
                        "Skipping invalid cache directory '%s': %s",
                        child.name,
                        exc.summary,
                    )
                    continue
                metadata_path = child / _METADATA_FILENAME
                if not metadata_path.is_file():
                    self._logger.warning(
                        "Skipping cache directory '%s': missing %s.",
                        child.name,
                        _METADATA_FILENAME,
                    )
                    continue
                try:
                    entry = self._read_metadata_file(metadata_path)
                except (OSError, ValidationError, ValueError) as exc:
                    self._logger.warning(
                        "Skipping corrupt cache metadata in '%s': %s",
                        child.name,
                        exc,
                    )
                    continue
                if entry.build_id != child.name:
                    self._logger.warning(
                        "Skipping aliased cache directory '%s': metadata build_id %r != %r.",
                        child.name,
                        entry.build_id,
                        child.name,
                    )
                    continue
                entries.append(entry)
            entries.sort(key=_created_at_sort_key, reverse=True)
            return entries

    def get_build(self, build_id: str) -> CacheEntryMetadata | None:
        """Return metadata for `build_id` if present, or `None` if absent."""
        build_dir = self._build_dir(build_id)
        with self._acquire_lock():
            metadata_path = build_dir / _METADATA_FILENAME
            if not metadata_path.exists():
                return None
            try:
                return self._read_metadata_file(metadata_path)
            except (OSError, ValidationError, ValueError) as exc:
                raise CacheCorruptError(
                    summary=f"Cached build metadata for '{build_id}' is corrupted or unreadable.",
                    cause=str(exc),
                ) from exc

    def check_compatibility(
        self,
        entry: CacheEntryMetadata,
        runtime_info: RuntimeEnvironmentInfo,
    ) -> CompatibilityResult:
        """Evaluate whether a cached build is compatible with the target Colab runtime."""
        reasons: list[str] = []
        profile = entry.profile

        # 1. Build profile version
        if profile.build_profile_version != BUILD_PROFILE_VERSION:
            reasons.append(
                f"build_profile_version mismatch: build has {profile.build_profile_version}, "
                f"expected {BUILD_PROFILE_VERSION}."
            )

        # 2. Pinned llama.cpp revision
        if profile.llama_cpp_commit != PINNED_LLAMA_CPP_COMMIT:
            reasons.append(
                f"llama_cpp_commit mismatch: build has {profile.llama_cpp_commit}, "
                f"expected pinned {PINNED_LLAMA_CPP_COMMIT}."
            )

        # 3. GPU architecture / compute capability
        if profile.cuda_arch != runtime_info.cuda_arch:
            reasons.append(
                f"cuda_arch mismatch: build targeted {profile.cuda_arch}, "
                f"runtime has {runtime_info.cuda_arch}."
            )
        if profile.gpu_compute_capability != runtime_info.gpu_compute_capability:
            reasons.append(
                f"gpu_compute_capability mismatch: build targeted "
                f"{profile.gpu_compute_capability}, runtime has "
                f"{runtime_info.gpu_compute_capability}."
            )

        # 4. CUDA version compatibility (same major, runtime minor >= build minor)
        try:
            build_cuda = Version(profile.cuda_version)
            runtime_cuda = Version(runtime_info.cuda_version)
        except InvalidVersion as exc:
            reasons.append(
                f"Unparseable CUDA version (build={profile.cuda_version!r}, "
                f"runtime={runtime_info.cuda_version!r}): {exc}."
            )
        else:
            if runtime_cuda.major != build_cuda.major:
                reasons.append(
                    f"CUDA major version mismatch: build used CUDA {profile.cuda_version}, "
                    f"runtime has CUDA {runtime_info.cuda_version}."
                )
            elif runtime_cuda.minor < build_cuda.minor:
                reasons.append(
                    f"Runtime CUDA minor version is older than build: build used CUDA "
                    f"{profile.cuda_version}, runtime has CUDA {runtime_info.cuda_version}."
                )

        # 5. glibc compatibility (when both recorded: runtime >= build)
        if profile.glibc_version and runtime_info.glibc_version:
            try:
                build_glibc = Version(profile.glibc_version)
                runtime_glibc = Version(runtime_info.glibc_version)
            except InvalidVersion as exc:
                reasons.append(
                    f"Unparseable glibc version (build={profile.glibc_version!r}, "
                    f"runtime={runtime_info.glibc_version!r}): {exc}."
                )
            else:
                if runtime_glibc < build_glibc:
                    reasons.append(
                        f"Runtime glibc is older than build: build required glibc "
                        f"{profile.glibc_version}, runtime has glibc "
                        f"{runtime_info.glibc_version}."
                    )

        # 6. Smoke test must have passed
        if entry.smoke_test_passed is not True:
            reasons.append("Cached build did not pass its build-time smoke test.")

        return CompatibilityResult(compatible=len(reasons) == 0, reasons=reasons)

    def find_compatible_builds(
        self,
        runtime_info: RuntimeEnvironmentInfo,
    ) -> list[tuple[CacheEntryMetadata, CompatibilityResult]]:
        """Evaluate all cached builds against `runtime_info`, compatible first then newest."""
        builds = self.list_builds()
        evaluated = [(entry, self.check_compatibility(entry, runtime_info)) for entry in builds]
        evaluated.sort(key=lambda item: not item[1].compatible)
        return evaluated

    def _verify_build_unlocked(self, build_id: str) -> CacheVerificationResult:
        build_dir = self.builds_dir / build_id
        if build_dir.is_symlink():
            return CacheVerificationResult(
                build_id=build_id,
                valid=False,
                reasons=[f"Refusing symlinked cache directory '{build_id}'."],
                entry=None,
            )
        if not build_dir.is_dir():
            return CacheVerificationResult(
                build_id=build_id,
                valid=False,
                reasons=[f"Cached build directory for '{build_id}' does not exist."],
                entry=None,
            )

        metadata_path = build_dir / _METADATA_FILENAME
        if metadata_path.is_symlink():
            return CacheVerificationResult(
                build_id=build_id,
                valid=False,
                reasons=[f"Refusing symlinked {_METADATA_FILENAME} in build '{build_id}'."],
                entry=None,
            )
        if not metadata_path.is_file():
            return CacheVerificationResult(
                build_id=build_id,
                valid=False,
                reasons=[f"Missing {_METADATA_FILENAME} in build '{build_id}'."],
                entry=None,
            )

        try:
            entry = self._read_metadata_file(metadata_path)
        except (OSError, ValidationError, ValueError) as exc:
            return CacheVerificationResult(
                build_id=build_id,
                valid=False,
                reasons=[f"Corrupted {_METADATA_FILENAME}: {exc}"],
                entry=None,
            )

        reasons: list[str] = []
        try:
            archive_filename = _validate_archive_filename(entry.archive_filename)
        except InvalidInputError as exc:
            reasons.extend(_validate_entry_policy(entry, expected_build_id=build_id))
            reasons.append(exc.summary)
            return CacheVerificationResult(
                build_id=build_id,
                valid=False,
                reasons=reasons,
                entry=entry,
            )

        archive_path = build_dir / archive_filename
        if not archive_path.is_file() or archive_path.is_symlink():
            reasons.extend(_validate_entry_policy(entry, expected_build_id=build_id))
            reasons.append(f"Archive file '{archive_filename}' is missing.")
            return CacheVerificationResult(
                build_id=build_id,
                valid=False,
                reasons=reasons,
                entry=entry,
            )

        actual_size = archive_path.stat().st_size
        if actual_size != entry.archive_size_bytes:
            reasons.append(
                f"Archive size mismatch: expected {entry.archive_size_bytes} bytes, "
                f"found {actual_size} bytes."
            )

        actual_archive_sha = compute_file_sha256(archive_path)
        if actual_archive_sha != entry.archive_sha256:
            reasons.append(
                f"Archive SHA-256 mismatch: expected {entry.archive_sha256}, "
                f"got {actual_archive_sha}."
            )

        (
            is_safe,
            actual_binary_sha,
            embedded_meta,
            actual_shared_lib_sha256s,
            safety_issues,
        ) = _inspect_archive_details(archive_path)
        if not is_safe:
            reasons.extend(safety_issues)
        if actual_binary_sha is not None and actual_binary_sha != entry.binary_sha256:
            reasons.append(
                f"Binary '{_REQUIRED_BINARY_MEMBER}' SHA-256 mismatch: "
                f"expected {entry.binary_sha256}, got {actual_binary_sha}."
            )
        reasons.extend(
            _validate_entry_policy(
                entry,
                expected_build_id=build_id,
                embedded_metadata=embedded_meta,
                actual_shared_lib_sha256s=actual_shared_lib_sha256s,
                require_embedded_metadata=True,
            )
        )

        return CacheVerificationResult(
            build_id=build_id,
            valid=len(reasons) == 0,
            reasons=reasons,
            entry=entry,
        )

    def verify_build(self, build_id: str) -> CacheVerificationResult:
        """Verify metadata, archive hash/size, archive safety, binary hash, and profile pinning."""
        safe_id = validate_build_id(build_id)
        with self._acquire_lock():
            return self._verify_build_unlocked(safe_id)

    def verify_all(self) -> list[CacheVerificationResult]:
        """Scan and verify every build subdirectory, including ones with corrupted metadata."""
        with self._acquire_lock():
            if not self.builds_dir.exists():
                return []
            results: list[CacheVerificationResult] = []
            for child in sorted(self.builds_dir.iterdir(), key=lambda p: p.name):
                if child.name.startswith("."):
                    continue
                if child.is_symlink():
                    results.append(
                        CacheVerificationResult(
                            build_id=child.name,
                            valid=False,
                            reasons=[f"Refusing symlinked cache directory '{child.name}'."],
                            entry=None,
                        )
                    )
                    continue
                if not child.is_dir():
                    continue
                try:
                    safe_id = validate_build_id(child.name)
                except InvalidInputError as exc:
                    results.append(
                        CacheVerificationResult(
                            build_id=child.name,
                            valid=False,
                            reasons=[exc.summary],
                            entry=None,
                        )
                    )
                    continue
                results.append(self._verify_build_unlocked(safe_id))
            return results

    def store_build(
        self,
        archive_path: Path,
        metadata: CacheEntryMetadata,
    ) -> CacheEntryMetadata:
        """Verify an archive thoroughly before storing it atomically into the local cache."""
        safe_id = validate_build_id(metadata.build_id)
        safe_filename = _validate_archive_filename(metadata.archive_filename)

        if not archive_path.is_file():
            raise CacheCorruptError(
                summary=f"Cannot store build '{safe_id}': archive file does not exist.",
                cause=f"Missing archive at {archive_path}.",
            )

        actual_size = archive_path.stat().st_size
        if actual_size != metadata.archive_size_bytes:
            raise CacheCorruptError(
                summary=f"Refusing to cache build '{safe_id}': archive size mismatch.",
                cause=(f"Expected {metadata.archive_size_bytes} bytes, got {actual_size} bytes."),
            )

        actual_archive_sha = compute_file_sha256(archive_path)
        if actual_archive_sha != metadata.archive_sha256:
            raise CacheCorruptError(
                summary=f"Refusing to cache build '{safe_id}': archive SHA-256 mismatch.",
                cause=(f"Expected {metadata.archive_sha256}, got {actual_archive_sha}."),
            )

        (
            is_safe,
            actual_binary_sha,
            embedded_meta,
            actual_shared_lib_sha256s,
            safety_issues,
        ) = _inspect_archive_details(archive_path)
        if not is_safe:
            raise CacheCorruptError(
                summary=f"Refusing to cache build '{safe_id}': archive failed safety inspection.",
                cause="; ".join(safety_issues),
            )
        if actual_binary_sha != metadata.binary_sha256:
            raise CacheCorruptError(
                summary=(
                    f"Refusing to cache build '{safe_id}': "
                    f"'{_REQUIRED_BINARY_MEMBER}' SHA-256 mismatch."
                ),
                cause=(f"Expected {metadata.binary_sha256}, got {actual_binary_sha}."),
            )
        policy_reasons = _validate_entry_policy(
            metadata,
            expected_build_id=safe_id,
            embedded_metadata=embedded_meta,
            actual_shared_lib_sha256s=actual_shared_lib_sha256s,
            require_embedded_metadata=True,
        )
        if policy_reasons:
            raise CacheCorruptError(
                summary=f"Refusing to cache build '{safe_id}': metadata failed policy validation.",
                cause="; ".join(policy_reasons),
            )

        verified_entry = metadata.model_copy(update={"verified_at": datetime.now(UTC)})

        with self._acquire_lock():
            build_dir = self.builds_dir / safe_id
            ensure_secure_dir(build_dir)
            target_archive = build_dir / safe_filename
            target_metadata = build_dir / _METADATA_FILENAME
            _copy_file_atomic(archive_path, target_archive)
            _write_text_atomic(target_metadata, verified_entry.model_dump_json(indent=2) + "\n")
            return verified_entry

    def delete_build(self, build_id: str) -> bool:
        """Delete a cached build directory under lock. Returns True if deleted, else False."""
        build_dir = self._build_dir(build_id)
        with self._acquire_lock():
            if build_dir.is_symlink():
                raise CacheCorruptError(
                    summary=f"Refusing to delete symlinked cache directory '{build_id}'.",
                    cause=f"Cache path {build_dir} is a symbolic link.",
                )
            if not build_dir.exists():
                return False
            shutil.rmtree(build_dir)
            return True

    def record_drive_upload(
        self,
        build_id: str,
        remote_path: str,
        sha256: str,
    ) -> CacheEntryMetadata:
        """Atomically record verified Google Drive upload metadata for a cached build."""
        build_dir = self._build_dir(build_id)
        with self._acquire_lock():
            metadata_path = build_dir / _METADATA_FILENAME
            if not metadata_path.is_file():
                raise CacheCorruptError(
                    summary=f"Cannot record Drive upload: cached build '{build_id}' not found.",
                    cause=f"Missing {metadata_path}.",
                )
            try:
                entry = self._read_metadata_file(metadata_path)
            except (OSError, ValidationError, ValueError) as exc:
                raise CacheCorruptError(
                    summary=f"Cannot record Drive upload: metadata for '{build_id}' is corrupt.",
                    cause=str(exc),
                ) from exc
            updated = entry.model_copy(
                update={
                    "drive_remote_path": remote_path,
                    "drive_sha256": sha256,
                }
            )
            _write_text_atomic(metadata_path, updated.model_dump_json(indent=2) + "\n")
            return updated
