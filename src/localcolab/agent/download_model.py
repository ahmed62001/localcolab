"""In-Colab GGUF model downloader, integrity verifier, and async job manager."""

from __future__ import annotations

import hashlib
import hmac
import http.client
import ipaddress
import logging
import os
import re
import shutil
import struct
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import SplitResult, urlsplit

from localcolab.errors import (
    GatedModelAccessError,
    InsufficientResourcesError,
    InvalidInputError,
    LocalColabError,
    ModelDownloadError,
)
from localcolab.protocol import (
    DownloadJobState,
    ModelDownloadManifest,
    ModelDownloadStatus,
)

_CHUNK_SIZE = 65536
_DEFAULT_DISK_HEADROOM_BYTES = 512 * 1024 * 1024
_DEFAULT_REQUEST_TIMEOUT_SECONDS = 60.0
_GGUF_MAGIC = b"GGUF"
_GGUF_HEADER_MIN_BYTES = 24
_GGUF_SUPPORTED_VERSIONS = frozenset({1, 2, 3})
_DOWNLOAD_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_LOGGER = logging.getLogger(__name__)


class _DownloadCancelledError(ModelDownloadError):
    """Internal error raised when an active download job is cancelled during cleanup."""


def is_colab_runtime() -> bool:
    """Return True when running inside a Google Colab runtime environment."""
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        return True
    return Path("/content").is_dir() and Path("/usr/local/cuda").exists()


def assert_colab_download_environment(*, allow_non_colab_for_tests: bool = False) -> None:
    """Ensure model downloads only run inside a Google Colab runtime in normal flow."""
    if allow_non_colab_for_tests:
        return
    if not is_colab_runtime():
        raise ModelDownloadError(
            summary="Refusing to download GGUF model files outside a Google Colab runtime.",
            cause="LocalColab downloads models inside Colab, never onto the user's local device.",
            suggested_fix=(
                "Start a Colab runtime via LocalColab so the in-Colab Agent performs the download."
            ),
            runtime_may_be_active=False,
        )


def _redact_secret(text: str, secret: str | None) -> str:
    """Strip any secret token value from diagnostic text."""
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def _validate_download_id(download_id: str) -> str:
    if (
        not isinstance(download_id, str)
        or not download_id
        or download_id in {".", ".."}
        or not _DOWNLOAD_ID_RE.fullmatch(download_id)
    ):
        raise InvalidInputError(
            summary=f"Invalid download_id {download_id!r}.",
            suggested_fix="Provide a non-empty download_id matching [A-Za-z0-9._-]+.",
        )
    return download_id


def _resolve_safe_relative_dest(target_dir: Path, relative_dest: str) -> Path:
    """Validate that `relative_dest` is a safe relative path staying inside `target_dir`."""
    if not isinstance(relative_dest, str) or not relative_dest:
        raise InvalidInputError(
            summary="Download file destination path must be a non-empty relative path.",
            suggested_fix="Provide valid relative paths in the model download manifest.",
        )
    if (
        "\x00" in relative_dest
        or "\\" in relative_dest
        or relative_dest.startswith("/")
        or any(
            ord(ch) < 32 or ord(ch) == 0x7F or 0x80 <= ord(ch) <= 0x9F or ch in {"\u2028", "\u2029"}
            for ch in relative_dest
        )
    ):
        raise InvalidInputError(
            summary=f"Unsafe relative destination path {relative_dest!r}.",
            cause="Absolute paths, backslashes, and control/null characters are forbidden.",
            suggested_fix="Provide relative POSIX paths inside the model directory.",
        )
    posix_path = PurePosixPath(relative_dest)
    if posix_path.is_absolute():
        raise InvalidInputError(
            summary=f"Unsafe absolute destination path {relative_dest!r}.",
            suggested_fix="Provide relative paths inside the model directory.",
        )
    raw_segments = relative_dest.split("/")
    if any(seg in {"", ".", ".."} for seg in raw_segments):
        raise InvalidInputError(
            summary=f"Path traversal or empty segment in destination {relative_dest!r}.",
            cause="Relative destination must not contain '.', '..', or empty segments.",
            suggested_fix="Provide clean relative paths inside the model directory.",
        )

    target_root = target_dir.resolve()
    candidate = (target_root / relative_dest).resolve()
    if candidate == target_root or target_root not in candidate.parents:
        raise InvalidInputError(
            summary=f"Destination path {relative_dest!r} escapes model directory.",
            cause=f"Resolved path {candidate} is outside {target_root}.",
            suggested_fix="Ensure all manifest destinations remain within the model directory.",
        )
    return candidate


def _is_loopback_host(host: str) -> bool:
    normalized = host.strip().lower().strip("[]")
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _origin_tuple(parsed: SplitResult) -> tuple[str, str, int]:
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    return (scheme, host, port)


class _SafeDownloadRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTPS->HTTP downgrades / userinfo and strip Authorization cross-origin."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        old_parsed = urlsplit(req.full_url)
        new_parsed = urlsplit(newurl)
        old_scheme = old_parsed.scheme.lower()
        new_scheme = new_parsed.scheme.lower()
        new_host = (new_parsed.hostname or "").lower()

        if new_scheme not in {"https", "http"} or not new_parsed.netloc or not new_host:
            raise urllib.error.URLError(
                f"Blocked redirect to unsupported URL scheme {new_scheme!r}."
            )
        if (
            "@" in new_parsed.netloc
            or new_parsed.username is not None
            or new_parsed.password is not None
        ):
            raise urllib.error.URLError("Blocked redirect containing URL userinfo.")
        if old_scheme == "https" and new_scheme != "https":
            raise urllib.error.URLError(
                f"Blocked HTTPS-to-{new_scheme.upper()} redirect downgrade."
            )
        if new_scheme != "https" and not _is_loopback_host(new_host):
            raise urllib.error.URLError(
                f"Blocked cleartext {new_scheme}:// redirect to non-loopback host {new_host!r}."
            )

        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None

        if _origin_tuple(old_parsed) != _origin_tuple(new_parsed):
            for hdr_dict in (new_req.headers, new_req.unredirected_hdrs):
                for key in [k for k in hdr_dict if k.lower() == "authorization"]:
                    hdr_dict.pop(key, None)
        return new_req


def _is_stdlib_urlopen() -> bool:
    fn = urllib.request.urlopen
    return (
        getattr(fn, "__module__", None) == "urllib.request"
        and getattr(fn, "__qualname__", None) == "urlopen"
    )


def _open_download_request(req: urllib.request.Request, *, timeout: float) -> Any:
    if not _is_stdlib_urlopen():
        return urllib.request.urlopen(req, timeout=timeout)
    opener = urllib.request.build_opener(_SafeDownloadRedirectHandler())
    return opener.open(req, timeout=timeout)


def _validate_download_url(url: str) -> str:
    """Validate that the download URL uses HTTPS (or loopback HTTP) without userinfo."""
    if not isinstance(url, str) or not url.strip():
        raise InvalidInputError(
            summary="Download file URL must not be empty.",
            suggested_fix="Provide a valid https:// URL in the download manifest.",
        )
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme not in {"http", "https"} or not parsed.netloc or not host:
        raise InvalidInputError(
            summary=f"Unsupported download URL scheme for {url!r}.",
            cause="Only https:// model download URLs (or loopback http:// in tests) are permitted.",
            suggested_fix="Use an https:// Hugging Face file URL.",
        )
    if "@" in parsed.netloc or parsed.username is not None or parsed.password is not None:
        raise InvalidInputError(
            summary="Download URL must not embed credentials.",
            cause="Userinfo in download URLs is forbidden.",
            suggested_fix="Pass Hugging Face tokens via the Authorization header only.",
        )
    if scheme != "https" and not _is_loopback_host(host):
        raise InvalidInputError(
            summary=f"Cleartext http:// download URL is forbidden for non-loopback host {host!r}.",
            cause="Only https:// URLs are permitted for remote model downloads.",
            suggested_fix="Use an https:// Hugging Face file URL.",
        )
    return url


def _find_existing_probe_path(path: Path) -> Path:
    """Walk up from `path` to find the nearest existing directory for disk usage checks."""
    candidate = path
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            break
        candidate = parent
    return candidate


def _check_disk_space(
    manifest: ModelDownloadManifest,
    models_root: Path,
    disk_path: Path | None,
) -> int:
    """Verify sufficient free disk space exists for `manifest` plus safety headroom."""
    expected_total = max(
        max(0, manifest.total_size_bytes),
        sum(max(0, item.expected_size_bytes) for item in manifest.files),
    )
    required_bytes = expected_total + _DEFAULT_DISK_HEADROOM_BYTES
    probe_target = _find_existing_probe_path(disk_path if disk_path is not None else models_root)
    usage = shutil.disk_usage(probe_target)
    if usage.free < required_bytes:
        free_mib = usage.free // (1024 * 1024)
        required_mib = (required_bytes + (1024 * 1024) - 1) // (1024 * 1024)
        raise InsufficientResourcesError(
            summary="Insufficient disk space in Colab runtime to download the selected model.",
            cause=(
                f"Available disk space is {free_mib} MiB, but {required_mib} MiB is required "
                f"(including 512 MiB headroom)."
            ),
            suggested_fix=(
                "Select a smaller model or quantization, or free disk space in the Colab runtime."
            ),
            runtime_may_be_active=True,
        )
    return expected_total


def cleanup_model_dir(target_dir: Path) -> None:
    """Remove a model download directory (or stale symlink/file) cleanly."""
    if target_dir.is_symlink() or target_dir.is_file():
        target_dir.unlink(missing_ok=True)
    elif target_dir.exists():
        shutil.rmtree(target_dir)


def _safe_cleanup_dir(target_dir: Path) -> None:
    """Best-effort cleanup used inside failure handlers so original errors are preserved."""
    try:
        cleanup_model_dir(target_dir)
    except OSError:
        pass


def _parse_content_length(raw_value: str | None) -> int | None:
    if raw_value is None:
        return None
    stripped = raw_value.strip()
    if not stripped:
        return None
    try:
        parsed = int(stripped)
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


def _compute_speed(downloaded_bytes: int, elapsed_seconds: float) -> float:
    if downloaded_bytes <= 0 or elapsed_seconds <= 0.0:
        return 0.0
    return downloaded_bytes / elapsed_seconds


def _validate_gguf_header(relative_dest: str, header_prefix: bytes) -> None:
    """Validate `.gguf` extension, 24-byte header length, magic bytes, and version in {1,2,3}."""
    if not relative_dest.lower().endswith(".gguf"):
        raise ModelDownloadError(
            summary=f"Invalid model file extension for {relative_dest}.",
            cause="Only .gguf model files are permitted.",
            runtime_may_be_active=True,
        )
    if len(header_prefix) < _GGUF_HEADER_MIN_BYTES or header_prefix[:4] != _GGUF_MAGIC:
        raise ModelDownloadError(
            summary=f"Invalid GGUF file header for {relative_dest}.",
            cause=(
                f"Downloaded GGUF file must be at least {_GGUF_HEADER_MIN_BYTES} bytes "
                "and start with 'GGUF' magic bytes."
            ),
            runtime_may_be_active=True,
        )
    (version,) = struct.unpack_from("<I", header_prefix, 4)
    if version not in _GGUF_SUPPORTED_VERSIONS:
        raise ModelDownloadError(
            summary=f"Unsupported GGUF format version {version} in {relative_dest}.",
            cause=(
                f"Expected GGUF header version in {sorted(_GGUF_SUPPORTED_VERSIONS)}, "
                f"got {version}."
            ),
            runtime_may_be_active=True,
        )


def _download_model_files_impl(
    manifest: ModelDownloadManifest,
    models_root: Path,
    *,
    hf_token: str | None = None,
    allow_non_colab_for_tests: bool = False,
    on_progress: Callable[[ModelDownloadStatus], None] | None = None,
    disk_path: Path | None = None,
    cancel_event: threading.Event | None = None,
) -> ModelDownloadStatus:
    assert_colab_download_environment(allow_non_colab_for_tests=allow_non_colab_for_tests)
    download_id = _validate_download_id(manifest.download_id)

    if not manifest.files:
        raise InvalidInputError(
            summary="Model download manifest contains no files.",
            suggested_fix="Provide at least one file in ModelDownloadManifest.files.",
        )
    if manifest.total_size_bytes < 0:
        raise InvalidInputError(
            summary=f"Invalid negative total_size_bytes ({manifest.total_size_bytes}) in manifest.",
            suggested_fix="Provide a non-negative total_size_bytes in ModelDownloadManifest.",
        )

    target_dir = models_root / download_id

    resolved_specs: list[tuple[Path, str, str, int, str | None]] = []
    seen_dests: set[Path] = set()
    rel_to_dest: dict[str, Path] = {}
    for file_spec in manifest.files:
        if file_spec.expected_size_bytes < 0:
            raise InvalidInputError(
                summary=(
                    f"Invalid negative expected_size_bytes ({file_spec.expected_size_bytes}) "
                    f"for {file_spec.relative_dest!r}."
                ),
                suggested_fix="Provide a non-negative expected_size_bytes in DownloadFileSpec.",
            )
        if not file_spec.relative_dest.lower().endswith(".gguf"):
            raise InvalidInputError(
                summary=f"Invalid model file extension for {file_spec.relative_dest!r}.",
                cause="Only .gguf model files are permitted in download manifests.",
                suggested_fix="Ensure every manifest destination ends with .gguf.",
            )
        dest_path = _resolve_safe_relative_dest(target_dir, file_spec.relative_dest)
        if dest_path in seen_dests:
            raise InvalidInputError(
                summary=f"Duplicate destination path {file_spec.relative_dest!r} in manifest.",
                suggested_fix="Ensure every file in the manifest has a unique relative_dest.",
            )
        url = _validate_download_url(file_spec.url)
        seen_dests.add(dest_path)
        rel_to_dest[file_spec.relative_dest] = dest_path
        resolved_specs.append(
            (
                dest_path,
                file_spec.relative_dest,
                url,
                file_spec.expected_size_bytes,
                file_spec.expected_sha256,
            )
        )

    primary_dest = _resolve_safe_relative_dest(target_dir, manifest.primary_file_relative_path)
    if manifest.primary_file_relative_path not in rel_to_dest:
        raise InvalidInputError(
            summary=(
                f"Primary model file {manifest.primary_file_relative_path!r} is missing from "
                "manifest files."
            ),
            suggested_fix="Include primary_file_relative_path in ModelDownloadManifest.files.",
        )

    mmproj_dest: Path | None = None
    if manifest.mmproj_relative_path is not None:
        mmproj_dest = _resolve_safe_relative_dest(target_dir, manifest.mmproj_relative_path)
        if manifest.mmproj_relative_path not in rel_to_dest:
            raise InvalidInputError(
                summary=(
                    f"Multimodal projector {manifest.mmproj_relative_path!r} is missing from "
                    "manifest files."
                ),
                suggested_fix="Include mmproj_relative_path in ModelDownloadManifest.files.",
            )

    expected_total_bytes = _check_disk_space(manifest, models_root, disk_path)

    # No inter-session model cache in v1: start completely clean in target_dir.
    cleanup_model_dir(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    started_monotonic = time.monotonic()
    total_files = len(resolved_specs)
    completed_files = 0
    total_downloaded_bytes = 0
    verified_files: list[str] = []

    def _emit_running(current_file: str) -> None:
        if on_progress is None:
            return
        elapsed = max(0.0, time.monotonic() - started_monotonic)
        on_progress(
            ModelDownloadStatus(
                download_id=download_id,
                state=DownloadJobState.RUNNING,
                current_file=current_file,
                completed_files=completed_files,
                total_files=total_files,
                downloaded_bytes=total_downloaded_bytes,
                total_bytes=expected_total_bytes,
                speed_bytes_per_sec=_compute_speed(total_downloaded_bytes, elapsed),
                elapsed_seconds=elapsed,
                model_dir=str(target_dir),
                verified_files=list(verified_files),
            )
        )

    def _check_cancelled() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise _DownloadCancelledError(
                summary="Model download was cancelled.",
                cause="Cleanup requested while download was in progress.",
                runtime_may_be_active=True,
            )

    headers: dict[str, str] = {"User-Agent": "localcolab-agent"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    current_part_path: Path | None = None
    try:
        for dest_path, relative_dest, url, expected_size_bytes, expected_sha256 in resolved_specs:
            _check_cancelled()
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            part_path: Path | None = None
            current_part_path = None

            _emit_running(relative_dest)

            req = urllib.request.Request(url, headers=dict(headers), method="GET")
            hasher = hashlib.sha256()
            file_downloaded_bytes = 0
            magic_prefix = bytearray()
            content_length: int | None = None

            try:
                with _open_download_request(
                    req, timeout=_DEFAULT_REQUEST_TIMEOUT_SECONDS
                ) as response:
                    content_length = _parse_content_length(response.headers.get("Content-Length"))
                    if (
                        expected_size_bytes > 0
                        and content_length is not None
                        and content_length > expected_size_bytes
                    ):
                        raise ModelDownloadError(
                            summary=f"Download stream exceeds expected size for {relative_dest}.",
                            cause=(
                                f"Server Content-Length ({content_length} bytes) exceeds "
                                f"expected_size_bytes ({expected_size_bytes} bytes)."
                            ),
                            runtime_may_be_active=True,
                        )
                    with tempfile.NamedTemporaryFile(
                        mode="wb",
                        dir=dest_path.parent,
                        prefix=f".{dest_path.name}.",
                        suffix=".part",
                        delete=False,
                    ) as out_fh:
                        part_path = Path(out_fh.name)
                        current_part_path = part_path
                        while True:
                            _check_cancelled()
                            chunk = response.read(_CHUNK_SIZE)
                            if not chunk:
                                break
                            chunk_len = len(chunk)
                            if (
                                expected_size_bytes > 0
                                and file_downloaded_bytes + chunk_len > expected_size_bytes
                            ):
                                raise ModelDownloadError(
                                    summary=(
                                        f"Downloaded stream exceeded expected size for "
                                        f"{relative_dest}."
                                    ),
                                    cause=(
                                        f"Expected {expected_size_bytes} bytes, received "
                                        f">{expected_size_bytes} bytes."
                                    ),
                                    runtime_may_be_active=True,
                                )
                            out_fh.write(chunk)
                            hasher.update(chunk)
                            if len(magic_prefix) < _GGUF_HEADER_MIN_BYTES:
                                needed = _GGUF_HEADER_MIN_BYTES - len(magic_prefix)
                                magic_prefix.extend(chunk[:needed])
                            file_downloaded_bytes += chunk_len
                            total_downloaded_bytes += chunk_len
                            _emit_running(relative_dest)
            except _DownloadCancelledError:
                raise
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403):
                    raise GatedModelAccessError(
                        summary=(
                            f"Access denied while downloading {relative_dest} (HTTP {exc.code})."
                        ),
                        cause=_redact_secret(
                            f"HTTP {exc.code} returned by model host for {relative_dest}.",
                            hf_token,
                        ),
                    ) from exc
                raise ModelDownloadError(
                    summary=f"Failed to download model file {relative_dest} (HTTP {exc.code}).",
                    cause=_redact_secret(
                        f"HTTP {exc.code} while downloading {relative_dest}.",
                        hf_token,
                    ),
                    runtime_may_be_active=True,
                ) from exc
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                TimeoutError,
                OSError,
                ValueError,
            ) as exc:
                raise ModelDownloadError(
                    summary=f"Network or I/O error while downloading {relative_dest}.",
                    cause=_redact_secret(str(exc), hf_token),
                    runtime_may_be_active=True,
                ) from exc

            if expected_size_bytes > 0 and file_downloaded_bytes != expected_size_bytes:
                raise ModelDownloadError(
                    summary=f"Downloaded size mismatch for {relative_dest}.",
                    cause=(
                        f"Expected {expected_size_bytes} bytes, received {file_downloaded_bytes} "
                        "bytes."
                    ),
                    runtime_may_be_active=True,
                )

            if content_length is not None and file_downloaded_bytes != content_length:
                raise ModelDownloadError(
                    summary=f"Truncated download stream detected for {relative_dest}.",
                    cause=(
                        f"Server Content-Length was {content_length} bytes, received "
                        f"{file_downloaded_bytes} bytes."
                    ),
                    runtime_may_be_active=True,
                )

            if expected_sha256:
                actual_sha256 = hasher.hexdigest()
                if not hmac.compare_digest(actual_sha256.lower(), expected_sha256.strip().lower()):
                    raise ModelDownloadError(
                        summary=f"SHA-256 checksum mismatch for {relative_dest}.",
                        cause=(
                            f"Expected SHA-256 {expected_sha256.strip().lower()}, "
                            f"got {actual_sha256.lower()}."
                        ),
                        runtime_may_be_active=True,
                    )

            if not expected_sha256 and expected_size_bytes == 0:
                _LOGGER.warning(
                    "Model file '%s' has no LFS SHA-256 or expected_size_bytes metadata; "
                    "relying on Content-Length and strict GGUF header checks.",
                    relative_dest,
                )

            _validate_gguf_header(relative_dest, bytes(magic_prefix))

            assert part_path is not None
            part_path.replace(dest_path)
            current_part_path = None
            completed_files += 1
            verified_files.append(relative_dest)
            _emit_running(relative_dest)

        if not primary_dest.is_file():
            raise ModelDownloadError(
                summary="Primary model file is missing after download completed.",
                cause=f"Expected file at {primary_dest}",
                runtime_may_be_active=True,
            )
        if mmproj_dest is not None and not mmproj_dest.is_file():
            raise ModelDownloadError(
                summary="Multimodal projector file is missing after download completed.",
                cause=f"Expected file at {mmproj_dest}",
                runtime_may_be_active=True,
            )
    except Exception:
        if current_part_path is not None:
            try:
                current_part_path.unlink(missing_ok=True)
            except OSError:
                pass
        _safe_cleanup_dir(target_dir)
        raise

    elapsed = max(0.0, time.monotonic() - started_monotonic)
    final_status = ModelDownloadStatus(
        download_id=download_id,
        state=DownloadJobState.DONE,
        current_file="",
        completed_files=completed_files,
        total_files=total_files,
        downloaded_bytes=total_downloaded_bytes,
        total_bytes=expected_total_bytes,
        speed_bytes_per_sec=_compute_speed(total_downloaded_bytes, elapsed),
        elapsed_seconds=elapsed,
        model_dir=str(target_dir),
        primary_model_path=str(primary_dest),
        mmproj_path=str(mmproj_dest) if mmproj_dest is not None else None,
        verified_files=verified_files,
        error_message=None,
    )
    if on_progress is not None:
        on_progress(final_status)
    return final_status


def download_model_files(
    manifest: ModelDownloadManifest,
    models_root: Path,
    *,
    hf_token: str | None = None,
    allow_non_colab_for_tests: bool = False,
    on_progress: Callable[[ModelDownloadStatus], None] | None = None,
    disk_path: Path | None = None,
) -> ModelDownloadStatus:
    """Download, verify, and atomically stage GGUF model files inside `models_root`."""
    return _download_model_files_impl(
        manifest,
        models_root,
        hf_token=hf_token,
        allow_non_colab_for_tests=allow_non_colab_for_tests,
        on_progress=on_progress,
        disk_path=disk_path,
    )


@dataclass
class _DownloadJob:
    """Internal state for a background download job (never stores secret tokens)."""

    download_id: str
    target_dir: Path
    status: ModelDownloadStatus
    cancel_event: threading.Event = field(default_factory=threading.Event)


class DownloadJobManager:
    """Thread-safe asynchronous job manager for in-Colab model downloads."""

    def __init__(
        self,
        models_root: Path,
        *,
        disk_path: Path | None = None,
    ) -> None:
        self.models_root = models_root
        self._disk_path = disk_path
        self._lock = threading.Lock()
        self._jobs: dict[str, _DownloadJob] = {}
        self._threads: dict[str, threading.Thread] = {}

    def start_download(
        self,
        manifest: ModelDownloadManifest,
        *,
        hf_token: str | None = None,
        allow_non_colab_for_tests: bool = False,
    ) -> ModelDownloadStatus:
        """Start an asynchronous model download job on a daemon thread."""
        assert_colab_download_environment(allow_non_colab_for_tests=allow_non_colab_for_tests)
        download_id = _validate_download_id(manifest.download_id)
        target_dir = self.models_root / download_id
        expected_total = max(
            max(0, manifest.total_size_bytes),
            sum(max(0, item.expected_size_bytes) for item in manifest.files),
        )

        with self._lock:
            existing = self._jobs.get(download_id)
            if existing is not None and existing.status.state == DownloadJobState.RUNNING:
                return existing.status.model_copy(deep=True)

            initial_status = ModelDownloadStatus(
                download_id=download_id,
                state=DownloadJobState.RUNNING,
                current_file=manifest.files[0].relative_dest if manifest.files else "",
                completed_files=0,
                total_files=len(manifest.files),
                downloaded_bytes=0,
                total_bytes=expected_total,
                speed_bytes_per_sec=0.0,
                elapsed_seconds=0.0,
                model_dir=str(target_dir),
            )
            job = _DownloadJob(
                download_id=download_id,
                target_dir=target_dir,
                status=initial_status,
            )
            self._jobs[download_id] = job

        def _on_progress(progress_status: ModelDownloadStatus) -> None:
            with self._lock:
                if self._jobs.get(download_id) is job:
                    job.status = progress_status.model_copy(deep=True)

        def _worker() -> None:
            try:
                final_status = _download_model_files_impl(
                    manifest,
                    self.models_root,
                    hf_token=hf_token,
                    allow_non_colab_for_tests=allow_non_colab_for_tests,
                    on_progress=_on_progress,
                    disk_path=self._disk_path,
                    cancel_event=job.cancel_event,
                )
                with self._lock:
                    if self._jobs.get(download_id) is job:
                        job.status = final_status.model_copy(deep=True)
            except Exception as exc:
                raw_msg = exc.summary if isinstance(exc, LocalColabError) else str(exc)
                err_msg = _redact_secret(raw_msg, hf_token)
                with self._lock:
                    if self._jobs.get(download_id) is job:
                        job.status = job.status.model_copy(
                            update={
                                "state": DownloadJobState.FAILED,
                                "error_message": err_msg,
                            }
                        )

        thread = threading.Thread(
            target=_worker,
            name=f"localcolab-download-{download_id}",
            daemon=True,
        )
        with self._lock:
            self._threads[download_id] = thread
        thread.start()

        with self._lock:
            return job.status.model_copy(deep=True)

    def get_status(self, download_id: str) -> ModelDownloadStatus:
        """Return a snapshot of the current status for `download_id`."""
        validated_id = _validate_download_id(download_id)
        with self._lock:
            job = self._jobs.get(validated_id)
            if job is None:
                raise InvalidInputError(
                    summary=f"Download job '{validated_id}' was not found.",
                    suggested_fix="Start a download job first before polling status.",
                )
            return job.status.model_copy(deep=True)

    def cleanup_all(self) -> None:
        """Cancel any active jobs, wait briefly for threads to stop, and remove model dirs."""
        with self._lock:
            jobs = list(self._jobs.values())
            threads = list(self._threads.values())
            for job in jobs:
                job.cancel_event.set()

        for thread in threads:
            thread.join(timeout=5.0)

        for job in jobs:
            _safe_cleanup_dir(job.target_dir)

        with self._lock:
            self._jobs.clear()
            self._threads.clear()
