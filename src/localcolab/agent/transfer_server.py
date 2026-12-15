"""Authenticated loopback HTTPS control and binary transfer server for the in-Colab Agent."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import socket
import ssl
import tempfile
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from localcolab import __version__
from localcolab.errors import AgentMismatchError, InvalidInputError
from localcolab.protocol import (
    ARCHIVE_SHA256_HEADER,
    CONTROL_SECRET_HEADER,
    DEFAULT_MAX_REQUEST_BODY_BYTES,
    PROTOCOL_VERSION,
    ControlRequest,
    ControlResponse,
    parse_control_request,
)

BUILD_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SHA256_HEX_RE = re.compile(r"[0-9a-fA-F]{64}")
_ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1"})
_CHUNK_SIZE = 65536
_BUILDS_PREFIX = "/v1/builds/"
_DEFAULT_MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024
_DEFAULT_CONNECTION_TIMEOUT_SECONDS = 15.0

AgentControlHandler = Callable[[ControlRequest], ControlResponse]


def _write_file_atomic_no_follow(target: Path, data: bytes, *, mode: int) -> None:
    if target.is_symlink():
        raise InvalidInputError(
            summary=f"Refusing to overwrite symlinked TLS artifact: {target}.",
            suggested_fix="Remove the symlink and retry.",
        )
    tmp_path = target.parent / f".{target.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp_path, flags, mode)
    try:
        os.fchmod(fd, mode)
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError("Short write creating TLS artifact.")
            view = view[written:]
        os.fsync(fd)
    except Exception:
        os.close(fd)
        tmp_path.unlink(missing_ok=True)
        raise
    os.close(fd)
    try:
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def generate_ephemeral_loopback_cert(cert_dir: Path) -> tuple[Path, Path, str]:
    """Generate an ephemeral self-signed TLS certificate strictly for loopback."""
    if cert_dir.is_symlink():
        raise InvalidInputError(
            summary=f"Refusing symlinked certificate directory: {cert_dir}.",
            suggested_fix="Remove the symlink and retry.",
        )
    cert_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(cert_dir, 0o700)
    private_key = ec.generate_private_key(ec.SECP256R1())
    subject = issuer = x509.Name(
        [
            x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "LocalColab Ephemeral Agent"),
        ]
    )
    now = datetime.now(UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName(
                [
                    x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
                    x509.IPAddress(ipaddress.IPv6Address("::1")),
                    x509.DNSName("localhost"),
                ]
            ),
            critical=False,
        )
        .add_extension(
            x509.BasicConstraints(ca=True, path_length=0),
            critical=True,
        )
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .sign(private_key=private_key, algorithm=hashes.SHA256())
    )

    cert_pem_bytes = cert.public_bytes(serialization.Encoding.PEM)
    key_pem_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )

    cert_path = cert_dir / "cert.pem"
    key_path = cert_dir / "key.pem"

    _write_file_atomic_no_follow(cert_path, cert_pem_bytes, mode=0o644)
    _write_file_atomic_no_follow(key_path, key_pem_bytes, mode=0o600)

    return cert_path, key_path, cert_pem_bytes.decode("ascii")


def _compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class _AgentThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[BaseHTTPRequestHandler],
        *,
        connection_timeout: float = _DEFAULT_CONNECTION_TIMEOUT_SECONDS,
        max_concurrent_connections: int = 64,
    ) -> None:
        self._connection_timeout = connection_timeout
        self._conn_semaphore = threading.BoundedSemaphore(max(1, max_concurrent_connections))
        self.address_family = socket.AF_INET6 if ":" in server_address[0] else socket.AF_INET
        super().__init__(server_address, RequestHandlerClass)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._conn_semaphore.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            thread = threading.Thread(
                target=self.process_request_thread,
                args=(request, client_address),
                daemon=self.daemon_threads,
            )
            thread.start()
        except Exception:
            self._conn_semaphore.release()
            self.shutdown_request(request)

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            if isinstance(request, ssl.SSLSocket):
                try:
                    request.settimeout(self._connection_timeout)
                    request.do_handshake()
                except (ssl.SSLError, TimeoutError, OSError):
                    self.shutdown_request(request)
                    return
            super().process_request_thread(request, client_address)
        finally:
            self._conn_semaphore.release()


class AgentHttpsServer:
    """Loopback-only authenticated HTTPS server for Agent control and build transfers."""

    def __init__(
        self,
        *,
        control_secret: str,
        builds_dir: Path,
        cert_path: Path,
        key_path: Path,
        control_handler: AgentControlHandler | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        connection_timeout_seconds: float = _DEFAULT_CONNECTION_TIMEOUT_SECONDS,
        max_control_body_bytes: int = DEFAULT_MAX_REQUEST_BODY_BYTES,
        max_upload_bytes: int = _DEFAULT_MAX_UPLOAD_BYTES,
    ) -> None:
        if host not in _ALLOWED_LOOPBACK_HOSTS:
            raise InvalidInputError(
                summary=f"Refusing to bind Agent HTTPS server to non-loopback host '{host}'.",
                cause="Agent server must bind strictly to loopback (127.0.0.1 or ::1).",
                suggested_fix="Use host='127.0.0.1' for the LocalColab Agent server.",
            )
        if not control_secret or not control_secret.strip():
            raise InvalidInputError(
                summary="Agent HTTPS server requires a non-empty control secret.",
                suggested_fix="Provide a per-session secret via LOCALCOLAB_CONTROL_SECRET.",
            )
        if connection_timeout_seconds <= 0:
            raise InvalidInputError(
                summary="connection_timeout_seconds must be positive.",
                suggested_fix="Set connection_timeout_seconds > 0.",
            )
        if max_control_body_bytes < 1 or max_upload_bytes < 1:
            raise InvalidInputError(
                summary="Body size limits must be positive.",
                suggested_fix="Provide positive byte limits.",
            )

        for candidate in (builds_dir, *builds_dir.parents):
            if candidate.is_symlink():
                raise InvalidInputError(
                    summary=f"Refusing symlinked builds directory: {candidate}.",
                    suggested_fix="Provide a non-symlink builds directory path.",
                )

        self._host = host
        self._control_secret = control_secret
        self._builds_dir = builds_dir
        self._builds_dir.mkdir(parents=True, exist_ok=True)
        self._control_handler = control_handler
        self._connection_timeout_seconds = connection_timeout_seconds
        self._max_control_body_bytes = max_control_body_bytes
        self._max_upload_bytes = max_upload_bytes

        ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ssl_ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))

        handler_cls = self._make_handler_class()
        self._server = _AgentThreadingHTTPServer(
            (host, port),
            handler_cls,
            connection_timeout=connection_timeout_seconds,
        )
        self._server.socket = ssl_ctx.wrap_socket(
            self._server.socket,
            server_side=True,
            do_handshake_on_connect=False,
        )
        self._thread: threading.Thread | None = None

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    def start(self) -> None:
        """Start serving HTTPS requests in a background daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="localcolab-agent-https",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the HTTPS server and close the listening socket."""
        if self._thread is not None:
            self._server.shutdown()
            self._thread.join(timeout=5.0)
            self._thread = None
        self._server.server_close()

    def __enter__(self) -> AgentHttpsServer:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def _make_handler_class(self) -> type[BaseHTTPRequestHandler]:
        control_secret = self._control_secret
        builds_dir = self._builds_dir
        builds_root = builds_dir.resolve()
        control_handler = self._control_handler
        connection_timeout = self._connection_timeout_seconds
        max_control_body_bytes = self._max_control_body_bytes
        max_upload_bytes = self._max_upload_bytes

        def _is_allowlisted_build_log_symlink(log_path: Path) -> bool:
            resolved = log_path.resolve()
            return (
                not resolved.is_symlink()
                and resolved.name == "build.log"
                and resolved.parent.name == "build_work"
                and resolved.is_relative_to(builds_root.parent)
                and resolved.is_file()
            )

        def _is_safe_builds_target(
            target_path: Path,
            *,
            allow_build_log_symlink: bool = False,
        ) -> bool:
            if target_path.is_symlink():
                if allow_build_log_symlink:
                    return _is_allowlisted_build_log_symlink(target_path)
                return False
            return target_path.resolve().is_relative_to(builds_root)

        class AgentRequestHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = connection_timeout

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def _parse_content_length(
                self,
                *,
                missing_error: str,
                missing_message: str,
            ) -> int | None:
                te_headers = self.headers.get_all("Transfer-Encoding", [])
                if te_headers:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {
                            "error": "transfer_encoding_not_supported",
                            "message": (
                                "Transfer-Encoding is not supported; provide Content-Length."
                            ),
                        },
                    )
                    return None
                raw_lengths = self.headers.get_all("Content-Length", [])
                if not raw_lengths:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": missing_error, "message": missing_message},
                    )
                    return None
                if len(raw_lengths) > 1:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {
                            "error": "invalid_content_length",
                            "message": "Duplicate Content-Length headers are not allowed.",
                        },
                    )
                    return None
                raw_length = raw_lengths[0].strip()
                if not raw_length.isascii() or not raw_length.isdigit():
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "invalid_content_length", "message": "Invalid Content-Length."},
                    )
                    return None
                return int(raw_length)

            def _require_auth(self) -> bool:
                provided = self.headers.get(CONTROL_SECRET_HEADER, "")
                if (
                    not provided
                    or not provided.isascii()
                    or not hmac.compare_digest(
                        provided.encode("utf-8", errors="replace"),
                        control_secret.encode("utf-8", errors="replace"),
                    )
                ):
                    self._send_json(
                        HTTPStatus.UNAUTHORIZED,
                        {
                            "error": "unauthorized",
                            "message": "Invalid or missing control secret.",
                        },
                    )
                    return False
                return True

            def _extract_build_id(self, path: str) -> str | None:
                if not path.startswith(_BUILDS_PREFIX):
                    return None
                build_id = path[len(_BUILDS_PREFIX) :]
                if (
                    not build_id
                    or build_id in {".", ".."}
                    or "/" in build_id
                    or not BUILD_ID_RE.fullmatch(build_id)
                ):
                    return ""
                return build_id

            def _extract_build_log_id(self, path: str) -> str | None:
                if not path.startswith(_BUILDS_PREFIX) or not path.endswith("/log"):
                    return None
                build_id = path[len(_BUILDS_PREFIX) : -len("/log")]
                if (
                    not build_id
                    or build_id in {".", ".."}
                    or "/" in build_id
                    or not BUILD_ID_RE.fullmatch(build_id)
                ):
                    return ""
                return build_id

            def do_GET(self) -> None:
                if not self._require_auth():
                    return
                path = urlsplit(self.path).path
                if path == "/v1/health":
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "protocol_version": PROTOCOL_VERSION,
                            "agent_version": __version__,
                            "status": "ok",
                        },
                    )
                    return

                log_build_id = self._extract_build_log_id(path)
                if log_build_id is not None:
                    if not log_build_id:
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "invalid_build_id", "message": "Invalid build_id format."},
                        )
                        return
                    log_path = builds_dir / f"{log_build_id}.build.log"
                    if log_path.is_symlink() and not _is_allowlisted_build_log_symlink(log_path):
                        self._send_json(
                            HTTPStatus.FORBIDDEN,
                            {
                                "error": "forbidden",
                                "message": "Symlinked build log is forbidden.",
                            },
                        )
                        return
                    if not log_path.is_symlink() and not _is_safe_builds_target(log_path):
                        self._send_json(
                            HTTPStatus.FORBIDDEN,
                            {
                                "error": "forbidden",
                                "message": "Invalid build log path.",
                            },
                        )
                        return
                    if not log_path.is_file():
                        self._send_json(
                            HTTPStatus.NOT_FOUND,
                            {
                                "error": "not_found",
                                "message": f"Build log for '{log_build_id}' not found.",
                            },
                        )
                        return
                    size_bytes = log_path.stat().st_size
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(size_bytes))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    with log_path.open("rb") as handle:
                        while True:
                            chunk = handle.read(_CHUNK_SIZE)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                    return

                build_id = self._extract_build_id(path)
                if build_id is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
                    return
                if not build_id:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "invalid_build_id", "message": "Invalid build_id format."},
                    )
                    return

                archive_path = builds_dir / f"{build_id}.tar.gz"
                if not _is_safe_builds_target(archive_path):
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {
                            "error": "forbidden",
                            "message": "Symlinked or out-of-bounds build archive is forbidden.",
                        },
                    )
                    return
                if not archive_path.is_file():
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"error": "not_found", "message": f"Build '{build_id}' not found."},
                    )
                    return

                open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                fd = os.open(archive_path, open_flags)
                try:
                    with os.fdopen(fd, "rb") as handle:
                        hasher = hashlib.sha256()
                        while chunk := handle.read(_CHUNK_SIZE):
                            hasher.update(chunk)
                        digest = hasher.hexdigest()
                        size_bytes = os.fstat(handle.fileno()).st_size
                        handle.seek(0)
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "application/gzip")
                        self.send_header("Content-Length", str(size_bytes))
                        self.send_header(ARCHIVE_SHA256_HEADER, digest)
                        self.send_header("Connection", "close")
                        self.end_headers()
                        while chunk := handle.read(_CHUNK_SIZE):
                            self.wfile.write(chunk)
                except OSError:
                    raise

            def do_PUT(self) -> None:
                if not self._require_auth():
                    return
                path = urlsplit(self.path).path
                build_id = self._extract_build_id(path)
                if build_id is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
                    return
                if not build_id:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "invalid_build_id", "message": "Invalid build_id format."},
                    )
                    return

                expected_sha256 = self.headers.get(ARCHIVE_SHA256_HEADER, "").strip()
                if not expected_sha256:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {
                            "error": "missing_headers",
                            "message": (
                                f"Both Content-Length and {ARCHIVE_SHA256_HEADER} are required."
                            ),
                        },
                    )
                    return
                content_length = self._parse_content_length(
                    missing_error="missing_headers",
                    missing_message=(
                        f"Both Content-Length and {ARCHIVE_SHA256_HEADER} are required."
                    ),
                )
                if content_length is None:
                    return
                if not expected_sha256.isascii() or not _SHA256_HEX_RE.fullmatch(expected_sha256):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {
                            "error": "invalid_sha256",
                            "message": (
                                f"{ARCHIVE_SHA256_HEADER} must be a 64-character hex digest."
                            ),
                        },
                    )
                    return
                if content_length > max_upload_bytes:
                    self._send_json(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        {
                            "error": "request_too_large",
                            "message": (
                                f"Upload size {content_length} exceeds limit of "
                                f"{max_upload_bytes} bytes."
                            ),
                        },
                    )
                    self.close_connection = True
                    return

                final_path = builds_dir / f"{build_id}.tar.gz"
                if not _is_safe_builds_target(final_path):
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {
                            "error": "forbidden",
                            "message": "Symlinked or out-of-bounds build archive target.",
                        },
                    )
                    return

                tmp_path: Path | None = None
                hasher = hashlib.sha256()
                total = 0
                try:
                    try:
                        with tempfile.NamedTemporaryFile(
                            mode="wb",
                            dir=builds_dir,
                            prefix=f".{build_id}.",
                            suffix=".tar.gz.tmp",
                            delete=False,
                        ) as handle:
                            tmp_path = Path(handle.name)
                            os.chmod(tmp_path, 0o600)
                            remaining = content_length
                            while remaining > 0:
                                chunk = self.rfile.read(min(_CHUNK_SIZE, remaining))
                                if not chunk:
                                    break
                                handle.write(chunk)
                                hasher.update(chunk)
                                total += len(chunk)
                                remaining -= len(chunk)
                    except TimeoutError:
                        self._send_json(
                            HTTPStatus.REQUEST_TIMEOUT,
                            {
                                "error": "request_timeout",
                                "message": "Timed out reading upload body.",
                            },
                        )
                        self.close_connection = True
                        return

                    digest = hasher.hexdigest()
                    if total != content_length or not hmac.compare_digest(
                        digest.lower().encode("ascii"),
                        expected_sha256.lower().encode("ascii"),
                    ):
                        self._send_json(
                            HTTPStatus.UNPROCESSABLE_ENTITY,
                            {
                                "error": "checksum_mismatch",
                                "expected_sha256": expected_sha256,
                                "actual_sha256": digest,
                                "expected_bytes": content_length,
                                "received_bytes": total,
                            },
                        )
                        return

                    if not _is_safe_builds_target(final_path):
                        self._send_json(
                            HTTPStatus.FORBIDDEN,
                            {
                                "error": "forbidden",
                                "message": "Symlinked or out-of-bounds build archive target.",
                            },
                        )
                        return

                    os.replace(tmp_path, final_path)
                    tmp_path = None
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "build_id": build_id,
                            "sha256": digest,
                            "size_bytes": total,
                        },
                    )
                finally:
                    if tmp_path is not None:
                        tmp_path.unlink(missing_ok=True)

            def do_POST(self) -> None:
                if not self._require_auth():
                    return
                path = urlsplit(self.path).path
                if path != "/v1/control":
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
                    return

                content_length = self._parse_content_length(
                    missing_error="missing_content_length",
                    missing_message="Content-Length required.",
                )
                if content_length is None:
                    return
                if content_length > max_control_body_bytes:
                    self._send_json(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        {
                            "error": "request_too_large",
                            "message": (
                                f"Request body size {content_length} exceeds limit of "
                                f"{max_control_body_bytes} bytes."
                            ),
                        },
                    )
                    self.close_connection = True
                    return

                try:
                    raw_body = self.rfile.read(content_length)
                except TimeoutError:
                    self._send_json(
                        HTTPStatus.REQUEST_TIMEOUT,
                        {"error": "request_timeout", "message": "Timed out reading control body."},
                    )
                    self.close_connection = True
                    return
                if len(raw_body) != content_length:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "incomplete_body", "message": "Incomplete request body."},
                    )
                    self.close_connection = True
                    return
                try:
                    control_req = parse_control_request(raw_body)
                except (AgentMismatchError, InvalidInputError) as exc:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {
                            "error_category": exc.category.value,
                            "error_message": exc.summary,
                        },
                    )
                    return

                if control_handler is None:
                    self._send_json(
                        HTTPStatus.NOT_IMPLEMENTED,
                        {
                            "error": "not_implemented",
                            "message": "No control handler configured.",
                        },
                    )
                    return

                response = control_handler(control_req)
                self._send_json(HTTPStatus.OK, response.model_dump(mode="json"))

        return AgentRequestHandler
