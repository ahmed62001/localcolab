"""Batch 3 security regression tests for LC-H1."""

from __future__ import annotations

import hashlib
import http.client
import io
import ssl
import tarfile
import threading
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from localcolab.agent.build_llama import (
    _is_allowed_release_redirect_host,
    _PinnedReleaseRedirectHandler,
    download_pinned_release_archive,
)
from localcolab.agent.transfer_server import generate_ephemeral_loopback_cert
from localcolab.errors import BuildFailureError, InvalidInputError


def _make_archive_bytes(binary_bytes: bytes = b"fake-llama-server-elf") -> tuple[bytes, str]:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo(name="bin/llama-server")
        info.size = len(binary_bytes)
        info.mode = 0o755
        tar.addfile(info, io.BytesIO(binary_bytes))
    archive_bytes = buf.getvalue()
    return archive_bytes, hashlib.sha256(archive_bytes).hexdigest()


def test_release_download_blocks_http_downgrade_and_untrusted_redirect_host(
    tmp_path: Path,
) -> None:
    payload, archive_sha = _make_archive_bytes()
    http_hits: list[str] = []
    https_evil_hits: list[str] = []

    class _PlainHttpHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

        def do_GET(self) -> None:
            http_hits.append(self.path)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    plain_server = ThreadingHTTPServer(("127.0.0.1", 0), _PlainHttpHandler)
    plain_thread = threading.Thread(target=plain_server.serve_forever, daemon=True)
    plain_thread.start()
    plain_port = int(plain_server.server_address[1])

    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "certs")
    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    client_ctx = ssl.create_default_context(cadata=cert_pem)

    https_port_holder: dict[str, int] = {}

    class _HttpsHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

        def do_GET(self) -> None:
            p = https_port_holder["port"]
            if self.path == "/downgrade.tar.gz":
                self.send_response(HTTPStatus.FOUND)
                self.send_header("Location", f"http://127.0.0.1:{plain_port}/evil.tar.gz")
                self.end_headers()
                return
            if self.path == "/offhost-localhost.tar.gz":
                self.send_response(HTTPStatus.FOUND)
                self.send_header("Location", f"https://localhost:{p}/evil.tar.gz")
                self.end_headers()
                return
            if self.path == "/offhost-external.tar.gz":
                self.send_response(HTTPStatus.MOVED_PERMANENTLY)
                self.send_header("Location", "https://attacker.invalid/evil.tar.gz")
                self.end_headers()
                return
            if self.path == "/userinfo.tar.gz":
                self.send_response(HTTPStatus.FOUND)
                self.send_header("Location", f"https://user@127.0.0.1:{p}/evil.tar.gz")
                self.end_headers()
                return
            if self.path == "/evil.tar.gz":
                https_evil_hits.append(self.path)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path == "/ok-redirect.tar.gz":
                self.send_response(HTTPStatus.FOUND)
                self.send_header("Location", f"https://127.0.0.1:{p}/cdn/ok.tar.gz")
                self.end_headers()
                return
            if self.path == "/cdn/ok.tar.gz":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(HTTPStatus.NOT_FOUND)
            self.end_headers()

    https_server = ThreadingHTTPServer(("127.0.0.1", 0), _HttpsHandler)
    https_server.socket = server_ctx.wrap_socket(https_server.socket, server_side=True)
    https_port = int(https_server.server_address[1])
    https_port_holder["port"] = https_port
    https_thread = threading.Thread(target=https_server.serve_forever, daemon=True)
    https_thread.start()

    try:
        # 1. HTTPS -> HTTP downgrade redirect must fail closed without contacting HTTP server.
        dest_http = tmp_path / "downgrade.tar.gz"
        with pytest.raises(InvalidInputError, match="non-HTTPS"):
            download_pinned_release_archive(
                f"https://127.0.0.1:{https_port}/downgrade.tar.gz",
                dest_http,
                build_id="b-http",
                expected_archive_sha256=archive_sha,
                ssl_context=client_ctx,
                allow_non_colab_for_tests=True,
            )
        assert http_hits == []
        assert not dest_http.exists()
        assert not (tmp_path / ".downgrade.tar.gz.tmp").exists()

        # 2. HTTPS -> unexpected host (localhost != 127.0.0.1) must fail closed.
        dest_localhost = tmp_path / "localhost.tar.gz"
        with pytest.raises(BuildFailureError, match="untrusted host"):
            download_pinned_release_archive(
                f"https://127.0.0.1:{https_port}/offhost-localhost.tar.gz",
                dest_localhost,
                build_id="b-localhost",
                expected_archive_sha256=archive_sha,
                ssl_context=client_ctx,
                allow_non_colab_for_tests=True,
            )
        assert https_evil_hits == []
        assert not dest_localhost.exists()

        # 3. HTTPS -> untrusted external domain must fail closed.
        dest_ext = tmp_path / "ext.tar.gz"
        with pytest.raises(BuildFailureError, match="untrusted host"):
            download_pinned_release_archive(
                f"https://127.0.0.1:{https_port}/offhost-external.tar.gz",
                dest_ext,
                build_id="b-ext",
                expected_archive_sha256=archive_sha,
                ssl_context=client_ctx,
                allow_non_colab_for_tests=True,
            )
        assert not dest_ext.exists()

        # 4. HTTPS -> userinfo redirect must fail closed.
        dest_userinfo = tmp_path / "userinfo.tar.gz"
        with pytest.raises(InvalidInputError, match="credentials"):
            download_pinned_release_archive(
                f"https://127.0.0.1:{https_port}/userinfo.tar.gz",
                dest_userinfo,
                build_id="b-userinfo",
                expected_archive_sha256=archive_sha,
                ssl_context=client_ctx,
                allow_non_colab_for_tests=True,
            )
        assert https_evil_hits == []
        assert not dest_userinfo.exists()

        # 5. Same-host HTTPS redirect succeeds cleanly.
        dest_ok = tmp_path / "ok.tar.gz"
        res = download_pinned_release_archive(
            f"https://127.0.0.1:{https_port}/ok-redirect.tar.gz",
            dest_ok,
            build_id="b-ok",
            expected_archive_sha256=archive_sha,
            expected_size_bytes=len(payload),
            ssl_context=client_ctx,
            allow_non_colab_for_tests=True,
        )
        assert res.verified is True
        assert dest_ok.read_bytes() == payload

        # 6. Verify GitHub CDN allowlist behavior directly.
        assert _is_allowed_release_redirect_host("github.com", initial_host="github.com")
        assert _is_allowed_release_redirect_host(
            "objects.githubusercontent.com",
            initial_host="github.com",
        )
        assert _is_allowed_release_redirect_host(
            "release-assets.githubusercontent.com",
            initial_host="github.com",
        )
        assert not _is_allowed_release_redirect_host(
            "githubusercontent.com",
            initial_host="github.com",
        )
        assert not _is_allowed_release_redirect_host(
            "evilgithub.com",
            initial_host="github.com",
        )
        assert not _is_allowed_release_redirect_host(
            "objects.githubusercontent.com.evil.com",
            initial_host="github.com",
        )

        handler = _PinnedReleaseRedirectHandler("github.com")
        req = urllib.request.Request("https://github.com/org/repo/releases/download/v1/a.tar.gz")
        allowed_req = handler.redirect_request(
            req,
            None,
            302,
            "Found",
            http.client.HTTPMessage(),
            "https://objects.githubusercontent.com/github-production-release-asset/a.tar.gz",
        )
        assert allowed_req is not None
        assert allowed_req.full_url.startswith("https://objects.githubusercontent.com/")
    finally:
        https_server.shutdown()
        https_server.server_close()
        https_thread.join(timeout=2.0)
        plain_server.shutdown()
        plain_server.server_close()
        plain_thread.join(timeout=2.0)
