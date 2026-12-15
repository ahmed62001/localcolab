"""Batch 3 security regression tests for HF redirects and URL/scheme hardening (LC-H3, LC-M9)."""

from __future__ import annotations

import contextlib
import hashlib
import ssl
import struct
import threading
from collections.abc import Iterator
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from localcolab.agent.download_model import _validate_download_url, download_model_files
from localcolab.agent.transfer_server import generate_ephemeral_loopback_cert
from localcolab.errors import (
    InvalidInputError,
    InvalidModelUrlError,
    LocalColabError,
    ModelDownloadError,
)
from localcolab.huggingface import UrllibHfHttpClient, parse_hf_input
from localcolab.protocol import DownloadFileSpec, ModelDownloadManifest


def _make_minimal_gguf() -> bytes:
    # Minimal valid-header GGUF v3 bytes (magic + version=3 + tensor_count=0 + kv_count=0)
    return b"GGUF" + struct.pack("<IQQ", 3, 0, 0)


@contextlib.contextmanager
def _http_test_server(
    host: str,
    routes: dict[str, tuple[int, dict[str, str], bytes]],
) -> Iterator[tuple[int, list[tuple[str, dict[str, str]]]]]:
    recorded: list[tuple[str, dict[str, str]]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

        def do_GET(self) -> None:  # noqa: N802
            hdrs = {k.lower(): v for k, v in self.headers.items()}
            recorded.append((self.path, hdrs))
            entry = routes.get(self.path)
            if entry is None:
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()
                return
            status, resp_headers, body = entry
            self.send_response(status)
            for k, v in resp_headers.items():
                self.send_header(k, v)
            if body:
                self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)

    server = ThreadingHTTPServer((host, 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield int(server.server_address[1]), recorded
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


@contextlib.contextmanager
def _https_test_server(
    tmp_path: Path,
    routes: dict[str, tuple[int, dict[str, str], bytes]],
) -> Iterator[tuple[int, ssl.SSLContext, list[tuple[str, dict[str, str]]]]]:
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "hf_certs")
    recorded: list[tuple[str, dict[str, str]]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

        def do_GET(self) -> None:  # noqa: N802
            hdrs = {k.lower(): v for k, v in self.headers.items()}
            recorded.append((self.path, hdrs))
            entry = routes.get(self.path)
            if entry is None:
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()
                return
            status, resp_headers, body = entry
            self.send_response(status)
            for k, v in resp_headers.items():
                self.send_header(k, v)
            if body:
                self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    server.socket = server_ctx.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client_ctx = ssl.create_default_context(cadata=cert_pem)
    try:
        yield int(server.server_address[1]), client_ctx, recorded
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_hf_clients_strip_bearer_token_on_cross_origin_redirect_and_block_http_downgrade(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LC-H3: cross-origin redirects must strip Authorization and HTTPS->HTTP must fail."""
    dummy_token = "TEST_SECRET_DO_NOT_USE_12345"
    gguf_bytes = _make_minimal_gguf()
    gguf_sha = hashlib.sha256(gguf_bytes).hexdigest()

    # 1. Cross-origin redirect (localhost -> 127.0.0.1 on different port) strips Authorization,
    #    while same-origin redirect preserves Authorization.
    with _http_test_server(
        "127.0.0.1",
        routes={
            "/target.json": (200, {"Content-Type": "application/json"}, b'{"ok": true}'),
            "/target.gguf": (200, {}, gguf_bytes),
            "/same-origin.json": (302, {"Location": "/target.json"}, b""),
        },
    ) as (target_port, target_reqs):
        with _http_test_server(
            "localhost",
            routes={
                "/redir.json": (
                    302,
                    {"Location": f"http://127.0.0.1:{target_port}/target.json"},
                    b"",
                ),
                "/redir.gguf": (
                    302,
                    {"Location": f"http://127.0.0.1:{target_port}/target.gguf"},
                    b"",
                ),
            },
        ) as (origin_port, origin_reqs):
            client = UrllibHfHttpClient(timeout=5.0)

            # Same-origin keeps Authorization.
            status, payload, _ = client.get_json(
                f"http://127.0.0.1:{target_port}/same-origin.json",
                token=dummy_token,
            )
            assert status == 200
            assert payload == {"ok": True}
            assert target_reqs[-1][1].get("authorization") == f"Bearer {dummy_token}"

            # Cross-origin in UrllibHfHttpClient strips Authorization.
            target_reqs.clear()
            status, payload, _ = client.get_json(
                f"http://localhost:{origin_port}/redir.json",
                token=dummy_token,
            )
            assert status == 200
            assert payload == {"ok": True}
            assert origin_reqs[0][1].get("authorization") == f"Bearer {dummy_token}"
            assert "authorization" not in target_reqs[-1][1]

            # Cross-origin in download_model_files strips Authorization.
            target_reqs.clear()
            manifest = ModelDownloadManifest(
                download_id="dl-redir-test",
                repo_id="org/model",
                revision="main",
                quant_name="Q4_K_M",
                primary_file_relative_path="model.gguf",
                total_size_bytes=len(gguf_bytes),
                files=[
                    DownloadFileSpec(
                        repo_path="model.gguf",
                        url=f"http://localhost:{origin_port}/redir.gguf",
                        relative_dest="model.gguf",
                        expected_size_bytes=len(gguf_bytes),
                        expected_sha256=gguf_sha,
                    )
                ],
            )
            result = download_model_files(
                manifest,
                models_root=tmp_path / "models",
                hf_token=dummy_token,
                disk_path=tmp_path,
                allow_non_colab_for_tests=True,
            )
            assert result.total_files == 1
            assert origin_reqs[-1][1].get("authorization") == f"Bearer {dummy_token}"
            assert "authorization" not in target_reqs[-1][1]

    # 2. HTTPS -> HTTP downgrade redirect must be blocked before hitting the HTTP target.
    with _http_test_server(
        "127.0.0.1",
        routes={
            "/downgraded.json": (200, {"Content-Type": "application/json"}, b'{"leaked": true}'),
            "/downgraded.gguf": (200, {}, gguf_bytes),
        },
    ) as (http_port, http_reqs):
        with _https_test_server(
            tmp_path,
            routes={
                "/start.json": (
                    302,
                    {"Location": f"http://127.0.0.1:{http_port}/downgraded.json"},
                    b"",
                ),
                "/start.gguf": (
                    302,
                    {"Location": f"http://127.0.0.1:{http_port}/downgraded.gguf"},
                    b"",
                ),
            },
        ) as (https_port, client_ctx, _):
            monkeypatch.setattr(ssl, "create_default_context", lambda *_a, **_kw: client_ctx)

            client = UrllibHfHttpClient(timeout=5.0)
            with pytest.raises(LocalColabError):
                client.get_json(f"https://127.0.0.1:{https_port}/start.json", token=dummy_token)

            manifest_downgrade = ModelDownloadManifest(
                download_id="dl-downgrade-test",
                repo_id="org/model",
                revision="main",
                quant_name="Q4_K_M",
                primary_file_relative_path="model.gguf",
                total_size_bytes=len(gguf_bytes),
                files=[
                    DownloadFileSpec(
                        repo_path="model.gguf",
                        url=f"https://127.0.0.1:{https_port}/start.gguf",
                        relative_dest="model.gguf",
                        expected_size_bytes=len(gguf_bytes),
                        expected_sha256=gguf_sha,
                    )
                ],
            )
            with pytest.raises(ModelDownloadError):
                download_model_files(
                    manifest_downgrade,
                    models_root=tmp_path / "models_downgrade",
                    hf_token=dummy_token,
                    disk_path=tmp_path,
                    allow_non_colab_for_tests=True,
                )

            assert http_reqs == []


def test_hf_url_and_client_helpers_enforce_https_and_reject_userinfo() -> None:
    """LC-M9: parse_hf_input, UrllibHfHttpClient, and _validate_download_url enforce HTTPS."""
    # 1. parse_hf_input rejects cleartext http:// URLs.
    for bad_input in (
        "http://huggingface.co/owner/repo",
        "http://hf.co/owner/repo",
        "http://www.huggingface.co/owner/repo/tree/main",
    ):
        with pytest.raises(InvalidModelUrlError):
            parse_hf_input(bad_input)

    # 2. UrllibHfHttpClient.get_json rejects non-loopback http:// and any userinfo.
    client = UrllibHfHttpClient(timeout=2.0)
    for bad_api_url in (
        "http://huggingface.co/api/models/owner/repo",
        "http://example.com/api",
        "https://user:pass@huggingface.co/api/models/owner/repo",
        "http://user:pass@127.0.0.1:8000/api",
        "http://user@localhost:8000/api",
    ):
        with pytest.raises(InvalidModelUrlError):
            client.get_json(bad_api_url)

    # 3. _validate_download_url rejects non-loopback http:// and any userinfo,
    #    while permitting https:// and loopback http://.
    for bad_dl_url in (
        "http://huggingface.co/owner/repo/resolve/main/model.gguf",
        "http://untrusted.example/model.gguf",
        "https://user:pass@huggingface.co/owner/repo/resolve/main/model.gguf",
        "http://user:pass@127.0.0.1:8000/model.gguf",
        "http://user@localhost:8000/model.gguf",
        "ftp://huggingface.co/model.gguf",
    ):
        with pytest.raises(InvalidInputError):
            _validate_download_url(bad_dl_url)

    assert (
        _validate_download_url("https://huggingface.co/owner/repo/resolve/main/model.gguf")
        == "https://huggingface.co/owner/repo/resolve/main/model.gguf"
    )
    assert _validate_download_url("http://127.0.0.1:8080/model.gguf") == (
        "http://127.0.0.1:8080/model.gguf"
    )
    assert _validate_download_url("http://localhost:8080/model.gguf") == (
        "http://localhost:8080/model.gguf"
    )
