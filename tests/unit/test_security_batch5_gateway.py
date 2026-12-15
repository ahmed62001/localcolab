"""Batch 5 security regression tests for LC-M1, LC-M2, LC-M3, and LC-M15."""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from localcolab.gateway import LocalApiGateway, _is_valid_v1_path
from localcolab.protocol import GatewayConfig, generate_api_key


class _MockUpstream:
    def __init__(self, handler_fn: Callable[[BaseHTTPRequestHandler], None]) -> None:
        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                _ = (format, args)

            def do_GET(self) -> None:
                handler_fn(self)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length > 0:
                    _ = self.rfile.read(length)
                handler_fn(self)

        class _Server(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._server = _Server(("127.0.0.1", 0), _Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )

    def __enter__(self) -> _MockUpstream:
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


def _ok_upstream(handler: BaseHTTPRequestHandler) -> None:
    body = json.dumps({"object": "list", "data": [{"id": "ok-model"}]}).encode("utf-8")
    handler.send_response(200)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _http_request(
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 5.0,
) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def test_control_char_in_url_returns_400_without_disconnecting_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api_key = generate_api_key()
    with _MockUpstream(_ok_upstream) as upstream:
        cfg = GatewayConfig(
            host="127.0.0.1",
            port=0,
            upstream_port=upstream.port,
            admission_rate_per_sec=100.0,
            admission_burst=100,
        )
        with LocalApiGateway(cfg, api_key=api_key) as gw:
            assert _is_valid_v1_path("//[invalid") is False
            for bad_target in (
                b"/v1/models\x7f",
                b"/v1/models\x00",
                b"/v1/models\x01",
                "/v1/café".encode(),
                b"http://[::1",
            ):
                with socket.create_connection(("127.0.0.1", gw.port), timeout=3.0) as sock:
                    raw_req = (
                        b"GET "
                        + bad_target
                        + b" HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                        + f"Authorization: Bearer {api_key}\r\nConnection: close\r\n\r\n".encode(
                            "ascii"
                        )
                    )
                    sock.sendall(raw_req)
                    resp = b""
                    while chunk := sock.recv(4096):
                        resp += chunk
                assert b"400 Bad Request" in resp, bad_target
                assert b"invalid_request" in resp, bad_target
                assert gw.is_upstream_available is True

            # Space in request-target also returns 400 without disconnecting gateway.
            with socket.create_connection(("127.0.0.1", gw.port), timeout=3.0) as sock:
                sock.sendall(
                    b"GET /v1/models extra HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    + f"Authorization: Bearer {api_key}\r\nConnection: close\r\n\r\n".encode(
                        "ascii"
                    )
                )
                space_resp = b""
                while chunk := sock.recv(4096):
                    space_resp += chunk
            assert b" 400 " in space_resp
            assert gw.is_upstream_available is True

            # Even if HTTPConnection.request raises InvalidURL, gateway stays connected.
            orig_request = http.client.HTTPConnection.request

            def _raise_invalid_url(self: Any, method: str, url: str, **kwargs: Any) -> Any:
                if self.port == upstream.port:
                    raise http.client.InvalidURL("URL can't contain control characters")
                return orig_request(self, method, url, **kwargs)

            monkeypatch.setattr(http.client.HTTPConnection, "request", _raise_invalid_url)
            status_inv, body_inv = _http_request(
                gw.port,
                "GET",
                "/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            assert status_inv == HTTPStatus.BAD_REQUEST
            assert json.loads(body_inv)["error"]["code"] == "invalid_request"
            assert gw.is_upstream_available is True

            monkeypatch.setattr(http.client.HTTPConnection, "request", orig_request)
            status_ok, _ = _http_request(
                gw.port,
                "GET",
                "/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            assert status_ok == HTTPStatus.OK


def test_gateway_slowloris_stalled_headers_time_out_and_bound_threads() -> None:
    api_key = generate_api_key()
    with _MockUpstream(_ok_upstream) as upstream:
        cfg = GatewayConfig(
            host="127.0.0.1",
            port=0,
            upstream_port=upstream.port,
            admission_rate_per_sec=100.0,
            admission_burst=100,
        )
        # Verify default concurrency cap accommodates Spec §8.3 (4 parallel + 16 queued = 20).
        default_gw = LocalApiGateway(cfg, api_key=api_key)
        assert default_gw._max_concurrent_connections >= 24

        with LocalApiGateway(
            cfg,
            api_key=api_key,
            client_timeout_seconds=0.2,
            max_concurrent_connections=4,
        ) as gw:
            baseline_threads = threading.active_count()
            stalled: list[socket.socket] = []
            excess_responses: list[bytes] = []
            try:
                for idx in range(7):
                    sock = socket.create_connection(("127.0.0.1", gw.port), timeout=2.0)
                    sock.sendall(b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n")
                    stalled.append(sock)
                    if idx >= 4:
                        # Excess connections beyond cap are rejected with 503 immediately.
                        data = sock.recv(4096)
                        excess_responses.append(data)

                assert threading.active_count() <= baseline_threads + 4 + 2
                assert any(b"503 Service Unavailable" in r for r in excess_responses)

                # Wait slightly past client_timeout_seconds=0.2s; stalled sockets must close.
                time.sleep(0.35)
                for sock in stalled[:4]:
                    assert sock.recv(4096) == b""
            finally:
                for sock in stalled:
                    sock.close()

            # Stalled partial POST body must also time out cleanly with 408.
            with socket.create_connection(("127.0.0.1", gw.port), timeout=2.0) as body_stall:
                body_stall.sendall(
                    (
                        "POST /v1/chat/completions HTTP/1.1\r\n"
                        "Host: 127.0.0.1\r\n"
                        f"Authorization: Bearer {api_key}\r\n"
                        "Content-Type: application/json\r\n"
                        "Content-Length: 100\r\n\r\n"
                        '{"a":'
                    ).encode("ascii")
                )
                body_resp = body_stall.recv(4096)
                assert b"408 Request Timeout" in body_resp

            # Gateway remains responsive for legitimate requests afterwards.
            status_ok, _ = _http_request(
                gw.port,
                "GET",
                "/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            assert status_ok == HTTPStatus.OK


def test_gateway_deeply_nested_json_returns_400_instead_of_crashing() -> None:
    api_key = generate_api_key()
    with _MockUpstream(_ok_upstream) as upstream:
        cfg = GatewayConfig(
            host="127.0.0.1",
            port=0,
            upstream_port=upstream.port,
            admission_rate_per_sec=100.0,
            admission_burst=100,
        )
        with LocalApiGateway(cfg, api_key=api_key) as gw:
            deep_json = ("[" * 100_000 + "]" * 100_000).encode("ascii")
            status, body = _http_request(
                gw.port,
                "POST",
                "/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                body=deep_json,
            )
            assert status == HTTPStatus.BAD_REQUEST
            assert json.loads(body)["error"]["code"] == "invalid_request"
            assert gw.get_metrics().failed_requests == 1
            assert gw.is_upstream_available is True

            status_ok, _ = _http_request(
                gw.port,
                "GET",
                "/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            assert status_ok == HTTPStatus.OK


def test_streaming_upstream_timeout_does_not_mark_gateway_disconnected() -> None:
    release_upstream = threading.Event()

    def slow_stream_upstream(handler: BaseHTTPRequestHandler) -> None:
        if handler.path == "/v1/models":
            _ok_upstream(handler)
            return
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        first = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
        handler.wfile.write(f"{len(first):x}\r\n".encode("ascii") + first + b"\r\n")
        handler.wfile.flush()
        release_upstream.wait(timeout=2.0)

    api_key = generate_api_key()
    with _MockUpstream(slow_stream_upstream) as upstream:
        cfg = GatewayConfig(
            host="127.0.0.1",
            port=0,
            upstream_port=upstream.port,
            request_timeout_seconds=0.2,
            admission_rate_per_sec=100.0,
            admission_burst=100,
        )
        with LocalApiGateway(cfg, api_key=api_key) as gw:
            status, body = _http_request(
                gw.port,
                "POST",
                "/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                body=json.dumps({"stream": True}).encode("utf-8"),
                timeout=3.0,
            )
            release_upstream.set()
            assert status == HTTPStatus.OK
            assert b'"hi"' in body
            assert b"upstream_timeout" in body
            assert b"[DONE]" in body

            # Timeout during SSE streaming must NOT brick the gateway.
            assert gw.is_upstream_available is True
            metrics = gw.get_metrics()
            assert metrics.timeout_requests == 1
            assert metrics.upstream_disconnected_requests == 0

            status2, _ = _http_request(
                gw.port,
                "GET",
                "/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            assert status2 == HTTPStatus.OK
