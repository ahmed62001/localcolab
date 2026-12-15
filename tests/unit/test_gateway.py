"""Unit tests for the local loopback OpenAI-compatible API gateway."""

from __future__ import annotations

import ast
import http.client
import json
import logging
import socket
import threading
import time
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from localcolab.errors import InvalidInputError, PortUnavailableError
from localcolab.gateway import (
    AdmissionLease,
    AdmissionPolicy,
    AdmissionRejectedError,
    AdmissionRejectReason,
    LocalApiGateway,
    make_openai_error_payload,
)
from localcolab.protocol import GatewayConfig, LocalGatewayProtocol, generate_api_key


class _FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _MockUpstreamServer:
    """Lightweight loopback-only HTTP server simulating llama-server responses."""

    def __init__(
        self,
        handler_fn: Callable[[BaseHTTPRequestHandler], None],
        *,
        host: str = "127.0.0.1",
    ) -> None:
        self.received_requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        parent = self

        class _MockHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _record_and_handle(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                body = self.rfile.read(length) if length > 0 else b""
                with parent._lock:
                    parent.received_requests.append(
                        {
                            "method": self.command,
                            "path": self.path,
                            "headers": {k.lower(): v for k, v in self.headers.items()},
                            "body": body,
                        }
                    )
                self._body = body
                handler_fn(self)

            def do_GET(self) -> None:
                self._record_and_handle()

            def do_POST(self) -> None:
                self._record_and_handle()

        server_cls = (
            type(
                "_MockIPv6Server",
                (ThreadingHTTPServer,),
                {
                    "address_family": socket.AF_INET6,
                    "daemon_threads": True,
                    "allow_reuse_address": True,
                },
            )
            if host == "::1"
            else type(
                "_MockIPv4Server",
                (ThreadingHTTPServer,),
                {
                    "address_family": socket.AF_INET,
                    "daemon_threads": True,
                    "allow_reuse_address": True,
                },
            )
        )
        self._server = server_cls((host, 0), _MockHandler)
        self.host = host
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )

    def __enter__(self) -> _MockUpstreamServer:
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


def _find_unused_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 5.0,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        resp_body = resp.read()
        return resp.status, resp_headers, resp_body
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Security & structural invariants
# ---------------------------------------------------------------------------


def test_gateway_module_security_invariants() -> None:
    gateway_path = Path(__file__).resolve().parents[2] / "src" / "localcolab" / "gateway.py"
    source = gateway_path.read_text(encoding="utf-8")

    tree = ast.parse(source)
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module.split(".")[0])

    assert "subprocess" not in imported_modules
    assert "colab_cli" not in source

    forbidden_tokens = [
        ".".join(["0", "0", "0", "0"]),
        "pkill",
        "ngrok",
        "cloudflared",
        "password",
        "cookie",
    ]
    lowered = source.lower()
    for token in forbidden_tokens:
        assert token not in lowered


def test_gateway_config_and_input_validation() -> None:
    api_key = generate_api_key()

    with pytest.raises(InvalidInputError):
        LocalApiGateway(
            GatewayConfig(host="localhost", upstream_port=8081),
            api_key=api_key,
        )

    with pytest.raises(InvalidInputError):
        LocalApiGateway(
            GatewayConfig(host="127.0.0.1", upstream_host="example.com", upstream_port=8081),
            api_key=api_key,
        )

    with pytest.raises(InvalidInputError):
        LocalApiGateway(
            GatewayConfig(host="127.0.0.1", upstream_port=8081),
            api_key="   ",
        )

    with pytest.raises(InvalidInputError):
        LocalApiGateway(
            GatewayConfig(host="127.0.0.1", port=70000, upstream_port=8081),
            api_key=api_key,
        )

    with pytest.raises(InvalidInputError):
        LocalApiGateway(
            GatewayConfig(host="127.0.0.1", port=8080, upstream_port=0),
            api_key=api_key,
        )

    gw: LocalGatewayProtocol = LocalApiGateway(
        GatewayConfig(host="127.0.0.1", port=0, upstream_port=8081),
        api_key=api_key,
    )
    assert gw.host == "127.0.0.1"


def test_make_openai_error_payload_shape() -> None:
    payload = make_openai_error_payload(
        message="bad request",
        error_type="invalid_request_error",
        code="invalid_request",
        param="messages",
    )
    assert payload == {
        "error": {
            "message": "bad request",
            "type": "invalid_request_error",
            "param": "messages",
            "code": "invalid_request",
        }
    }


# ---------------------------------------------------------------------------
# AdmissionPolicy unit tests
# ---------------------------------------------------------------------------


def test_admission_policy_validation() -> None:
    with pytest.raises(InvalidInputError):
        AdmissionPolicy(parallel_limit=0)
    with pytest.raises(InvalidInputError):
        AdmissionPolicy(max_queue_size=-1)
    with pytest.raises(InvalidInputError):
        AdmissionPolicy(admission_rate_per_sec=0.0)
    with pytest.raises(InvalidInputError):
        AdmissionPolicy(admission_burst=0)


def test_admission_policy_token_bucket_and_refill() -> None:
    clock = _FakeClock(10.0)
    policy = AdmissionPolicy(
        parallel_limit=10,
        max_queue_size=4,
        admission_rate_per_sec=4.0,
        clock=clock,
    )

    leases: list[AdmissionLease] = []
    for _ in range(4):
        leases.append(policy.acquire(timeout=0.1))

    with pytest.raises(AdmissionRejectedError) as exc_info:
        policy.acquire(timeout=0.1)
    assert exc_info.value.reason == AdmissionRejectReason.RATE_LIMITED
    assert exc_info.value.retry_after is not None
    assert exc_info.value.retry_after >= 0.05

    # Advance 0.25s -> 1.0 token refilled at 4 req/s
    clock.advance(0.25)
    leases.append(policy.acquire(timeout=0.1))

    # Advance 10s -> capped at burst=4
    clock.advance(10.0)
    for _ in range(4):
        leases.append(policy.acquire(timeout=0.1))
    with pytest.raises(AdmissionRejectedError) as exc_info2:
        policy.acquire(timeout=0.1)
    assert exc_info2.value.reason == AdmissionRejectReason.RATE_LIMITED

    for lease in leases:
        lease.release()
        lease.release()  # idempotent double-release
    assert policy.snapshot() == (0, 0)


def test_admission_policy_fifo_queue_full_and_timeout() -> None:
    policy = AdmissionPolicy(
        parallel_limit=1,
        max_queue_size=2,
        admission_rate_per_sec=100.0,
        admission_burst=100,
    )

    holder = policy.acquire(timeout=1.0)
    assert policy.snapshot() == (1, 0)

    order: list[int] = []
    entered = [threading.Event(), threading.Event()]
    errors: list[AdmissionRejectedError] = []

    def waiter(idx: int) -> None:
        entered[idx].set()
        with policy.acquire(timeout=2.0):
            order.append(idx)

    t0 = threading.Thread(target=waiter, args=(0,))
    t0.start()
    entered[0].wait(timeout=1.0)
    # Wait until t0 is actually queued
    deadline = time.monotonic() + 1.0
    while policy.snapshot()[1] < 1 and time.monotonic() < deadline:
        time.sleep(0.005)

    t1 = threading.Thread(target=waiter, args=(1,))
    t1.start()
    entered[1].wait(timeout=1.0)
    while policy.snapshot()[1] < 2 and time.monotonic() < deadline:
        time.sleep(0.005)

    assert policy.snapshot() == (1, 2)

    # 3rd waiter hits QUEUE_FULL
    with pytest.raises(AdmissionRejectedError) as full_exc:
        policy.acquire(timeout=1.0)
    assert full_exc.value.reason == AdmissionRejectReason.QUEUE_FULL
    assert full_exc.value.retry_after == 1.0

    holder.release()
    t0.join(timeout=2.0)
    t1.join(timeout=2.0)
    assert order == [0, 1]
    assert not errors
    assert policy.snapshot() == (0, 0)

    # Queue timeout releases nothing and removes waiter from queue
    holder2 = policy.acquire(timeout=1.0)
    with pytest.raises(AdmissionRejectedError) as timeout_exc:
        policy.acquire(timeout=0.05)
    assert timeout_exc.value.reason == AdmissionRejectReason.QUEUE_TIMEOUT
    assert policy.snapshot() == (1, 0)
    holder2.release()
    assert policy.snapshot() == (0, 0)


def test_admission_policy_disconnect_and_close_wake_waiters() -> None:
    policy = AdmissionPolicy(
        parallel_limit=1,
        max_queue_size=4,
        admission_rate_per_sec=100.0,
        admission_burst=100,
    )
    holder = policy.acquire(timeout=1.0)
    caught: list[AdmissionRejectedError] = []

    def queued_worker() -> None:
        try:
            policy.acquire(timeout=10.0)
        except AdmissionRejectedError as exc:
            caught.append(exc)

    t = threading.Thread(target=queued_worker)
    t.start()
    deadline = time.monotonic() + 1.0
    while policy.snapshot()[1] < 1 and time.monotonic() < deadline:
        time.sleep(0.005)

    policy.mark_disconnected("ssh tunnel died")
    t.join(timeout=1.0)
    assert len(caught) == 1
    assert caught[0].reason == AdmissionRejectReason.UPSTREAM_DISCONNECTED
    assert policy.snapshot() == (1, 0)

    with pytest.raises(AdmissionRejectedError) as post_exc:
        policy.acquire(timeout=1.0)
    assert post_exc.value.reason == AdmissionRejectReason.UPSTREAM_DISCONNECTED
    holder.release()

    # Now test close() waking queued waiter on a fresh policy
    policy2 = AdmissionPolicy(
        parallel_limit=1,
        max_queue_size=4,
        admission_rate_per_sec=100.0,
        admission_burst=100,
    )
    holder2 = policy2.acquire(timeout=1.0)
    caught2: list[AdmissionRejectedError] = []

    def queued_worker2() -> None:
        try:
            policy2.acquire(timeout=10.0)
        except AdmissionRejectedError as exc:
            caught2.append(exc)

    t2 = threading.Thread(target=queued_worker2)
    t2.start()
    deadline = time.monotonic() + 1.0
    while policy2.snapshot()[1] < 1 and time.monotonic() < deadline:
        time.sleep(0.005)

    policy2.close()
    t2.join(timeout=1.0)
    assert len(caught2) == 1
    assert caught2[0].reason == AdmissionRejectReason.GATEWAY_STOPPING
    holder2.release()


# ---------------------------------------------------------------------------
# LocalApiGateway HTTP tests
# ---------------------------------------------------------------------------


def test_gateway_port_fallback_and_unavailable() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        busy_port = int(occupied.getsockname()[1])

        api_key = generate_api_key()
        gw_fallback = LocalApiGateway(
            GatewayConfig(
                host="127.0.0.1",
                port=busy_port,
                allow_port_fallback=True,
                upstream_port=8081,
            ),
            api_key=api_key,
        )
        with gw_fallback:
            assert gw_fallback.port != busy_port
            assert gw_fallback.port > 0
            assert gw_fallback.port_fallback_used is True
            assert gw_fallback.base_url == f"http://127.0.0.1:{gw_fallback.port}/v1"

        gw_strict = LocalApiGateway(
            GatewayConfig(
                host="127.0.0.1",
                port=busy_port,
                allow_port_fallback=False,
                upstream_port=8081,
            ),
            api_key=api_key,
        )
        with pytest.raises(PortUnavailableError):
            gw_strict.start()


def test_gateway_auth_path_and_body_validation() -> None:
    def upstream_handler(handler: BaseHTTPRequestHandler) -> None:
        payload = json.dumps({"ok": True}).encode("utf-8")
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)

    api_key = generate_api_key()
    log_records: list[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            log_records.append(record.getMessage())

    test_logger = logging.getLogger("test_gateway_auth")
    test_logger.handlers.clear()
    test_logger.addHandler(_ListHandler())
    test_logger.setLevel(logging.DEBUG)

    with _MockUpstreamServer(upstream_handler) as upstream:
        cfg = GatewayConfig(
            host="127.0.0.1",
            port=0,
            upstream_port=upstream.port,
            admission_rate_per_sec=100.0,
            admission_burst=100,
            max_request_body_bytes=64,
        )
        with LocalApiGateway(cfg, api_key=api_key, logger=test_logger) as gw:
            # Missing auth -> 401 + WWW-Authenticate
            status, headers, body = _request("127.0.0.1", gw.port, "GET", "/v1/models")
            assert status == HTTPStatus.UNAUTHORIZED
            assert headers.get("www-authenticate") == "Bearer"
            assert json.loads(body)["error"]["code"] == "invalid_api_key"

            # Query string api_key is rejected -> 401
            status, _, _ = _request("127.0.0.1", gw.port, "GET", f"/v1/models?api_key={api_key}")
            assert status == HTTPStatus.UNAUTHORIZED

            # Wrong bearer key -> 401
            status, _, _ = _request(
                "127.0.0.1",
                gw.port,
                "GET",
                "/v1/models",
                headers={"Authorization": "Bearer lc_sk_wrong_key"},
            )
            assert status == HTTPStatus.UNAUTHORIZED

            auth_headers = {"Authorization": f"Bearer {api_key}"}

            # Non-/v1/ and traversal paths -> 404
            for bad_path in ("/health", "/v1", "/v2/models", "/v1/../secret", "/v1/%2e%2e/x"):
                status, _, body = _request(
                    "127.0.0.1", gw.port, "GET", bad_path, headers=auth_headers
                )
                assert status == HTTPStatus.NOT_FOUND, bad_path
                assert json.loads(body)["error"]["code"] == "not_found"

            # Body > max_request_body_bytes -> 413
            oversized = json.dumps({"prompt": "x" * 100}).encode("utf-8")
            status, _, body = _request(
                "127.0.0.1",
                gw.port,
                "POST",
                "/v1/chat/completions",
                headers={**auth_headers, "Content-Type": "application/json"},
                body=oversized,
            )
            assert status == HTTPStatus.REQUEST_ENTITY_TOO_LARGE
            assert json.loads(body)["error"]["code"] == "request_too_large"

            # Invalid JSON -> 400
            status, _, body = _request(
                "127.0.0.1",
                gw.port,
                "POST",
                "/v1/chat/completions",
                headers={**auth_headers, "Content-Type": "application/json"},
                body=b"{bad json",
            )
            assert status == HTTPStatus.BAD_REQUEST
            assert json.loads(body)["error"]["code"] == "invalid_request"

            # Bad Content-Length via raw socket -> 400
            with socket.create_connection(("127.0.0.1", gw.port), timeout=3.0) as raw:
                raw.sendall(
                    (
                        f"POST /v1/chat/completions HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{gw.port}\r\n"
                        f"Authorization: Bearer {api_key}\r\n"
                        f"Content-Length: -5\r\n"
                        f"Connection: close\r\n\r\n"
                    ).encode("ascii")
                )
                chunks: list[bytes] = []
                while True:
                    chunk = raw.recv(4096)
                    if not chunk:
                        break
                    chunks.append(chunk)
                raw_resp = b"".join(chunks)
            assert b"400 Bad Request" in raw_resp
            assert b"invalid_request" in raw_resp

            metrics = gw.get_metrics()
            assert metrics.auth_rejected_requests == 3
            assert metrics.avg_latency_ms is None
            assert upstream.received_requests == []

    # Ensure API key never appeared in any log record
    for entry in log_records:
        assert api_key not in entry
        assert "lc_sk_wrong_key" not in entry


def test_gateway_forwards_non_streaming_strips_auth_and_tracks_usage() -> None:
    def upstream_handler(handler: BaseHTTPRequestHandler) -> None:
        if handler.path.startswith("/v1/models"):
            payload = json.dumps({"object": "list", "data": [{"id": "qwen"}]}).encode("utf-8")
        else:
            payload = json.dumps(
                {
                    "id": "chatcmpl-1",
                    "choices": [{"message": {"role": "assistant", "content": "hi"}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19},
                }
            ).encode("utf-8")
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)

    api_key = generate_api_key()
    with _MockUpstreamServer(upstream_handler) as upstream:
        cfg = GatewayConfig(
            host="127.0.0.1",
            port=0,
            upstream_port=upstream.port,
            admission_rate_per_sec=100.0,
            admission_burst=100,
        )
        with LocalApiGateway(cfg, api_key=api_key) as gw:
            status, _, body = _request(
                "127.0.0.1",
                gw.port,
                "GET",
                "/v1/models?limit=1",
                headers={"Authorization": f"Bearer {api_key}", "Keep-Alive": "timeout=5"},
            )
            assert status == 200
            assert json.loads(body)["data"][0]["id"] == "qwen"

            chat_req = {"model": "qwen", "messages": [{"role": "user", "content": "hi"}]}
            status, _, body = _request(
                "127.0.0.1",
                gw.port,
                "POST",
                "/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                body=json.dumps(chat_req).encode("utf-8"),
            )
            assert status == 200
            assert json.loads(body)["usage"]["total_tokens"] == 19

            metrics = gw.get_metrics()
            assert metrics.completed_requests == 2
            assert metrics.prompt_tokens == 12
            assert metrics.completion_tokens == 7
            assert metrics.total_tokens == 19
            assert metrics.avg_latency_ms is not None
            assert metrics.last_latency_ms is not None

        # Verify Authorization and hop-by-hop headers were stripped before upstream
        assert len(upstream.received_requests) == 2
        for req in upstream.received_requests:
            assert "authorization" not in req["headers"]
            assert "keep-alive" not in req["headers"]
        assert upstream.received_requests[0]["path"] == "/v1/models?limit=1"


def test_gateway_streaming_incremental_flush_and_usage() -> None:
    release_second_event = threading.Event()

    def upstream_handler(handler: BaseHTTPRequestHandler) -> None:
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Cache-Control", "no-cache")
        handler.end_headers()

        first = b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
        handler.wfile.write(first)
        handler.wfile.flush()

        release_second_event.wait(timeout=3.0)
        usage_event = json.dumps(
            {
                "choices": [],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
        )
        second = f"data: {usage_event}\n\ndata: [DONE]\n\n".encode()
        handler.wfile.write(second)
        handler.wfile.flush()

    api_key = generate_api_key()
    with _MockUpstreamServer(upstream_handler) as upstream:
        cfg = GatewayConfig(
            host="127.0.0.1",
            port=0,
            upstream_port=upstream.port,
            admission_rate_per_sec=100.0,
            admission_burst=100,
        )
        with LocalApiGateway(cfg, api_key=api_key) as gw:
            conn = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=5.0)
            try:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps({"stream": True, "messages": []}).encode("utf-8"),
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                )
                resp = conn.getresponse()
                assert resp.status == 200
                assert resp.getheader("Cache-Control") == "no-cache"
                assert resp.getheader("X-Accel-Buffering") == "no"
                assert resp.getheader("Transfer-Encoding") == "chunked"

                # First SSE event must arrive BEFORE second event is released (no buffering)
                first_chunk = resp.read1(4096)
                assert b'"hello"' in first_chunk
                assert gw.get_metrics().in_flight_requests == 1

                release_second_event.set()
                rest = resp.read()
                assert b"[DONE]" in rest
            finally:
                conn.close()

            metrics = gw.get_metrics()
            assert metrics.streaming_requests == 1
            assert metrics.completed_requests == 1
            assert metrics.prompt_tokens == 10
            assert metrics.completion_tokens == 5
            assert metrics.total_tokens == 15
            assert metrics.in_flight_requests == 0


def test_gateway_streaming_midstream_disconnect_does_not_hang() -> None:
    def upstream_handler(handler: BaseHTTPRequestHandler) -> None:
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        first = b'data: {"choices":[{"delta":{"content":"part"}}]}\n\n'
        handler.wfile.write(f"{len(first):x}\r\n".encode("ascii") + first + b"\r\n")
        handler.wfile.flush()
        # Abruptly drop upstream connection without sending 0\r\n\r\n chunk terminator
        handler.close_connection = True

    api_key = generate_api_key()
    with _MockUpstreamServer(upstream_handler) as upstream:
        cfg = GatewayConfig(
            host="127.0.0.1",
            port=0,
            upstream_port=upstream.port,
            admission_rate_per_sec=100.0,
            admission_burst=100,
        )
        with LocalApiGateway(cfg, api_key=api_key) as gw:
            status, _, body = _request(
                "127.0.0.1",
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
            assert status == 200
            assert b'"part"' in body
            assert b"upstream_disconnected" in body
            assert b"[DONE]" in body
            assert gw.is_upstream_available is False

            # Subsequent request fails fast with 503 upstream_disconnected
            status2, _, body2 = _request(
                "127.0.0.1",
                gw.port,
                "GET",
                "/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            assert status2 == HTTPStatus.SERVICE_UNAVAILABLE
            assert json.loads(body2)["error"]["code"] == "upstream_disconnected"


def test_gateway_rate_limit_queue_full_timeout_and_health_check() -> None:
    hold_upstream = threading.Event()

    def slow_upstream(handler: BaseHTTPRequestHandler) -> None:
        hold_upstream.wait(timeout=2.0)
        payload = json.dumps({"ok": True}).encode("utf-8")
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)

    api_key = generate_api_key()

    # 1. Rate limit exceeded -> 429 + Retry-After
    with _MockUpstreamServer(slow_upstream) as upstream:
        hold_upstream.set()
        cfg = GatewayConfig(
            host="127.0.0.1",
            port=0,
            upstream_port=upstream.port,
            admission_rate_per_sec=1.0,
            admission_burst=1,
        )
        with LocalApiGateway(cfg, api_key=api_key) as gw:
            auth_hdr = {"Authorization": f"Bearer {api_key}"}
            s1, _, _ = _request("127.0.0.1", gw.port, "GET", "/v1/models", headers=auth_hdr)
            assert s1 == 200
            s2, h2, b2 = _request("127.0.0.1", gw.port, "GET", "/v1/models", headers=auth_hdr)
            assert s2 == HTTPStatus.TOO_MANY_REQUESTS
            assert "retry-after" in h2
            assert json.loads(b2)["error"]["code"] == "rate_limit_exceeded"
            assert gw.get_metrics().rate_limited_requests == 1

    # 2. Queue full -> 503 queue_full with Retry-After: 1
    hold_upstream.clear()
    with _MockUpstreamServer(slow_upstream) as upstream:
        cfg = GatewayConfig(
            host="127.0.0.1",
            port=0,
            upstream_port=upstream.port,
            parallel_limit=1,
            max_queue_size=1,
            admission_rate_per_sec=100.0,
            admission_burst=100,
            request_timeout_seconds=3.0,
        )
        with LocalApiGateway(cfg, api_key=api_key) as gw:
            results: list[int] = []

            def worker() -> None:
                st, _, _ = _request(
                    "127.0.0.1",
                    gw.port,
                    "GET",
                    "/v1/models",
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                results.append(st)

            t1 = threading.Thread(target=worker)
            t1.start()
            deadline = time.monotonic() + 1.0
            while gw.get_metrics().in_flight_requests < 1 and time.monotonic() < deadline:
                time.sleep(0.005)

            t2 = threading.Thread(target=worker)
            t2.start()
            while gw.get_metrics().queued_requests < 1 and time.monotonic() < deadline:
                time.sleep(0.005)

            s3, h3, b3 = _request(
                "127.0.0.1",
                gw.port,
                "GET",
                "/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            assert s3 == HTTPStatus.SERVICE_UNAVAILABLE
            assert h3.get("retry-after") == "1"
            assert json.loads(b3)["error"]["code"] == "queue_full"
            assert gw.get_metrics().queue_rejected_requests == 1

            hold_upstream.set()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)
            assert results == [200, 200]

    # 3. Upstream timeout -> 504 upstream_timeout
    hold_upstream.clear()
    with _MockUpstreamServer(slow_upstream) as upstream:
        cfg = GatewayConfig(
            host="127.0.0.1",
            port=0,
            upstream_port=upstream.port,
            request_timeout_seconds=0.15,
            admission_rate_per_sec=100.0,
            admission_burst=100,
        )
        with LocalApiGateway(cfg, api_key=api_key) as gw:
            st, _, body = _request(
                "127.0.0.1",
                gw.port,
                "GET",
                "/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            assert st == HTTPStatus.GATEWAY_TIMEOUT
            assert json.loads(body)["error"]["code"] == "upstream_timeout"
            assert gw.get_metrics().timeout_requests == 1
        hold_upstream.set()

    # 4. Health check false -> 503 upstream_disconnected
    unused_port = _find_unused_port()
    with LocalApiGateway(
        GatewayConfig(host="127.0.0.1", port=0, upstream_port=unused_port),
        api_key=api_key,
        upstream_health_check=lambda: False,
    ) as gw:
        st, _, body = _request(
            "127.0.0.1",
            gw.port,
            "GET",
            "/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        assert st == HTTPStatus.SERVICE_UNAVAILABLE
        assert json.loads(body)["error"]["code"] == "upstream_disconnected"
        assert gw.is_upstream_available is False

    # 5. Upstream connection error -> 503 upstream_disconnected
    with LocalApiGateway(
        GatewayConfig(host="127.0.0.1", port=0, upstream_port=unused_port),
        api_key=api_key,
    ) as gw:
        st, _, body = _request(
            "127.0.0.1",
            gw.port,
            "GET",
            "/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        assert st == HTTPStatus.SERVICE_UNAVAILABLE
        assert json.loads(body)["error"]["code"] == "upstream_disconnected"
        assert gw.get_metrics().upstream_disconnected_requests == 1


def test_gateway_ipv6_loopback_forwarding() -> None:
    def upstream_handler(handler: BaseHTTPRequestHandler) -> None:
        payload = json.dumps({"ipv6": True}).encode("utf-8")
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)

    api_key = generate_api_key()
    with _MockUpstreamServer(upstream_handler, host="::1") as upstream:
        cfg = GatewayConfig(
            host="::1",
            port=0,
            upstream_host="::1",
            upstream_port=upstream.port,
            admission_rate_per_sec=100.0,
            admission_burst=100,
        )
        with LocalApiGateway(cfg, api_key=api_key) as gw:
            assert gw.base_url == f"http://[::1]:{gw.port}/v1"
            status, _, body = _request(
                "::1",
                gw.port,
                "GET",
                "/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            assert status == 200
            assert json.loads(body) == {"ipv6": True}
