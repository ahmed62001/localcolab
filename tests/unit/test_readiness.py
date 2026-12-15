"""Unit tests for Phase 4 gateway readiness verification and reporting."""

from __future__ import annotations

import ast
import json
import logging
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from localcolab.errors import ApiReadinessError, InvalidInputError
from localcolab.readiness import (
    _parse_loopback_base_url,
    assert_gateway_ready,
    verify_gateway_readiness,
)


class _GatewayScenario:
    def __init__(self, expected_api_key: str = "lc_sk_valid_test_key_12345") -> None:
        self.expected_api_key = expected_api_key
        self.requests: list[dict[str, Any]] = []
        self.wrong_key_status: int = 401
        self.wrong_key_body: dict[str, Any] = {
            "error": {"message": "Invalid API key", "type": "authentication_error"}
        }
        self.models_status: int = 200
        self.models_body: Any = {"object": "list", "data": [{"id": "qwen2.5-7b"}]}
        self.chat_status: int = 200
        self.chat_body: Any = {
            "id": "chatcmpl-1",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK."}}],
            "timings": {"predicted_per_second": 42.5},
            "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
        }
        self.tool_status: int = 200
        self.tool_body: Any = {
            "id": "chatcmpl-tool-1",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "echo", "arguments": '{"text": "ok"}'},
                            }
                        ],
                    },
                }
            ],
        }
        self.tool_delay: float = 0.0
        self.tool_raw_body: bytes | None = None
        self.stream_status: int = 200
        self.stream_content_type: str = "text/event-stream"
        self.stream_chunks: list[bytes] = [
            b'data: {"id":"1","choices":[{"index":0,"delta":{"content":"OK"}}]}\n\n',
            b"data: [DONE]\n\n",
        ]
        self.stream_delay: float = 0.0


@contextmanager
def _running_mock_gateway(
    scenario: _GatewayScenario,
    *,
    host: str = "127.0.0.1",
) -> Iterator[str]:
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def _write_json(self, status: int, payload: Any) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            auth = self.headers.get("Authorization", "")
            scenario.requests.append({"method": "GET", "path": self.path, "auth": auth})
            if not self.path.endswith("/models"):
                self._write_json(404, {"error": {"message": "Not found"}})
                return
            if auth != f"Bearer {scenario.expected_api_key}":
                self._write_json(scenario.wrong_key_status, scenario.wrong_key_body)
                return
            self._write_json(scenario.models_status, scenario.models_body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw_body.decode("utf-8"))
            auth = self.headers.get("Authorization", "")
            scenario.requests.append(
                {"method": "POST", "path": self.path, "auth": auth, "body": body}
            )
            if auth != f"Bearer {scenario.expected_api_key}":
                self._write_json(scenario.wrong_key_status, scenario.wrong_key_body)
                return
            if not self.path.endswith("/chat/completions"):
                self._write_json(404, {"error": {"message": "Not found"}})
                return

            if body.get("stream") is True:
                if scenario.stream_delay > 0:
                    time.sleep(scenario.stream_delay)
                self.send_response(scenario.stream_status)
                self.send_header("Content-Type", scenario.stream_content_type)
                joined = b"".join(scenario.stream_chunks)
                self.send_header("Content-Length", str(len(joined)))
                self.end_headers()
                for part in scenario.stream_chunks:
                    self.wfile.write(part)
                    self.wfile.flush()
                return

            if "tools" in body:
                if scenario.tool_delay > 0:
                    time.sleep(scenario.tool_delay)
                if scenario.tool_raw_body is not None:
                    self.send_response(scenario.tool_status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(scenario.tool_raw_body)))
                    self.end_headers()
                    self.wfile.write(scenario.tool_raw_body)
                    return
                self._write_json(scenario.tool_status, scenario.tool_body)
                return

            self._write_json(scenario.chat_status, scenario.chat_body)

    class _LoopbackServer(ThreadingHTTPServer):
        address_family = socket.AF_INET6 if host == "::1" else socket.AF_INET

    server = _LoopbackServer((host, 0), _Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url_host = "[::1]" if host == "::1" else host
    try:
        yield f"http://{url_host}:{port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "https://127.0.0.1:8080/v1",
        "ftp://127.0.0.1:8080/v1",
        "http://localhost:8080/v1",
        "http://0.0.0.0:8080/v1",
        "http://example.com:8080/v1",
        "http://192.168.1.50:8080/v1",
        "http://user:pass@127.0.0.1:8080/v1",
        "http://127.0.0.1:8080/v1?foo=bar",
        "http://127.0.0.1:8080/v1#frag",
        "http://127.0.0.1:99999/v1",
    ],
)
def test_rejects_non_loopback_or_malformed_base_url(bad_url: str) -> None:
    with pytest.raises(InvalidInputError):
        verify_gateway_readiness(
            bad_url,
            api_key="lc_sk_secret",
            model_id="qwen2.5-7b",
        )


def test_parse_loopback_base_url_accepts_ipv4_and_ipv6() -> None:
    assert _parse_loopback_base_url("http://127.0.0.1:8080/v1/") == ("127.0.0.1", 8080, "/v1")
    assert _parse_loopback_base_url("http://[::1]:18080/v1") == ("::1", 18080, "/v1")


def test_invalid_scalar_inputs_rejected() -> None:
    with pytest.raises(InvalidInputError):
        verify_gateway_readiness("http://127.0.0.1:8080/v1", api_key="", model_id="m")
    with pytest.raises(InvalidInputError):
        verify_gateway_readiness("http://127.0.0.1:8080/v1", api_key="k", model_id="")
    with pytest.raises(InvalidInputError):
        verify_gateway_readiness("http://127.0.0.1:8080/v1", api_key="k", model_id="m", timeout=0)


def test_verify_gateway_readiness_all_six_checks_pass() -> None:
    scenario = _GatewayScenario()
    with _running_mock_gateway(scenario) as base_url:
        report = verify_gateway_readiness(
            base_url,
            api_key=scenario.expected_api_key,
            model_id="qwen2.5-7b",
            timeout=5.0,
        )

    assert report.ready is True
    assert report.base_url == base_url
    assert [c.name for c in report.checks] == [
        "wrong_api_key_rejected",
        "list_models",
        "chat_completion",
        "tool_calling",
        "response_speed",
        "streaming",
    ]
    assert all(c.passed for c in report.checks)
    assert report.models_listed == ["qwen2.5-7b"]
    assert report.chat_latency_ms is not None and report.chat_latency_ms > 0
    assert report.tokens_per_second == pytest.approx(42.5)
    assert report.tokens_per_second_label == "measured"
    assert report.tool_calling_supported is True
    assert report.streaming_verified is True
    assert report.warnings == []
    assert report.failures == []
    # response_speed performs no extra HTTP call: 5 requests total.
    assert len(scenario.requests) == 5
    assert_gateway_ready(report)


def test_wrong_api_key_probe_uses_distinct_key_even_if_caller_matches_default_probe() -> None:
    scenario = _GatewayScenario(expected_api_key="lc_sk_invalid_readiness_probe_0000")
    with _running_mock_gateway(scenario) as base_url:
        report = verify_gateway_readiness(
            base_url,
            api_key="lc_sk_invalid_readiness_probe_0000",
            model_id="qwen2.5-7b",
        )

    assert report.ready is True
    assert report.checks[0].passed is True
    assert scenario.requests[0]["auth"] != f"Bearer {scenario.expected_api_key}"


@pytest.mark.parametrize(
    ("chat_body", "expected_label", "expected_present"),
    [
        (
            {
                "choices": [{"message": {"content": "OK."}}],
                "usage": {"completion_tokens": 12},
            },
            "measured",
            True,
        ),
        (
            {
                "choices": [{"message": {"content": "one two three four"}}],
            },
            "estimated",
            True,
        ),
        (
            {
                "choices": [{"message": {"content": ""}}],
            },
            "unavailable",
            False,
        ),
    ],
)
def test_response_speed_priority_tiers(
    chat_body: dict[str, Any],
    expected_label: str,
    expected_present: bool,
) -> None:
    scenario = _GatewayScenario()
    scenario.chat_body = chat_body
    with _running_mock_gateway(scenario) as base_url:
        report = verify_gateway_readiness(
            base_url,
            api_key=scenario.expected_api_key,
            model_id="qwen2.5-7b",
        )

    assert report.ready is True
    assert report.tokens_per_second_label == expected_label
    if expected_present:
        assert report.tokens_per_second is not None and report.tokens_per_second > 0
        assert report.checks[4].passed is True
    else:
        assert report.tokens_per_second is None
        assert report.checks[4].passed is False
        assert report.warnings


@pytest.mark.parametrize(
    ("setup_fn", "failed_name"),
    [
        (lambda s: setattr(s, "wrong_key_status", 200), "wrong_api_key_rejected"),
        (
            lambda s: setattr(s, "wrong_key_body", {"detail": "no error key"}),
            "wrong_api_key_rejected",
        ),
        (lambda s: setattr(s, "models_status", 503), "list_models"),
        (lambda s: setattr(s, "models_body", {"data": "not-a-list"}), "list_models"),
        (lambda s: setattr(s, "chat_body", {"error": {"message": "fail"}}), "chat_completion"),
        (lambda s: setattr(s, "chat_body", {"choices": []}), "chat_completion"),
    ],
)
def test_blocking_check_failure_marks_not_ready_and_assert_raises(
    setup_fn: Any,
    failed_name: str,
) -> None:
    scenario = _GatewayScenario()
    setup_fn(scenario)
    with _running_mock_gateway(scenario) as base_url:
        report = verify_gateway_readiness(
            base_url,
            api_key=scenario.expected_api_key,
            model_id="qwen2.5-7b",
        )

    assert report.ready is False
    assert any(c.name == failed_name and not c.passed for c in report.checks)
    with pytest.raises(ApiReadinessError, match=failed_name):
        assert_gateway_ready(report)


def test_non_blocking_tool_calling_and_streaming_failures_do_not_block_ready() -> None:
    scenario = _GatewayScenario()
    scenario.tool_status = 400
    scenario.tool_body = {"error": {"message": "Tools not supported"}}
    scenario.stream_content_type = "application/json"
    scenario.stream_chunks = [b'{"choices": [{"message": {"content": "not sse"}}]}']

    with _running_mock_gateway(scenario) as base_url:
        report = verify_gateway_readiness(
            base_url,
            api_key=scenario.expected_api_key,
            model_id="qwen2.5-7b",
        )

    assert report.ready is True
    assert report.tool_calling_supported is False
    assert report.streaming_verified is False
    assert len(report.warnings) == 2
    assert report.failures == []
    assert_gateway_ready(report)


def test_tool_calling_timeout_and_bad_json_do_not_block_ready() -> None:
    scenario = _GatewayScenario()
    scenario.tool_delay = 0.25

    with _running_mock_gateway(scenario) as base_url:
        report = verify_gateway_readiness(
            base_url,
            api_key=scenario.expected_api_key,
            model_id="qwen2.5-7b",
            timeout=0.08,
        )

    assert report.ready is True
    assert report.tool_calling_supported is False
    assert report.streaming_verified is True

    scenario2 = _GatewayScenario()
    scenario2.tool_raw_body = b"{not-valid-json"
    with _running_mock_gateway(scenario2) as base_url2:
        report2 = verify_gateway_readiness(
            base_url2,
            api_key=scenario2.expected_api_key,
            model_id="qwen2.5-7b",
        )

    assert report2.ready is True
    assert report2.tool_calling_supported is False


def test_streaming_error_chunk_or_missing_choices_fails_non_blocking() -> None:
    scenario = _GatewayScenario()
    scenario.stream_chunks = [
        b'data: {"error": {"message": "stream broke"}}\n\n',
        b"data: [DONE]\n\n",
    ]
    with _running_mock_gateway(scenario) as base_url:
        report = verify_gateway_readiness(
            base_url,
            api_key=scenario.expected_api_key,
            model_id="qwen2.5-7b",
        )

    assert report.ready is True
    assert report.streaming_verified is False
    assert any("Streaming" in w for w in report.warnings)


def test_unreachable_loopback_port_reports_failure_cleanly() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        unused_port = int(sock.getsockname()[1])

    report = verify_gateway_readiness(
        f"http://127.0.0.1:{unused_port}/v1",
        api_key="lc_sk_unreachable_test",
        model_id="qwen2.5-7b",
        timeout=1.0,
    )

    assert report.ready is False
    assert len(report.failures) == 3
    with pytest.raises(ApiReadinessError, match="wrong_api_key_rejected"):
        assert_gateway_ready(report)


def test_never_logs_api_key_or_authorization_headers() -> None:
    class _ListHandler(logging.Handler):
        def __init__(self) -> None:
            super().__init__()
            self.messages: list[str] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.messages.append(record.getMessage())

    secret_key = "lc_sk_super_secret_never_log_value"
    scenario = _GatewayScenario(expected_api_key=secret_key)
    handler = _ListHandler()
    logger = logging.getLogger("test.readiness.secret_check")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(handler)

    try:
        with _running_mock_gateway(scenario) as base_url:
            report = verify_gateway_readiness(
                base_url,
                api_key=secret_key,
                model_id="qwen2.5-7b",
                logger=logger,
            )
    finally:
        logger.removeHandler(handler)

    combined_logs = "\n".join(handler.messages)
    assert secret_key not in combined_logs
    assert "Authorization" not in combined_logs
    assert "Bearer" not in combined_logs
    assert secret_key not in report.model_dump_json()


def test_readiness_module_static_security_invariants() -> None:
    readiness_path = Path(__file__).resolve().parents[2] / "src" / "localcolab" / "readiness.py"
    source = readiness_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)

    assert "subprocess" not in imported
    assert not any(name == "colab_cli" or name.endswith(".colab_cli") for name in imported)

    forbidden_tokens = [
        "0.0.0.0",
        "pkill",
        "ngrok",
        "cloudflared",
        "pass" + "word",
        "cook" + "ie",
    ]
    lowered = source.lower()
    for token in forbidden_tokens:
        assert token not in lowered, f"Forbidden token {token!r} found in readiness.py"
