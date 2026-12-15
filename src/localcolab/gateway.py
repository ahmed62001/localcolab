"""Loopback-only OpenAI-compatible HTTP gateway, admission control, and streaming proxy."""

from __future__ import annotations

import hmac
import http.client
import json
import logging
import math
import socket
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, TypeGuard
from urllib.parse import unquote, urlsplit

from localcolab.errors import InvalidInputError, PortUnavailableError
from localcolab.protocol import (
    DEFAULT_ADMISSION_RATE_PER_SEC,
    DEFAULT_MAX_QUEUE_SIZE,
    DEFAULT_PARALLEL_TARGET,
    GatewayConfig,
    GatewayMetricsSnapshot,
)

_ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1"})
_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)
_STRIPPED_UPSTREAM_HEADERS = _HOP_BY_HOP_HEADERS | frozenset(
    {
        "authorization",
        "host",
        "content-length",
        "accept-encoding",
    }
)
_STREAM_READ_SIZE = 4096
_MAX_SSE_LINE_BYTES = 256 * 1024
_DEFAULT_CLIENT_SOCKET_TIMEOUT_SECONDS = 15.0
_MIN_MAX_CONCURRENT_CONNECTIONS = 24
_MAX_CHUNK_TRAILER_LINES = 32
_MAX_CHUNK_TRAILER_BYTES = 8192


def make_openai_error_payload(
    *,
    message: str,
    error_type: str,
    code: str,
    param: str | None = None,
) -> dict[str, Any]:
    """Build a standard OpenAI-compatible JSON error response body."""
    return {
        "error": {
            "message": message,
            "type": error_type,
            "param": param,
            "code": code,
        }
    }


class AdmissionRejectReason(StrEnum):
    """Deterministic rejection or abort reasons from `AdmissionPolicy`."""

    RATE_LIMITED = "rate_limited"
    QUEUE_FULL = "queue_full"
    QUEUE_TIMEOUT = "queue_timeout"
    UPSTREAM_DISCONNECTED = "upstream_disconnected"
    GATEWAY_STOPPING = "gateway_stopping"


class AdmissionRejectedError(Exception):
    """Raised when `AdmissionPolicy` rejects or aborts an admission request."""

    def __init__(
        self,
        reason: AdmissionRejectReason,
        *,
        retry_after: float | None = None,
        detail: str | None = None,
    ) -> None:
        self.reason = reason
        self.retry_after = retry_after
        self.detail = detail
        message = f"Admission rejected ({reason.value})"
        if detail:
            message = f"{message}: {detail}"
        super().__init__(message)


@dataclass(slots=True)
class _QueuedWaiter:
    """FIFO queue entry protected by `AdmissionPolicy._cond`."""

    granted: bool = False
    abort_reason: AdmissionRejectReason | None = None


class AdmissionLease:
    """Idempotent context manager releasing an acquired concurrency slot exactly once."""

    def __init__(self, policy: AdmissionPolicy) -> None:
        self._policy = policy
        self._lock = threading.Lock()
        self._released = False

    @property
    def released(self) -> bool:
        """Return whether this lease has already been released."""
        with self._lock:
            return self._released

    def release(self) -> None:
        """Release the held admission slot back to the policy (idempotent)."""
        with self._lock:
            if self._released:
                return
            self._released = True
        self._policy.release()

    def __enter__(self) -> AdmissionLease:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


class AdmissionPolicy:
    """Thread-safe token-bucket rate limiter and bounded FIFO concurrency queue."""

    def __init__(
        self,
        *,
        parallel_limit: int = DEFAULT_PARALLEL_TARGET,
        max_queue_size: int = DEFAULT_MAX_QUEUE_SIZE,
        admission_rate_per_sec: float = DEFAULT_ADMISSION_RATE_PER_SEC,
        admission_burst: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if parallel_limit < 1:
            raise InvalidInputError(
                summary=f"Invalid parallel_limit {parallel_limit}; must be >= 1.",
                suggested_fix="Set parallel_limit to at least 1.",
            )
        if max_queue_size < 0:
            raise InvalidInputError(
                summary=f"Invalid max_queue_size {max_queue_size}; must be >= 0.",
                suggested_fix="Set max_queue_size to 0 or greater.",
            )
        if admission_rate_per_sec <= 0:
            raise InvalidInputError(
                summary=(f"Invalid admission_rate_per_sec {admission_rate_per_sec}; must be > 0."),
                suggested_fix="Set admission_rate_per_sec to a positive number.",
            )

        resolved_burst = (
            max(1, int(admission_rate_per_sec)) if admission_burst is None else admission_burst
        )
        if resolved_burst < 1:
            raise InvalidInputError(
                summary=f"Invalid admission_burst {resolved_burst}; must be >= 1.",
                suggested_fix="Set admission_burst to at least 1 or omit it.",
            )

        self._parallel_limit = parallel_limit
        self._max_queue_size = max_queue_size
        self._rate = float(admission_rate_per_sec)
        self._burst = float(resolved_burst)
        self._clock = clock

        self._cond = threading.Condition()
        self._tokens = float(resolved_burst)
        self._last_refill = self._clock()
        self._in_flight = 0
        self._wait_queue: deque[_QueuedWaiter] = deque()
        self._closed = False
        self._disconnected = False
        self._disconnect_reason: str | None = None

    def acquire(self, timeout: float | None = None) -> AdmissionLease:
        """Acquire a rate-limited concurrency lease, waiting FIFO if slots are busy."""
        with self._cond:
            if self._closed:
                raise AdmissionRejectedError(
                    reason=AdmissionRejectReason.GATEWAY_STOPPING,
                    detail=self._disconnect_reason or "Gateway is stopping.",
                )
            if self._disconnected:
                raise AdmissionRejectedError(
                    reason=AdmissionRejectReason.UPSTREAM_DISCONNECTED,
                    detail=self._disconnect_reason or "Upstream disconnected.",
                )

            now = self._clock()
            elapsed = max(0.0, now - self._last_refill)
            if elapsed > 0.0:
                self._tokens = min(self._burst, self._tokens + elapsed * self._rate)
                self._last_refill = now

            if self._tokens < 1.0:
                retry_after = max(0.05, (1.0 - self._tokens) / self._rate)
                raise AdmissionRejectedError(
                    reason=AdmissionRejectReason.RATE_LIMITED,
                    retry_after=retry_after,
                    detail="Local gateway request rate limit exceeded.",
                )

            self._tokens -= 1.0

            if self._in_flight < self._parallel_limit and not self._wait_queue:
                self._in_flight += 1
                return AdmissionLease(self)

            if len(self._wait_queue) >= self._max_queue_size:
                raise AdmissionRejectedError(
                    reason=AdmissionRejectReason.QUEUE_FULL,
                    retry_after=1.0,
                    detail="Local gateway request queue is full.",
                )

            waiter = _QueuedWaiter()
            self._wait_queue.append(waiter)
            deadline = None if timeout is None else (self._clock() + max(0.0, timeout))

            while not waiter.granted and waiter.abort_reason is None:
                if self._closed:
                    waiter.abort_reason = AdmissionRejectReason.GATEWAY_STOPPING
                    break
                if self._disconnected:
                    waiter.abort_reason = AdmissionRejectReason.UPSTREAM_DISCONNECTED
                    break
                if deadline is not None:
                    remaining = deadline - self._clock()
                    if remaining <= 0.0:
                        break
                    if not self._cond.wait(timeout=remaining):
                        break
                else:
                    self._cond.wait()

            if waiter.granted:
                return AdmissionLease(self)

            try:
                self._wait_queue.remove(waiter)
            except ValueError:
                pass

            if waiter.abort_reason is not None:
                raise AdmissionRejectedError(
                    reason=waiter.abort_reason,
                    detail=self._disconnect_reason,
                )

            raise AdmissionRejectedError(
                reason=AdmissionRejectReason.QUEUE_TIMEOUT,
                detail="Timed out waiting in local gateway queue.",
            )

    def release(self) -> None:
        """Release an active concurrency slot or hand it directly to the oldest FIFO waiter."""
        with self._cond:
            if self._wait_queue and not self._closed and not self._disconnected:
                waiter = self._wait_queue.popleft()
                waiter.granted = True
                self._cond.notify_all()
                return
            if self._in_flight > 0:
                self._in_flight -= 1
            self._cond.notify_all()

    def mark_disconnected(self, reason: str) -> None:
        """Mark upstream disconnected and immediately abort all queued waiters."""
        with self._cond:
            if not self._disconnected:
                self._disconnected = True
                self._disconnect_reason = reason
            elif self._disconnect_reason is None:
                self._disconnect_reason = reason
            while self._wait_queue:
                waiter = self._wait_queue.popleft()
                waiter.abort_reason = AdmissionRejectReason.UPSTREAM_DISCONNECTED
            self._cond.notify_all()

    def close(self) -> None:
        """Close the policy for gateway shutdown and abort all queued waiters."""
        with self._cond:
            self._closed = True
            while self._wait_queue:
                waiter = self._wait_queue.popleft()
                waiter.abort_reason = AdmissionRejectReason.GATEWAY_STOPPING
            self._cond.notify_all()

    def snapshot(self) -> tuple[int, int]:
        """Return `(in_flight, queued)` counts atomically."""
        with self._cond:
            return (self._in_flight, len(self._wait_queue))


def _extract_bearer_token(header_value: str | None) -> str | None:
    if not header_value or not header_value.isascii():
        return None
    parts = header_value.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1]
    return token if token and token.isascii() else None


def _has_obs_fold_or_crlf_headers(headers: Any) -> bool:
    """Return True if any header name or value contains CR, LF, or NUL (e.g. obs-fold)."""
    for name, value in headers.items():
        if "\r" in name or "\n" in name or "\x00" in name:
            return True
        if "\r" in value or "\n" in value or "\x00" in value:
            return True
    return False


def _is_allowed_loopback_host_header(raw_host: str) -> bool:
    """Return True iff `raw_host` is a single loopback Host (`127.0.0.1`, `[::1]`, `localhost`)."""
    if not raw_host or not raw_host.isascii():
        return False
    if any(ord(ch) <= 0x20 or ord(ch) >= 0x7F for ch in raw_host):
        return False
    if raw_host.startswith("["):
        end_bracket = raw_host.find("]")
        if end_bracket == -1:
            return False
        addr = raw_host[1:end_bracket]
        if addr != "::1":
            return False
        rest = raw_host[end_bracket + 1 :]
        if not rest:
            return True
        if not rest.startswith(":"):
            return False
        port_str = rest[1:]
        return port_str.isdigit() and 1 <= int(port_str) <= 65535

    if ":" in raw_host:
        hostname, port_str = raw_host.rsplit(":", 1)
        if ":" in hostname or not port_str.isdigit() or not (1 <= int(port_str) <= 65535):
            return False
    else:
        hostname = raw_host
    return hostname.lower() in {"127.0.0.1", "localhost"}


def _has_invalid_target_chars(raw_target: str) -> bool:
    """Return True if the request target contains control, whitespace, or non-ASCII characters."""
    return any(ord(ch) <= 0x20 or ord(ch) >= 0x7F for ch in raw_target)


def _is_valid_v1_path(raw_target: str) -> bool:
    if not raw_target or not raw_target.startswith("/"):
        return False
    if _has_invalid_target_chars(raw_target):
        return False
    try:
        parsed = urlsplit(raw_target)
    except ValueError:
        return False
    raw_path = parsed.path
    if not raw_path.startswith("/v1/"):
        return False
    decoded_path = unquote(raw_path)
    if not decoded_path.startswith("/v1/"):
        return False
    if "\\" in raw_path or "\\" in decoded_path:
        return False
    if ".." in raw_path or ".." in decoded_path:
        return False
    return True


def _is_non_negative_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _extract_usage_counts(payload: Any) -> tuple[int, int, int] | None:
    if not isinstance(payload, dict):
        return None
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None
    raw_prompt = usage.get("prompt_tokens")
    raw_completion = usage.get("completion_tokens")
    raw_total = usage.get("total_tokens")

    has_any = False
    prompt = 0
    completion = 0
    if _is_non_negative_int(raw_prompt):
        prompt = int(raw_prompt)
        has_any = True
    if _is_non_negative_int(raw_completion):
        completion = int(raw_completion)
        has_any = True
    if _is_non_negative_int(raw_total):
        total = int(raw_total)
        has_any = True
    elif has_any:
        total = prompt + completion
    else:
        return None
    return (prompt, completion, total)


def _build_upstream_headers(headers: Any) -> dict[str, str]:
    connection_tokens: set[str] = set()
    for raw_conn in headers.get_all("Connection", []):
        for item in raw_conn.split(","):
            name = item.strip().lower()
            if name:
                connection_tokens.add(name)

    excluded = _STRIPPED_UPSTREAM_HEADERS | connection_tokens
    forwarded: dict[str, str] = {}
    for name, value in headers.items():
        if name.lower() in excluded:
            continue
        forwarded[name] = value
    forwarded["Connection"] = "close"
    return forwarded


class _StreamingUsageTracker:
    """Incrementally scans SSE lines with a bounded line buffer for `usage` metadata."""

    def __init__(self) -> None:
        self._buffer = bytearray()
        self._discard_until_newline = False
        self._seen_usage = False
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        start = 0
        while start < len(chunk):
            nl_idx = chunk.find(b"\n", start)
            if nl_idx == -1:
                tail = chunk[start:]
                if not self._discard_until_newline:
                    if len(self._buffer) + len(tail) > _MAX_SSE_LINE_BYTES:
                        self._buffer.clear()
                        self._discard_until_newline = True
                    else:
                        self._buffer.extend(tail)
                break

            segment = chunk[start:nl_idx]
            start = nl_idx + 1
            if self._discard_until_newline:
                self._discard_until_newline = False
                self._buffer.clear()
                continue

            if len(self._buffer) + len(segment) > _MAX_SSE_LINE_BYTES:
                self._buffer.clear()
                continue

            if self._buffer:
                self._buffer.extend(segment)
                line = bytes(self._buffer)
                self._buffer.clear()
            else:
                line = segment
            self._process_line(line)

    def finish(self) -> tuple[int, int, int] | None:
        if not self._discard_until_newline and self._buffer:
            self._process_line(bytes(self._buffer))
        self._buffer.clear()
        if not self._seen_usage:
            return None
        return (self.prompt_tokens, self.completion_tokens, self.total_tokens)

    def _process_line(self, raw_line: bytes) -> None:
        line = raw_line.rstrip(b"\r")
        if not line.startswith(b"data:"):
            return
        data = line[5:].strip()
        if not data or data == b"[DONE]" or b"usage" not in data:
            return
        try:
            parsed = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
            return
        counts = _extract_usage_counts(parsed)
        if counts is not None:
            self.prompt_tokens, self.completion_tokens, self.total_tokens = counts
            self._seen_usage = True


class _BoundedGatewayThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer with bounded concurrent worker threads/connections."""

    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[BaseHTTPRequestHandler],
        *,
        max_concurrent_connections: int = _MIN_MAX_CONCURRENT_CONNECTIONS,
    ) -> None:
        self._conn_semaphore = threading.BoundedSemaphore(max(1, max_concurrent_connections))
        super().__init__(server_address, RequestHandlerClass)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._conn_semaphore.acquire(blocking=False):
            self._reject_busy_connection(request)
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
            super().process_request_thread(request, client_address)
        finally:
            self._conn_semaphore.release()

    def _reject_busy_connection(self, request: Any) -> None:
        payload = make_openai_error_payload(
            message="Local gateway concurrent connection limit reached.",
            error_type="server_error",
            code="too_many_connections",
        )
        body = json.dumps(payload).encode("utf-8")
        response = (
            b"HTTP/1.1 503 Service Unavailable\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(body)}\r\n".encode("ascii")
            + b"Connection: close\r\n"
            b"Retry-After: 1\r\n\r\n" + body
        )
        try:
            request.settimeout(0.05)
            request.sendall(response)
        except OSError:
            pass
        finally:
            self.shutdown_request(request)


class _GatewayThreadingHTTPServerIPv4(_BoundedGatewayThreadingHTTPServer):
    address_family = socket.AF_INET


class _GatewayThreadingHTTPServerIPv6(_BoundedGatewayThreadingHTTPServer):
    address_family = socket.AF_INET6


class _RequestValidationError(Exception):
    """Internal error carrying an OpenAI-formatted HTTP error status and payload."""

    def __init__(self, status: int, message: str, code: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code


class LocalApiGateway:
    """Loopback-only OpenAI-compatible HTTP gateway forwarding to a tunneled upstream."""

    def __init__(
        self,
        config: GatewayConfig,
        *,
        api_key: str,
        upstream_health_check: Callable[[], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
        logger: logging.Logger | None = None,
        client_timeout_seconds: float = _DEFAULT_CLIENT_SOCKET_TIMEOUT_SECONDS,
        max_concurrent_connections: int | None = None,
    ) -> None:
        if config.host not in _ALLOWED_LOOPBACK_HOSTS:
            raise InvalidInputError(
                summary=f"Refusing to bind local gateway to non-loopback host '{config.host}'.",
                cause="Gateway must bind strictly to 127.0.0.1 or ::1.",
                suggested_fix="Use host='127.0.0.1' or host='::1'.",
            )
        if config.upstream_host not in _ALLOWED_LOOPBACK_HOSTS:
            raise InvalidInputError(
                summary=(f"Refusing non-loopback upstream host '{config.upstream_host}'."),
                cause="Gateway upstream must be loopback (127.0.0.1 or ::1).",
                suggested_fix="Use upstream_host='127.0.0.1' or '::1'.",
            )
        if not api_key or not api_key.strip():
            raise InvalidInputError(
                summary="Local gateway requires a non-empty API key.",
                suggested_fix="Generate a per-session API key with generate_api_key().",
            )
        if not (0 <= config.port <= 65535):
            raise InvalidInputError(
                summary=f"Invalid gateway port {config.port}; must be between 0 and 65535.",
                suggested_fix="Choose a valid TCP port between 1 and 65535 (or 0 for ephemeral).",
            )
        if not (1 <= config.upstream_port <= 65535):
            raise InvalidInputError(
                summary=(
                    f"Invalid upstream_port {config.upstream_port}; must be between 1 and 65535."
                ),
                suggested_fix="Choose a valid upstream TCP port between 1 and 65535.",
            )
        if config.request_timeout_seconds <= 0:
            raise InvalidInputError(
                summary="request_timeout_seconds must be positive.",
                suggested_fix="Set request_timeout_seconds > 0.",
            )
        if config.connect_timeout_seconds <= 0:
            raise InvalidInputError(
                summary="connect_timeout_seconds must be positive.",
                suggested_fix="Set connect_timeout_seconds > 0.",
            )
        if config.max_request_body_bytes < 1:
            raise InvalidInputError(
                summary="max_request_body_bytes must be >= 1.",
                suggested_fix="Set max_request_body_bytes to a positive byte limit.",
            )

        if client_timeout_seconds <= 0:
            raise InvalidInputError(
                summary="client_timeout_seconds must be positive.",
                suggested_fix="Set client_timeout_seconds > 0.",
            )

        self._config = config
        self._api_key = api_key
        self._upstream_health_check = upstream_health_check
        self._clock = clock
        self._logger = logger
        self._client_timeout_seconds = client_timeout_seconds
        default_conn_cap = max(
            _MIN_MAX_CONCURRENT_CONNECTIONS,
            config.parallel_limit + config.max_queue_size + 4,
        )
        self._max_concurrent_connections = (
            max(1, max_concurrent_connections)
            if max_concurrent_connections is not None
            else default_conn_cap
        )

        self._policy = AdmissionPolicy(
            parallel_limit=config.parallel_limit,
            max_queue_size=config.max_queue_size,
            admission_rate_per_sec=config.admission_rate_per_sec,
            admission_burst=config.admission_burst,
            clock=clock,
        )

        self._host = config.host
        self._port = config.port
        self._port_fallback_used = False

        self._lifecycle_lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

        self._state_lock = threading.Lock()
        self._upstream_available = True
        self._disconnect_reason: str | None = None

        self._metrics_lock = threading.Lock()
        self._total_requests = 0
        self._completed_requests = 0
        self._failed_requests = 0
        self._auth_rejected_requests = 0
        self._rate_limited_requests = 0
        self._queue_rejected_requests = 0
        self._upstream_disconnected_requests = 0
        self._timeout_requests = 0
        self._streaming_requests = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._total_tokens = 0
        self._total_latency_ms = 0.0
        self._last_latency_ms: float | None = None
        self._generation_tokens_total = 0
        self._generation_seconds_total = 0.0
        self._last_activity_at: datetime | None = None

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._port

    @property
    def base_url(self) -> str:
        if self._host == "::1":
            return f"http://[{self._host}]:{self._port}/v1"
        return f"http://{self._host}:{self._port}/v1"

    @property
    def port_fallback_used(self) -> bool:
        return self._port_fallback_used

    @property
    def is_upstream_available(self) -> bool:
        with self._state_lock:
            return self._upstream_available

    def start(self) -> None:
        """Bind the loopback HTTP server and start serving requests in a daemon thread."""
        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                return

            server_cls: type[_BoundedGatewayThreadingHTTPServer] = (
                _GatewayThreadingHTTPServerIPv6
                if self._host == "::1"
                else _GatewayThreadingHTTPServerIPv4
            )
            handler_cls = self._make_handler_class()
            fallback_used = False
            try:
                server = server_cls(
                    (self._host, self._config.port),
                    handler_cls,
                    max_concurrent_connections=self._max_concurrent_connections,
                )
            except OSError as exc:
                if self._config.port != 0 and self._config.allow_port_fallback:
                    try:
                        server = server_cls(
                            (self._host, 0),
                            handler_cls,
                            max_concurrent_connections=self._max_concurrent_connections,
                        )
                        fallback_used = True
                    except OSError as fallback_exc:
                        raise PortUnavailableError(
                            summary=(
                                f"Failed to bind local gateway on {self._host}:{self._config.port} "
                                "or fallback ephemeral port."
                            ),
                            cause=str(fallback_exc),
                        ) from fallback_exc
                else:
                    raise PortUnavailableError(
                        summary=(
                            f"Local loopback port {self._host}:{self._config.port} is unavailable."
                        ),
                        cause=str(exc),
                    ) from exc

            self._server = server
            self._port = int(server.server_address[1])
            self._port_fallback_used = fallback_used
            self._thread = threading.Thread(
                target=server.serve_forever,
                kwargs={"poll_interval": 0.1},
                name="localcolab-gateway",
                daemon=True,
            )
            self._thread.start()

            if self._logger is not None:
                self._logger.info("Local API gateway listening on %s", self.base_url)

    def stop(self) -> None:
        """Stop the gateway, abort queued requests, and close the listening socket."""
        self._policy.close()
        with self._lifecycle_lock:
            server = self._server
            thread = self._thread
            self._server = None
            self._thread = None

        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=5.0)

    def __enter__(self) -> LocalApiGateway:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def mark_disconnected(self, reason: str) -> None:
        """Mark upstream disconnected and wake/abort all queued admission waiters."""
        with self._state_lock:
            if self._upstream_available:
                self._upstream_available = False
                self._disconnect_reason = reason
            elif self._disconnect_reason is None:
                self._disconnect_reason = reason
        self._policy.mark_disconnected(reason)
        if self._logger is not None:
            self._logger.warning("Local gateway upstream marked disconnected: %s", reason)

    def get_metrics(self) -> GatewayMetricsSnapshot:
        """Return a thread-safe snapshot of gateway metrics and queue occupancy."""
        in_flight, queued = self._policy.snapshot()
        with self._state_lock:
            upstream_available = self._upstream_available
            disconnect_reason = self._disconnect_reason

        with self._metrics_lock:
            avg_latency_ms = (
                (self._total_latency_ms / self._completed_requests)
                if self._completed_requests > 0
                else None
            )
            generation_tokens_per_sec = (
                (self._generation_tokens_total / self._generation_seconds_total)
                if self._generation_tokens_total > 0 and self._generation_seconds_total > 0.0
                else None
            )
            return GatewayMetricsSnapshot(
                total_requests=self._total_requests,
                completed_requests=self._completed_requests,
                failed_requests=self._failed_requests,
                auth_rejected_requests=self._auth_rejected_requests,
                rate_limited_requests=self._rate_limited_requests,
                queue_rejected_requests=self._queue_rejected_requests,
                upstream_disconnected_requests=self._upstream_disconnected_requests,
                timeout_requests=self._timeout_requests,
                streaming_requests=self._streaming_requests,
                in_flight_requests=in_flight,
                queued_requests=queued,
                parallel_limit=self._config.parallel_limit,
                max_queue_size=self._config.max_queue_size,
                prompt_tokens=self._prompt_tokens,
                completion_tokens=self._completion_tokens,
                total_tokens=self._total_tokens,
                generation_tokens_per_sec=generation_tokens_per_sec,
                avg_latency_ms=avg_latency_ms,
                last_latency_ms=self._last_latency_ms,
                upstream_available=upstream_available,
                disconnect_reason=disconnect_reason,
                last_activity_at=self._last_activity_at,
            )

    def _record_request_start(self) -> None:
        now = datetime.now(UTC)
        with self._metrics_lock:
            self._total_requests += 1
            self._last_activity_at = now

    def _record_failure(self, *, field_name: str | None = None) -> None:
        with self._metrics_lock:
            self._failed_requests += 1
            if field_name == "auth":
                self._auth_rejected_requests += 1
            elif field_name == "rate_limit":
                self._rate_limited_requests += 1
            elif field_name == "queue":
                self._queue_rejected_requests += 1
            elif field_name == "disconnect":
                self._upstream_disconnected_requests += 1
            elif field_name == "timeout":
                self._timeout_requests += 1

    def _record_streaming_start(self) -> None:
        with self._metrics_lock:
            self._streaming_requests += 1

    def _record_usage(self, counts: tuple[int, int, int] | None) -> None:
        if counts is None:
            return
        prompt, completion, total = counts
        with self._metrics_lock:
            self._prompt_tokens += prompt
            self._completion_tokens += completion
            self._total_tokens += total

    def _record_completion(
        self,
        latency_ms: float,
        *,
        completion_tokens: int = 0,
    ) -> None:
        with self._metrics_lock:
            self._completed_requests += 1
            self._total_latency_ms += latency_ms
            self._last_latency_ms = latency_ms
            self._last_activity_at = datetime.now(UTC)
            if completion_tokens > 0 and latency_ms > 0.0:
                self._generation_tokens_total += completion_tokens
                self._generation_seconds_total += latency_ms / 1000.0

    def _check_upstream_ready(self) -> str | None:
        with self._state_lock:
            if not self._upstream_available:
                return self._disconnect_reason or "Upstream inference server is disconnected."

        if self._upstream_health_check is not None:
            try:
                healthy = bool(self._upstream_health_check())
            except Exception as exc:
                reason = f"Upstream health check failed: {exc}"
                self.mark_disconnected(reason)
                return reason
            if not healthy:
                reason = "Upstream health check reported disconnected."
                self.mark_disconnected(reason)
                return reason
        return None

    def _make_handler_class(self) -> type[BaseHTTPRequestHandler]:
        gateway = self

        class GatewayRequestHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = gateway._client_timeout_seconds

            def log_message(self, format: str, *args: Any) -> None:
                # Never log request lines, headers, API keys, or bodies via BaseHTTPRequestHandler.
                return

            def do_GET(self) -> None:
                self._handle_request("GET")

            def do_POST(self) -> None:
                self._handle_request("POST")

            def _send_openai_error(
                self,
                status: int,
                *,
                message: str,
                error_type: str,
                code: str,
                extra_headers: dict[str, str] | None = None,
            ) -> None:
                payload = make_openai_error_payload(
                    message=message,
                    error_type=error_type,
                    code=code,
                )
                body = json.dumps(payload).encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    if extra_headers:
                        for header_name, header_val in extra_headers.items():
                            self.send_header(header_name, header_val)
                    self.end_headers()
                    self.wfile.write(body)
                    self.wfile.flush()
                except OSError:
                    pass
                finally:
                    self.close_connection = True

            def _read_request_body(self) -> bytes:
                max_bytes = gateway._config.max_request_body_bytes
                length_headers = self.headers.get_all("Content-Length", [])
                te_headers = self.headers.get_all("Transfer-Encoding", [])

                if len(length_headers) > 1:
                    raise _RequestValidationError(
                        HTTPStatus.BAD_REQUEST,
                        "Multiple Content-Length headers are not allowed.",
                        "invalid_request",
                    )

                if length_headers and te_headers:
                    raise _RequestValidationError(
                        HTTPStatus.BAD_REQUEST,
                        "Ambiguous Content-Length with Transfer-Encoding.",
                        "invalid_request",
                    )

                if length_headers:
                    raw_len = length_headers[0].strip()
                    if not raw_len.isascii() or not raw_len.isdigit():
                        raise _RequestValidationError(
                            HTTPStatus.BAD_REQUEST,
                            "Invalid Content-Length header.",
                            "invalid_request",
                        )
                    content_length = int(raw_len)
                    if content_length > max_bytes:
                        raise _RequestValidationError(
                            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                            (
                                f"Request body size {content_length} exceeds limit of "
                                f"{max_bytes} bytes."
                            ),
                            "request_too_large",
                        )
                    if content_length == 0:
                        return b""
                    body = self.rfile.read(content_length)
                    if len(body) != content_length:
                        raise _RequestValidationError(
                            HTTPStatus.BAD_REQUEST,
                            "Incomplete request body.",
                            "invalid_request",
                        )
                    return body

                if te_headers:
                    if len(te_headers) != 1 or te_headers[0].strip().lower() != "chunked":
                        raise _RequestValidationError(
                            HTTPStatus.BAD_REQUEST,
                            "Unsupported Transfer-Encoding.",
                            "invalid_request",
                        )
                    return self._read_chunked_body(max_bytes)

                return b""

            def _read_chunked_body(self, max_bytes: int) -> bytes:
                chunks = bytearray()
                while True:
                    size_line = self.rfile.readline(1024)
                    if not size_line or not size_line.endswith(b"\n"):
                        raise _RequestValidationError(
                            HTTPStatus.BAD_REQUEST,
                            "Malformed chunked request body.",
                            "invalid_request",
                        )
                    size_token = size_line.split(b";", 1)[0].strip()
                    try:
                        chunk_size = int(size_token, 16)
                    except ValueError as exc:
                        raise _RequestValidationError(
                            HTTPStatus.BAD_REQUEST,
                            "Invalid chunk size in request body.",
                            "invalid_request",
                        ) from exc
                    if chunk_size < 0:
                        raise _RequestValidationError(
                            HTTPStatus.BAD_REQUEST,
                            "Negative chunk size in request body.",
                            "invalid_request",
                        )
                    if chunk_size == 0:
                        trailer_lines = 0
                        trailer_bytes = 0
                        while True:
                            trailer = self.rfile.readline(1024)
                            if not trailer:
                                raise _RequestValidationError(
                                    HTTPStatus.BAD_REQUEST,
                                    "Malformed chunked request trailers.",
                                    "invalid_request",
                                )
                            if trailer in (b"\r\n", b"\n"):
                                break
                            if not trailer.endswith(b"\n"):
                                raise _RequestValidationError(
                                    HTTPStatus.BAD_REQUEST,
                                    "Oversized chunked trailer line.",
                                    "invalid_request",
                                )
                            trailer_lines += 1
                            trailer_bytes += len(trailer)
                            if (
                                trailer_lines > _MAX_CHUNK_TRAILER_LINES
                                or trailer_bytes > _MAX_CHUNK_TRAILER_BYTES
                                or len(chunks) + trailer_bytes > max_bytes
                            ):
                                raise _RequestValidationError(
                                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                                    "Chunked request trailers exceed allowed limit.",
                                    "request_too_large",
                                )
                        return bytes(chunks)
                    if len(chunks) + chunk_size > max_bytes:
                        raise _RequestValidationError(
                            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                            f"Request body exceeds limit of {max_bytes} bytes.",
                            "request_too_large",
                        )
                    data = self.rfile.read(chunk_size)
                    if len(data) != chunk_size:
                        raise _RequestValidationError(
                            HTTPStatus.BAD_REQUEST,
                            "Truncated chunk in request body.",
                            "invalid_request",
                        )
                    chunks.extend(data)
                    crlf = self.rfile.read(2)
                    if crlf != b"\r\n":
                        raise _RequestValidationError(
                            HTTPStatus.BAD_REQUEST,
                            "Missing CRLF after chunk.",
                            "invalid_request",
                        )

            def _validate_post_json(self, body: bytes) -> bool:
                content_type = (
                    (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                )
                if content_type not in ("", "application/json") and not content_type.endswith(
                    "+json"
                ):
                    return False
                try:
                    parsed = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
                    raise _RequestValidationError(
                        HTTPStatus.BAD_REQUEST,
                        "Request body must be valid UTF-8 JSON.",
                        "invalid_request",
                    ) from exc
                return isinstance(parsed, dict) and parsed.get("stream") is True

            def _handle_admission_rejection(self, exc: AdmissionRejectedError) -> None:
                if exc.reason == AdmissionRejectReason.RATE_LIMITED:
                    gateway._record_failure(field_name="rate_limit")
                    retry_seconds = max(1, math.ceil(exc.retry_after or 1.0))
                    self._send_openai_error(
                        HTTPStatus.TOO_MANY_REQUESTS,
                        message="Rate limit exceeded on local gateway.",
                        error_type="rate_limit_error",
                        code="rate_limit_exceeded",
                        extra_headers={"Retry-After": str(retry_seconds)},
                    )
                    return

                if exc.reason == AdmissionRejectReason.QUEUE_FULL:
                    gateway._record_failure(field_name="queue")
                    self._send_openai_error(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        message="Local gateway request queue is full.",
                        error_type="server_error",
                        code="queue_full",
                        extra_headers={"Retry-After": "1"},
                    )
                    return

                if exc.reason == AdmissionRejectReason.QUEUE_TIMEOUT:
                    gateway._record_failure(field_name="timeout")
                    self._send_openai_error(
                        HTTPStatus.GATEWAY_TIMEOUT,
                        message="Timed out waiting in local gateway queue.",
                        error_type="timeout_error",
                        code="upstream_timeout",
                    )
                    return

                gateway._record_failure(field_name="disconnect")
                self._send_openai_error(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    message=exc.detail or "Upstream inference server is disconnected.",
                    error_type="service_unavailable_error",
                    code="upstream_disconnected",
                )

            def _handle_request(self, method: str) -> None:
                started_at = gateway._clock()
                gateway._record_request_start()

                # 0. Reject obs-fold / CR/LF/NUL headers and validate loopback Host header.
                if _has_obs_fold_or_crlf_headers(self.headers):
                    gateway._record_failure()
                    self._send_openai_error(
                        HTTPStatus.BAD_REQUEST,
                        message="Invalid folded or multiline HTTP header.",
                        error_type="invalid_request_error",
                        code="invalid_request",
                    )
                    return

                host_headers = self.headers.get_all("Host", [])
                if len(host_headers) != 1 or not _is_allowed_loopback_host_header(host_headers[0]):
                    gateway._record_failure()
                    self._send_openai_error(
                        HTTPStatus.MISDIRECTED_REQUEST,
                        message="Invalid or non-loopback Host header.",
                        error_type="invalid_request_error",
                        code="invalid_host",
                    )
                    return

                # 1. Authentication check (single Bearer header only; never query string).
                auth_headers = self.headers.get_all("Authorization", [])
                provided_key = (
                    _extract_bearer_token(auth_headers[0]) if len(auth_headers) == 1 else None
                )
                if (
                    provided_key is None
                    or not provided_key.isascii()
                    or not hmac.compare_digest(
                        provided_key.encode("utf-8"),
                        gateway._api_key.encode("utf-8"),
                    )
                ):
                    gateway._record_failure(field_name="auth")
                    self._send_openai_error(
                        HTTPStatus.UNAUTHORIZED,
                        message="Invalid or missing Bearer API key.",
                        error_type="authentication_error",
                        code="invalid_api_key",
                        extra_headers={"WWW-Authenticate": "Bearer"},
                    )
                    return

                # 2. Path validation (/v1/ prefix, no traversal, no control/non-ASCII chars).
                if _has_invalid_target_chars(self.path):
                    gateway._record_failure()
                    self._send_openai_error(
                        HTTPStatus.BAD_REQUEST,
                        message="Invalid characters in request target.",
                        error_type="invalid_request_error",
                        code="invalid_request",
                    )
                    return

                try:
                    urlsplit(self.path)
                except ValueError:
                    gateway._record_failure()
                    self._send_openai_error(
                        HTTPStatus.BAD_REQUEST,
                        message="Malformed request target URL.",
                        error_type="invalid_request_error",
                        code="invalid_request",
                    )
                    return

                if not _is_valid_v1_path(self.path):
                    gateway._record_failure()
                    self._send_openai_error(
                        HTTPStatus.NOT_FOUND,
                        message="Unknown API endpoint.",
                        error_type="invalid_request_error",
                        code="not_found",
                    )
                    return

                # 3. Body read, size check, and JSON/stream detection.
                try:
                    body = self._read_request_body()
                    is_streaming_request = (
                        self._validate_post_json(body) if method == "POST" else False
                    )
                except TimeoutError:
                    gateway._record_failure(field_name="timeout")
                    self._send_openai_error(
                        HTTPStatus.REQUEST_TIMEOUT,
                        message="Timed out reading client request body.",
                        error_type="timeout_error",
                        code="request_timeout",
                    )
                    return
                except _RequestValidationError as exc:
                    gateway._record_failure()
                    self._send_openai_error(
                        exc.status,
                        message=exc.message,
                        error_type="invalid_request_error",
                        code=exc.code,
                    )
                    return

                # 4. Upstream disconnect check before admission.
                disconnect_msg = gateway._check_upstream_ready()
                if disconnect_msg is not None:
                    gateway._record_failure(field_name="disconnect")
                    self._send_openai_error(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        message=disconnect_msg,
                        error_type="service_unavailable_error",
                        code="upstream_disconnected",
                    )
                    return

                # 5. Acquire admission lease (rate limit + concurrency + FIFO queue).
                try:
                    lease = gateway._policy.acquire(timeout=gateway._config.request_timeout_seconds)
                except AdmissionRejectedError as exc:
                    self._handle_admission_rejection(exc)
                    return

                # 6. Hold lease for the entire upstream round-trip and response streaming.
                with lease:
                    self._forward_upstream(
                        method=method,
                        body=body,
                        is_streaming_request=is_streaming_request,
                        started_at=started_at,
                    )

            def _forward_upstream(
                self,
                *,
                method: str,
                body: bytes,
                is_streaming_request: bool,
                started_at: float,
            ) -> None:
                forward_headers = _build_upstream_headers(self.headers)
                conn = http.client.HTTPConnection(
                    gateway._config.upstream_host,
                    gateway._config.upstream_port,
                    timeout=gateway._config.request_timeout_seconds,
                )
                try:
                    try:
                        conn.request(
                            method,
                            self.path,
                            body=body if method == "POST" else None,
                            headers=forward_headers,
                        )
                        resp = conn.getresponse()
                    except http.client.InvalidURL as exc:
                        gateway._record_failure()
                        self._send_openai_error(
                            HTTPStatus.BAD_REQUEST,
                            message=f"Invalid request target: {exc}",
                            error_type="invalid_request_error",
                            code="invalid_request",
                        )
                        return
                    except TimeoutError:
                        gateway._record_failure(field_name="timeout")
                        self._send_openai_error(
                            HTTPStatus.GATEWAY_TIMEOUT,
                            message="Upstream inference request timed out.",
                            error_type="timeout_error",
                            code="upstream_timeout",
                        )
                        return
                    except (ConnectionError, OSError, http.client.HTTPException) as exc:
                        reason = f"Upstream connection error: {exc}"
                        gateway.mark_disconnected(reason)
                        gateway._record_failure(field_name="disconnect")
                        self._send_openai_error(
                            HTTPStatus.SERVICE_UNAVAILABLE,
                            message=reason,
                            error_type="service_unavailable_error",
                            code="upstream_disconnected",
                        )
                        return

                    content_type = resp.getheader("Content-Type") or "application/json"
                    is_streaming = is_streaming_request or (
                        "text/event-stream" in content_type.lower()
                    )

                    if is_streaming:
                        self._stream_upstream_response(
                            resp=resp,
                            content_type=content_type,
                            started_at=started_at,
                        )
                        return

                    try:
                        resp_body = resp.read()
                    except TimeoutError:
                        gateway._record_failure(field_name="timeout")
                        self._send_openai_error(
                            HTTPStatus.GATEWAY_TIMEOUT,
                            message="Timed out reading upstream inference response.",
                            error_type="timeout_error",
                            code="upstream_timeout",
                        )
                        return
                    except (ConnectionError, OSError, http.client.HTTPException) as exc:
                        reason = f"Upstream disconnected while reading response: {exc}"
                        gateway.mark_disconnected(reason)
                        gateway._record_failure(field_name="disconnect")
                        self._send_openai_error(
                            HTTPStatus.SERVICE_UNAVAILABLE,
                            message=reason,
                            error_type="service_unavailable_error",
                            code="upstream_disconnected",
                        )
                        return

                    usage_counts = self._extract_and_record_json_usage(resp_body)
                    latency_ms = max(0.0, (gateway._clock() - started_at) * 1000.0)
                    completion_tokens = usage_counts[1] if usage_counts is not None else 0
                    gateway._record_completion(latency_ms, completion_tokens=completion_tokens)

                    try:
                        self.send_response(resp.status)
                        self.send_header("Content-Type", content_type)
                        self.send_header("Content-Length", str(len(resp_body)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        if resp_body:
                            self.wfile.write(resp_body)
                        self.wfile.flush()
                    except OSError:
                        return
                    finally:
                        self.close_connection = True
                finally:
                    conn.close()

            def _stream_upstream_response(
                self,
                *,
                resp: http.client.HTTPResponse,
                content_type: str,
                started_at: float,
            ) -> None:
                gateway._record_streaming_start()
                tracker = _StreamingUsageTracker()

                try:
                    self.send_response(resp.status)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.flush()
                except OSError:
                    self.close_connection = True
                    return

                self.close_connection = True
                try:
                    while True:
                        try:
                            chunk = resp.read1(_STREAM_READ_SIZE)
                        except TimeoutError:
                            gateway._record_failure(field_name="timeout")
                            gateway._record_usage(tracker.finish())
                            self._write_stream_error_terminator(
                                message="Upstream inference stream timed out.",
                                error_type="timeout_error",
                                code="upstream_timeout",
                            )
                            return
                        except (OSError, http.client.HTTPException) as exc:
                            reason = f"Upstream disconnected during stream: {exc}"
                            gateway.mark_disconnected(reason)
                            gateway._record_failure(field_name="disconnect")
                            gateway._record_usage(tracker.finish())
                            self._write_stream_error_terminator(
                                message=reason,
                                error_type="service_unavailable_error",
                                code="upstream_disconnected",
                            )
                            return

                        if not chunk:
                            break

                        tracker.feed(chunk)
                        frame = f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n"
                        try:
                            self.wfile.write(frame)
                            self.wfile.flush()
                        except OSError:
                            return

                    usage_counts = tracker.finish()
                    gateway._record_usage(usage_counts)
                    latency_ms = max(0.0, (gateway._clock() - started_at) * 1000.0)
                    completion_tokens = usage_counts[1] if usage_counts is not None else 0
                    gateway._record_completion(latency_ms, completion_tokens=completion_tokens)

                    try:
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except OSError:
                        return
                finally:
                    self.close_connection = True

            def _write_stream_error_terminator(
                self,
                *,
                message: str,
                error_type: str,
                code: str,
            ) -> None:
                err_payload = make_openai_error_payload(
                    message=message,
                    error_type=error_type,
                    code=code,
                )
                sse_chunk = f"data: {json.dumps(err_payload)}\n\ndata: [DONE]\n\n".encode()
                frame = f"{len(sse_chunk):x}\r\n".encode("ascii") + sse_chunk + b"\r\n0\r\n\r\n"
                try:
                    self.wfile.write(frame)
                    self.wfile.flush()
                except OSError:
                    pass

            def _extract_and_record_json_usage(
                self, resp_body: bytes
            ) -> tuple[int, int, int] | None:
                if not resp_body:
                    return None
                try:
                    parsed = json.loads(resp_body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
                    return None
                counts = _extract_usage_counts(parsed)
                gateway._record_usage(counts)
                return counts

        return GatewayRequestHandler
