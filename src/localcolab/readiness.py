"""Phase 4 end-to-end readiness verification through the local loopback API gateway."""

from __future__ import annotations

import http.client
import json
import logging
import math
import time
from dataclasses import dataclass
from typing import Any, TypeGuard
from urllib.parse import urlsplit

from localcolab.errors import ApiReadinessError, InvalidInputError
from localcolab.protocol import ReadinessCheckItem, ReadinessReport

_ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1"})
_INVALID_PROBE_KEY = "lc_sk_invalid_readiness_probe_0000"
_ALT_INVALID_PROBE_KEY = "lc_sk_invalid_readiness_probe_9999"
_STREAM_READ_CHUNK_BYTES = 4096


@dataclass(frozen=True)
class _JsonHttpResult:
    status: int | None
    payload: dict[str, Any] | None
    error: str | None
    latency_ms: float
    elapsed_seconds: float


def _parse_loopback_base_url(base_url: str) -> tuple[str, int, str]:
    """Validate that `base_url` is strict loopback HTTP so API keys never leave the host."""
    if not base_url or not base_url.strip():
        raise InvalidInputError(
            summary="Readiness verification requires a non-empty loopback base_url.",
            suggested_fix="Provide an http://127.0.0.1:<port>/v1 or http://[::1]:<port>/v1 URL.",
        )

    parsed = urlsplit(base_url)
    if parsed.scheme.lower() != "http":
        raise InvalidInputError(
            summary=f"Refusing readiness check against unsupported URL scheme '{parsed.scheme}'.",
            cause="Readiness verification only supports local loopback HTTP URLs.",
            suggested_fix="Use an http://127.0.0.1:<port>/v1 or http://[::1]:<port>/v1 URL.",
        )

    if "@" in parsed.netloc:
        raise InvalidInputError(
            summary="Refusing readiness check URL containing embedded credentials.",
            suggested_fix="Provide a clean http://127.0.0.1:<port>/v1 URL without userinfo.",
        )

    host = parsed.hostname
    if host not in _ALLOWED_LOOPBACK_HOSTS:
        raise InvalidInputError(
            summary=f"Refusing to send API key to non-loopback host '{host}'.",
            cause="LocalColab readiness verification only connects to 127.0.0.1 or ::1.",
            suggested_fix="Target the local loopback gateway URL (127.0.0.1 or [::1]).",
        )

    try:
        raw_port = parsed.port
    except ValueError as exc:
        raise InvalidInputError(
            summary="Invalid port in readiness base_url.",
            cause=str(exc),
            suggested_fix="Provide a valid TCP port between 1 and 65535.",
        ) from exc

    port = 80 if raw_port is None else raw_port
    if not (1 <= port <= 65535):
        raise InvalidInputError(
            summary=f"Invalid port {port} in readiness base_url; must be between 1 and 65535.",
            suggested_fix="Provide a valid TCP port between 1 and 65535.",
        )

    if parsed.query or parsed.fragment:
        raise InvalidInputError(
            summary="Readiness base_url must not include query parameters or URL fragments.",
            suggested_fix="Use http://127.0.0.1:<port>/v1.",
        )

    return host, port, parsed.path.rstrip("/")


def _is_positive_number(value: Any) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _request_json(
    *,
    host: str,
    port: int,
    method: str,
    path: str,
    bearer_token: str,
    body_obj: dict[str, Any] | None,
    timeout: float,
) -> _JsonHttpResult:
    """Execute one loopback HTTP request and parse a JSON object response."""
    headers: dict[str, str] = {
        "Authorization": f"Bearer {bearer_token}",
        "Accept": "application/json",
        "Connection": "close",
    }
    raw_body: bytes | None = None
    if body_obj is not None:
        raw_body = json.dumps(body_obj).encode("utf-8")
        headers["Content-Type"] = "application/json"
        headers["Content-Length"] = str(len(raw_body))

    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    t0 = time.perf_counter()
    try:
        conn.request(method, path, body=raw_body, headers=headers)
        resp = conn.getresponse()
        resp_bytes = resp.read()
        elapsed_s = time.perf_counter() - t0
        latency_ms = elapsed_s * 1000.0
    except (OSError, http.client.HTTPException, TimeoutError) as exc:
        elapsed_s = time.perf_counter() - t0
        return _JsonHttpResult(
            status=None,
            payload=None,
            error=str(exc) or type(exc).__name__,
            latency_ms=elapsed_s * 1000.0,
            elapsed_seconds=elapsed_s,
        )
    finally:
        conn.close()

    try:
        decoded = json.loads(resp_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return _JsonHttpResult(
            status=resp.status,
            payload=None,
            error=f"Invalid JSON response: {exc}",
            latency_ms=latency_ms,
            elapsed_seconds=elapsed_s,
        )

    if not isinstance(decoded, dict):
        return _JsonHttpResult(
            status=resp.status,
            payload=None,
            error=f"Expected JSON object, got {type(decoded).__name__}",
            latency_ms=latency_ms,
            elapsed_seconds=elapsed_s,
        )

    return _JsonHttpResult(
        status=resp.status,
        payload=decoded,
        error=None,
        latency_ms=latency_ms,
        elapsed_seconds=elapsed_s,
    )


def _compute_response_speed(
    chat_payload: dict[str, Any] | None,
    elapsed_s: float,
) -> tuple[float | None, str, str]:
    """Derive tokens/sec strictly from check #3 without making an extra request."""
    if chat_payload is None:
        return None, "unavailable", "Chat completion did not succeed; speed unavailable."

    timings = chat_payload.get("timings")
    if isinstance(timings, dict):
        predicted_tps = timings.get("predicted_per_second")
        if _is_positive_number(predicted_tps):
            tps = float(predicted_tps)
            return tps, "measured", f"{tps:.1f} tok/s (measured from timings)"

    usage = chat_payload.get("usage")
    if isinstance(usage, dict) and elapsed_s > 0:
        completion_tokens = usage.get("completion_tokens")
        if _is_positive_number(completion_tokens):
            tps = float(completion_tokens) / elapsed_s
            return tps, "measured", f"{tps:.1f} tok/s (measured from usage)"

    choices = chat_payload.get("choices")
    if isinstance(choices, list) and choices and elapsed_s > 0:
        first_choice = choices[0]
        if isinstance(first_choice, dict):
            content: Any = None
            message = first_choice.get("message")
            if isinstance(message, dict):
                content = message.get("content")
            if content is None:
                content = first_choice.get("text")
            if isinstance(content, str):
                words = content.split()
                if words:
                    tps = float(len(words)) / elapsed_s
                    return tps, "estimated", f"{tps:.1f} tok/s (estimated from word count)"

    return None, "unavailable", "Neither token timings nor completion text was present."


def _process_sse_line(
    line: str,
    *,
    saw_sse_data: bool,
    saw_choices_chunk: bool,
    saw_error_chunk: bool,
    done_seen: bool,
) -> tuple[bool, bool, bool, bool, str | None]:
    stripped = line.rstrip("\r")
    if not stripped.startswith("data:"):
        return saw_sse_data, saw_choices_chunk, saw_error_chunk, done_seen, None

    saw_sse_data = True
    payload_str = stripped[5:].strip()
    if not payload_str:
        return saw_sse_data, saw_choices_chunk, saw_error_chunk, done_seen, None
    if payload_str == "[DONE]":
        return saw_sse_data, saw_choices_chunk, saw_error_chunk, True, None

    try:
        chunk_obj = json.loads(payload_str)
    except json.JSONDecodeError:
        return saw_sse_data, saw_choices_chunk, saw_error_chunk, done_seen, None

    if not isinstance(chunk_obj, dict):
        return saw_sse_data, saw_choices_chunk, saw_error_chunk, done_seen, None

    if "error" in chunk_obj and chunk_obj["error"] is not None:
        return saw_sse_data, saw_choices_chunk, True, done_seen, str(chunk_obj["error"])

    choices = chunk_obj.get("choices")
    if isinstance(choices, list) and len(choices) > 0:
        saw_choices_chunk = True

    return saw_sse_data, saw_choices_chunk, saw_error_chunk, done_seen, None


def _run_streaming_check(
    *,
    host: str,
    port: int,
    base_path: str,
    api_key: str,
    model_id: str,
    timeout: float,
) -> tuple[bool, float, str, str | None]:
    """Verify SSE streaming via incremental `resp.read1(4096)` reads."""
    body = json.dumps(
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_tokens": 8,
            "temperature": 0,
            "stream": True,
        }
    ).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Content-Length": str(len(body)),
        "Accept": "text/event-stream",
        "Connection": "close",
    }

    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    t0 = time.perf_counter()
    try:
        conn.request("POST", f"{base_path}/chat/completions", body=body, headers=headers)
        resp = conn.getresponse()
        content_type = resp.getheader("Content-Type") or ""
        if resp.status != 200:
            resp.read()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            detail = f"Streaming request returned HTTP {resp.status}."
            warning = f"Streaming check failed (HTTP {resp.status}); SSE streaming not verified."
            return False, latency_ms, detail, warning

        if "application/json" in content_type.lower():
            resp.read()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            detail = f"Expected SSE stream, got Content-Type '{content_type}'."
            warning = "Streaming check returned non-SSE JSON response; streaming not verified."
            return False, latency_ms, detail, warning

        buffer = ""
        saw_sse_data = False
        saw_choices_chunk = False
        saw_error_chunk = False
        done_seen = False
        error_detail: str | None = None

        while True:
            chunk = resp.read1(_STREAM_READ_CHUNK_BYTES)
            if not chunk:
                break
            buffer += chunk.decode("utf-8", errors="replace")
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                (
                    saw_sse_data,
                    saw_choices_chunk,
                    saw_error_chunk,
                    done_seen,
                    error_detail,
                ) = _process_sse_line(
                    line,
                    saw_sse_data=saw_sse_data,
                    saw_choices_chunk=saw_choices_chunk,
                    saw_error_chunk=saw_error_chunk,
                    done_seen=done_seen,
                )
                if saw_error_chunk or done_seen:
                    break
            if saw_error_chunk or done_seen:
                break

        if not saw_error_chunk and not done_seen and buffer.strip():
            (
                saw_sse_data,
                saw_choices_chunk,
                saw_error_chunk,
                done_seen,
                error_detail,
            ) = _process_sse_line(
                buffer,
                saw_sse_data=saw_sse_data,
                saw_choices_chunk=saw_choices_chunk,
                saw_error_chunk=saw_error_chunk,
                done_seen=done_seen,
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
    except (OSError, http.client.HTTPException, TimeoutError) as exc:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        err_text = str(exc) or type(exc).__name__
        return (
            False,
            latency_ms,
            f"Streaming request failed: {err_text}",
            f"Streaming check failed ({err_text}); SSE streaming not verified.",
        )
    finally:
        conn.close()

    if saw_error_chunk:
        detail = f"Streaming returned an error event: {error_detail}"
        warning = "Streaming check received an error chunk; SSE streaming not verified."
        return False, latency_ms, detail, warning

    if not saw_sse_data or not saw_choices_chunk:
        detail = "Response did not include SSE `data:` chunks with valid JSON `choices`."
        warning = "Streaming check did not receive valid SSE `choices` chunks."
        return False, latency_ms, detail, warning

    return True, latency_ms, "Received SSE stream with valid JSON choices chunks.", None


def verify_gateway_readiness(
    base_url: str,
    *,
    api_key: str,
    model_id: str,
    timeout: float = 30.0,
    logger: logging.Logger | None = None,
) -> ReadinessReport:
    """Run all 6 Spec Section 9 readiness checks through the local loopback gateway."""
    host, port, base_path = _parse_loopback_base_url(base_url)
    if not api_key or not api_key.strip():
        raise InvalidInputError(
            summary="Readiness verification requires a non-empty api_key.",
            suggested_fix="Provide the generated LocalColab gateway API key.",
        )
    if not model_id or not model_id.strip():
        raise InvalidInputError(
            summary="Readiness verification requires a non-empty model_id.",
            suggested_fix="Provide the active served model identifier.",
        )
    if timeout <= 0:
        raise InvalidInputError(
            summary=f"Invalid readiness timeout {timeout}; must be > 0.",
            suggested_fix="Provide a positive timeout in seconds.",
        )

    if logger is not None:
        logger.info("Starting gateway readiness verification against %s", base_url)

    checks: list[ReadinessCheckItem] = []
    warnings: list[str] = []
    failures: list[str] = []
    models_listed: list[str] = []

    # 1. wrong_api_key_rejected (blocking=True)
    bad_key = _ALT_INVALID_PROBE_KEY if api_key == _INVALID_PROBE_KEY else _INVALID_PROBE_KEY
    wrong_key_res = _request_json(
        host=host,
        port=port,
        method="GET",
        path=f"{base_path}/models",
        bearer_token=bad_key,
        body_obj=None,
        timeout=timeout,
    )
    wrong_key_ok = (
        wrong_key_res.status == 401
        and wrong_key_res.payload is not None
        and isinstance(wrong_key_res.payload.get("error"), dict)
    )
    if wrong_key_ok:
        wrong_key_detail = "Gateway rejected invalid API key with HTTP 401 OpenAI error JSON."
    else:
        reason = wrong_key_res.error or f"HTTP {wrong_key_res.status}"
        wrong_key_detail = f"Expected HTTP 401 with OpenAI error JSON, got {reason}."
        failures.append(f"wrong_api_key_rejected: {wrong_key_detail}")
    checks.append(
        ReadinessCheckItem(
            name="wrong_api_key_rejected",
            passed=wrong_key_ok,
            blocking=True,
            detail=wrong_key_detail,
            latency_ms=wrong_key_res.latency_ms,
        )
    )

    # 2. list_models (blocking=True)
    models_res = _request_json(
        host=host,
        port=port,
        method="GET",
        path=f"{base_path}/models",
        bearer_token=api_key,
        body_obj=None,
        timeout=timeout,
    )
    models_data = models_res.payload.get("data") if models_res.payload is not None else None
    has_err = (
        models_res.payload is not None
        and "error" in models_res.payload
        and models_res.payload["error"] is not None
    )
    list_models_ok = models_res.status == 200 and isinstance(models_data, list) and not has_err
    if list_models_ok and isinstance(models_data, list):
        for entry in models_data:
            if isinstance(entry, dict):
                entry_id = entry.get("id")
                if isinstance(entry_id, str) and entry_id:
                    models_listed.append(entry_id)
        list_models_detail = f"Listed {len(models_listed)} model(s)."
    else:
        reason = models_res.error or f"HTTP {models_res.status}"
        list_models_detail = f"Expected HTTP 200 with JSON 'data' list, got {reason}."
        failures.append(f"list_models: {list_models_detail}")
    checks.append(
        ReadinessCheckItem(
            name="list_models",
            passed=list_models_ok,
            blocking=True,
            detail=list_models_detail,
            latency_ms=models_res.latency_ms,
        )
    )

    # 3. chat_completion (blocking=True)
    chat_res = _request_json(
        host=host,
        port=port,
        method="POST",
        path=f"{base_path}/chat/completions",
        bearer_token=api_key,
        body_obj={
            "model": model_id,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_tokens": 16,
            "temperature": 0,
        },
        timeout=timeout,
    )
    chat_payload = chat_res.payload
    chat_has_error = (
        chat_payload is not None and "error" in chat_payload and chat_payload["error"] is not None
    )
    chat_choices = chat_payload.get("choices") if chat_payload is not None else None
    chat_ok = (
        chat_res.status == 200
        and chat_payload is not None
        and not chat_has_error
        and isinstance(chat_choices, list)
        and len(chat_choices) > 0
    )
    chat_latency_ms = chat_res.latency_ms if chat_res.status is not None else None
    if chat_ok:
        chat_detail = f"Chat completion succeeded in {chat_res.latency_ms:.1f}ms."
    else:
        reason = chat_res.error or f"HTTP {chat_res.status}"
        if chat_has_error and chat_payload is not None:
            reason = f"error payload: {chat_payload['error']}"
        chat_detail = f"Chat completion failed ({reason})."
        failures.append(f"chat_completion: {chat_detail}")
    checks.append(
        ReadinessCheckItem(
            name="chat_completion",
            passed=chat_ok,
            blocking=True,
            detail=chat_detail,
            latency_ms=chat_res.latency_ms,
        )
    )

    # 4. tool_calling (blocking=False)
    tool_res = _request_json(
        host=host,
        port=port,
        method="POST",
        path=f"{base_path}/chat/completions",
        bearer_token=api_key,
        body_obj={
            "model": model_id,
            "messages": [{"role": "user", "content": "Call the echo tool with text='ok'."}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "echo",
                        "description": "Echo back the provided text.",
                        "parameters": {
                            "type": "object",
                            "properties": {"text": {"type": "string"}},
                            "required": ["text"],
                        },
                    },
                }
            ],
            "max_tokens": 32,
            "temperature": 0,
        },
        timeout=timeout,
    )
    tool_payload = tool_res.payload
    tool_has_error = (
        tool_payload is not None and "error" in tool_payload and tool_payload["error"] is not None
    )
    tool_choices = tool_payload.get("choices") if tool_payload is not None else None
    tool_ok = (
        tool_res.status == 200
        and tool_payload is not None
        and not tool_has_error
        and isinstance(tool_choices, list)
        and len(tool_choices) > 0
    )
    tool_warning: str | None = None
    if tool_ok:
        tool_detail = "Tool calling probe returned valid choices."
    else:
        reason = tool_res.error or f"HTTP {tool_res.status}"
        if tool_has_error and tool_payload is not None:
            reason = f"error payload: {tool_payload['error']}"
        tool_detail = f"Tool calling probe failed ({reason})."
        tool_warning = (
            f"Tool calling check failed ({reason}); continuing without verified tool calling."
        )
        warnings.append(tool_warning)
    checks.append(
        ReadinessCheckItem(
            name="tool_calling",
            passed=tool_ok,
            blocking=False,
            warning=tool_warning,
            detail=tool_detail,
            latency_ms=tool_res.latency_ms,
        )
    )

    # 5. response_speed (blocking=False, derived solely from check #3)
    tps, tps_label, speed_detail = _compute_response_speed(
        chat_payload if chat_ok else None,
        chat_res.elapsed_seconds,
    )
    speed_ok = tps is not None
    speed_warning: str | None = None
    if not speed_ok:
        speed_warning = "Response speed could not be determined from chat completion response."
        warnings.append(speed_warning)
    checks.append(
        ReadinessCheckItem(
            name="response_speed",
            passed=speed_ok,
            blocking=False,
            warning=speed_warning,
            detail=speed_detail,
            latency_ms=0.0,
        )
    )

    # 6. streaming (blocking=False)
    stream_ok, stream_latency_ms, stream_detail, stream_warning = _run_streaming_check(
        host=host,
        port=port,
        base_path=base_path,
        api_key=api_key,
        model_id=model_id,
        timeout=timeout,
    )
    if stream_warning is not None:
        warnings.append(stream_warning)
    checks.append(
        ReadinessCheckItem(
            name="streaming",
            passed=stream_ok,
            blocking=False,
            warning=stream_warning,
            detail=stream_detail,
            latency_ms=stream_latency_ms,
        )
    )

    ready = all(item.passed for item in checks if item.blocking)
    report = ReadinessReport(
        base_url=base_url,
        ready=ready,
        checks=checks,
        models_listed=models_listed,
        chat_latency_ms=chat_latency_ms,
        tokens_per_second=tps,
        tokens_per_second_label=tps_label,
        tool_calling_supported=tool_ok,
        streaming_verified=stream_ok,
        warnings=warnings,
        failures=failures,
    )

    if logger is not None:
        for warn in warnings:
            logger.warning("Readiness warning: %s", warn)
        logger.info(
            "Gateway readiness verification finished (ready=%s, warnings=%d, failures=%d)",
            ready,
            len(warnings),
            len(failures),
        )

    return report


def assert_gateway_ready(report: ReadinessReport) -> None:
    """Raise `ApiReadinessError` listing failed blocking checks if gateway is not ready."""
    if report.ready:
        return

    failed_blocking = [item for item in report.checks if item.blocking and not item.passed]
    if failed_blocking:
        names = ", ".join(item.name for item in failed_blocking)
        details = "; ".join(
            f"{item.name}: {item.detail}" for item in failed_blocking if item.detail
        )
        summary = f"Local API gateway failed blocking readiness checks: {names}."
        cause = details or "; ".join(report.failures) or None
    else:
        summary = "Local API gateway did not pass readiness verification."
        cause = "; ".join(report.failures) or None

    raise ApiReadinessError(
        summary=summary,
        cause=cause,
    )
