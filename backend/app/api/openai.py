from __future__ import annotations

import asyncio
import binascii
import base64
import json
import re
import time
from typing import AsyncIterator
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import settings
from app.core.security import redact, verify_api_key

#: Maximum number of concurrent /v1 requests allowed.
V1_MAX_CONCURRENT = 12
#: Maximum queue size; new requests receive 429 when the queue is full.
V1_MAX_QUEUE = 24
#: Admission rate per second (rough token bucket).
V1_ADMISSION_RATE = 4.0

#: Default image validation limits (overridable via Settings).
DEFAULT_MAX_IMAGE_BYTES = 8 * 1024 * 1024
DEFAULT_MAX_IMAGES_PER_REQUEST = 8
ALLOWED_IMAGE_MIME_TYPES = frozenset({
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "image/gif",
})
_DATA_IMAGE_URI_RE = re.compile(
    r"^data:(image/[a-zA-Z0-9.+-]+);base64,([A-Za-z0-9+/=\s]+)$",
    re.IGNORECASE,
)


def _image_limits() -> tuple[int, int]:
    max_img = int(getattr(settings, "max_image_bytes", DEFAULT_MAX_IMAGE_BYTES))
    max_cnt = int(getattr(settings, "max_images_per_request", DEFAULT_MAX_IMAGES_PER_REQUEST))
    return max_img, max_cnt


def _validate_image_url_value(url: str, *, max_image_bytes: int) -> None:
    """Validate an OpenAI image_url.url string (data URI or https URL) without logging its content."""
    candidate = (url or "").strip()
    if not candidate:
        raise HTTPException(status_code=400, detail="image_url 'url' must be a non-empty string.")
    if candidate.lower().startswith("data:"):
        match = _DATA_IMAGE_URI_RE.fullmatch(candidate)
        if not match:
            raise HTTPException(
                status_code=400,
                detail="Only base64-encoded image data URIs (PNG, JPEG, WebP, GIF) and https:// image URLs are supported.",
            )
        mime = match.group(1).lower()
        if mime not in ALLOWED_IMAGE_MIME_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported image MIME type '{mime}'. Supported types: PNG, JPEG, WebP, GIF.",
            )
        b64_compact = re.sub(r"\s+", "", match.group(2))
        if not b64_compact:
            raise HTTPException(status_code=400, detail="Image data URI is empty or invalid.")
        padding = 2 if b64_compact.endswith("==") else (1 if b64_compact.endswith("=") else 0)
        estimated_bytes = max(0, (len(b64_compact) * 3) // 4 - padding)
        if estimated_bytes > max_image_bytes:
            limit_mb = max_image_bytes / (1024 * 1024)
            got_mb = estimated_bytes / (1024 * 1024)
            raise HTTPException(
                status_code=413,
                detail=f"Image exceeds the maximum allowed size of {limit_mb:g} MB ({got_mb:.1f} MB received).",
            )
        try:
            decoded = base64.b64decode(b64_compact, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(status_code=400, detail="Image data URI contains invalid base64 data.") from None
        if not decoded:
            raise HTTPException(status_code=400, detail="Image data URI is empty or invalid.")
        if len(decoded) > max_image_bytes:
            limit_mb = max_image_bytes / (1024 * 1024)
            got_mb = len(decoded) / (1024 * 1024)
            raise HTTPException(
                status_code=413,
                detail=f"Image exceeds the maximum allowed size of {limit_mb:g} MB ({got_mb:.1f} MB received).",
            )
        return

    try:
        parsed = urlsplit(candidate)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid image_url value.") from None
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise HTTPException(
            status_code=400,
            detail="Only base64-encoded image data URIs (PNG, JPEG, WebP, GIF) and https:// image URLs are supported.",
        )


def _count_and_validate_image_parts(payload: dict) -> int:
    """Validate all OpenAI image_url content parts in payload['messages'] without mutating payload."""
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return 0
    max_image_bytes, max_images = _image_limits()
    image_count = 0
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") != "image_url":
                continue
            image_count += 1
            if image_count > max_images:
                raise HTTPException(
                    status_code=400,
                    detail=f"Too many images in request ({image_count}); maximum allowed is {max_images}.",
                )
            image_url = part.get("image_url")
            if not isinstance(image_url, dict) or not isinstance(image_url.get("url"), str):
                raise HTTPException(
                    status_code=400,
                    detail="Each image_url content part must be an object with a non-empty 'url' string.",
                )
            _validate_image_url_value(image_url["url"], max_image_bytes=max_image_bytes)
    return image_count


def _enforce_vision_capability(request: Request, payload: dict) -> None:
    """Validate image_url parts and reject image requests when the active session is text-only."""
    image_count = _count_and_validate_image_parts(payload)
    if image_count <= 0:
        return
    status = request.app.state.store.get("session", "status")
    is_vision = bool(request.app.state.store.get("session", "vision", default=False))
    if status == "running" and not is_vision:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "The active model does not support images (text-only session). Start a vision model to send image_url content.",
                "type": "invalid_request_error",
                "code": "vision_not_supported",
            },
        )

async def require_api_key(request: Request) -> None:
    expected = request.app.state.store.get("api_key", default="")
    if not verify_api_key(expected, _provided_key(request)):
        raise HTTPException(status_code=401, detail={"message": "Invalid or missing API key.",
                                                     "type": "authentication_error", "code": "invalid_api_key"},
                            headers={"WWW-Authenticate": "Bearer"})


router = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])


def _provided_key(request: Request) -> str | None:
    authorization = request.headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return request.headers.get("x-api-key")


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes:
    """Read request bytes incrementally so chunked uploads cannot bypass max_bytes."""
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > max_bytes:
                raise HTTPException(status_code=413, detail="Request body is too large.")
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid content length.") from None
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(status_code=413, detail="Request body is too large.")
        chunks.append(chunk)
    return b"".join(chunks)


#: Shared concurrency limiter for /v1 endpoints.
_v1_limiter: asyncio.Semaphore | None = None
_v1_queue: asyncio.Queue | None = None


async def _ensure_v1_limiter() -> None:
    """Initialise the shared concurrency limiter and queue once (lazy, thread-safe enough for single-process FastAPI)."""
    global _v1_limiter, _v1_queue
    if _v1_limiter is None:
        _v1_limiter = asyncio.Semaphore(V1_MAX_CONCURRENT)
        _v1_queue = asyncio.Queue(maxsize=V1_MAX_QUEUE)


async def _acquire_v1_slot() -> bool:
    """Reserve a concurrency slot and return True if acquired."""
    await _ensure_v1_limiter()
    if _v1_queue is not None and _v1_queue.full():
        raise HTTPException(status_code=429, detail="Too many concurrent requests; please try again later.")
    if _v1_queue is not None:
        try:
            _v1_queue.put_nowait(None)
        except asyncio.QueueFull:
            raise HTTPException(status_code=429, detail="Too many concurrent requests; please try again later.")
    assert _v1_limiter is not None
    await _v1_limiter.acquire()
    return True


def _release_v1_slot() -> None:
    """Release a previously acquired concurrency slot and drain one queue token."""
    if _v1_limiter is not None:
        _v1_limiter.release()
    if _v1_queue is not None:
        try:
            _v1_queue.get_nowait()
        except asyncio.QueueEmpty:
            pass


_CONTEXT_OVERFLOW_MSG_RE = re.compile(
    r"exceed(?:s|ed)?\s+(?:the\s+)?(?:available\s+)?context\s+(?:size|length|window)|"
    r"context[_\s-]?length[_\s-]?exceeded|"
    r"maximum\s+context\s+length|"
    r"prompt\s+(?:is\s+)?too\s+long|"
    r"input\s+(?:is\s+)?too\s+long.*(?:context|token)",
    re.IGNORECASE,
)
_LLAMA_CTX_COUNTS_RE = re.compile(
    r"request\s*\((\d+)\s+tokens?\)\s+exceeds\s+(?:the\s+)?available\s+context\s+size\s*\((\d+)\s+tokens?\)",
    re.IGNORECASE,
)
_CONTEXT_OVERFLOW_MARKERS = frozenset({"exceed_context_size_error", "context_length_exceeded"})


def _positive_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        n = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def _normalize_context_overflow_error(status_code: int, err: dict, msg: str) -> tuple[dict, str]:
    """Normalize llama.cpp / upstream context-overflow errors to OpenAI context_length_exceeded."""
    if status_code not in (400, 413):
        return err, msg
    raw_type = str(err.get("type") or "").strip().lower()
    raw_code = str(err.get("code") or "").strip().lower()
    is_overflow = (
        raw_type in _CONTEXT_OVERFLOW_MARKERS
        or raw_code in _CONTEXT_OVERFLOW_MARKERS
        or bool(_CONTEXT_OVERFLOW_MSG_RE.search(msg or ""))
    )
    if not is_overflow:
        return err, msg

    n_prompt_tokens = _positive_int(err.get("n_prompt_tokens"))
    n_ctx = _positive_int(err.get("n_ctx"))
    if n_prompt_tokens is None or n_ctx is None:
        match = _LLAMA_CTX_COUNTS_RE.search(msg or "")
        if match:
            if n_prompt_tokens is None:
                n_prompt_tokens = _positive_int(match.group(1))
            if n_ctx is None:
                n_ctx = _positive_int(match.group(2))

    if "maximum context length" in (msg or "").lower():
        clean_msg = msg
    elif n_prompt_tokens is not None and n_ctx is not None:
        clean_msg = (
            f"This model's maximum context length is {n_ctx} tokens. "
            f"However, your request resulted in {n_prompt_tokens} tokens ({msg}). "
            "Please reduce or compact the conversation length and retry."
        )
    else:
        clean_msg = (
            f"This model's maximum context length was exceeded ({msg}). "
            "Please reduce or compact the conversation length and retry."
        )

    normalized = dict(err)
    if err.get("type") and raw_type != "invalid_request_error":
        normalized.setdefault("upstream_type", err["type"])
    normalized["message"] = clean_msg
    normalized["type"] = "invalid_request_error"
    normalized["param"] = "messages"
    normalized["code"] = "context_length_exceeded"
    if n_prompt_tokens is not None:
        normalized["n_prompt_tokens"] = n_prompt_tokens
    if n_ctx is not None:
        normalized["n_ctx"] = n_ctx
    return normalized, clean_msg


def _parse_upstream_error(status_code: int, raw_body: bytes) -> tuple[dict, str]:
    """Extract the real upstream error payload and normalize context-overflow 400s."""
    text = raw_body.decode("utf-8", errors="replace").strip()
    try:
        parsed = json.loads(text) if text else None
    except (ValueError, TypeError):
        parsed = None

    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict):
            msg = str(err.get("message") or "").strip() or f"Upstream model server returned HTTP {status_code}."
            payload = dict(parsed)
            normalized_err = dict(err)
            normalized_err["message"] = msg
            normalized_err.setdefault("type", "upstream_error")
            normalized_err.setdefault("code", status_code)
            normalized_err, msg = _normalize_context_overflow_error(status_code, normalized_err, msg)
            payload["error"] = normalized_err
            return payload, msg
        if isinstance(err, str) and err.strip():
            msg = err.strip()
            normalized_err, msg = _normalize_context_overflow_error(
                status_code,
                {"message": msg, "type": "upstream_error", "code": status_code},
                msg,
            )
            return {"error": normalized_err}, msg
        detail = parsed.get("detail")
        if isinstance(detail, str) and detail.strip():
            msg = detail.strip()
            normalized_err, msg = _normalize_context_overflow_error(
                status_code,
                {"message": msg, "type": "upstream_error", "code": status_code},
                msg,
            )
            return {"error": normalized_err}, msg
        if isinstance(detail, dict) and detail.get("message"):
            msg = str(detail["message"]).strip()
            base_err = dict(detail)
            base_err["message"] = msg
            base_err.setdefault("type", "upstream_error")
            base_err.setdefault("code", status_code)
            normalized_err, msg = _normalize_context_overflow_error(status_code, base_err, msg)
            return {"error": normalized_err}, msg

    msg = text[:500] if text else f"Upstream model server returned HTTP {status_code}."
    normalized_err, msg = _normalize_context_overflow_error(
        status_code,
        {"message": msg, "type": "upstream_error", "code": status_code},
        msg,
    )
    return {"error": normalized_err}, msg


async def _log_upstream_error(request: Request, status_code: int, message: str) -> None:
    events = getattr(request.app.state, "events", None)
    if events is not None:
        safe_msg = redact(message or "")[:400]
        await events.publish({
            "type": "log",
            "level": "error",
            "message": f"Model server error (HTTP {status_code}): {safe_msg}",
        })


def _prepare_upstream_payload(payload: dict, streaming: bool, *, cache_prompt: bool = True) -> bytes:
    """Enable/disable llama-server prefix prompt caching and stream usage reporting without touching messages."""
    out = dict(payload)
    out.setdefault("cache_prompt", bool(cache_prompt))
    if streaming:
        stream_opts = out.get("stream_options")
        if stream_opts is None:
            out["stream_options"] = {"include_usage": True}
        elif isinstance(stream_opts, dict) and "include_usage" not in stream_opts:
            merged = dict(stream_opts)
            merged["include_usage"] = True
            out["stream_options"] = merged
    return json.dumps(out, separators=(",", ":")).encode("utf-8")


def _extract_request_metrics(data: dict, elapsed: float) -> dict:
    """Extract prompt, cached, prefill timing, and generation speed metrics from a server response."""
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}

    prompt_tokens: int | None = None
    if usage.get("prompt_tokens") is not None:
        prompt_tokens = int(usage["prompt_tokens"])
    elif timings.get("prompt_n") is not None or timings.get("cache_n") is not None:
        prompt_tokens = int(timings.get("cache_n") or 0) + int(timings.get("prompt_n") or 0)

    cached_tokens: int | None = None
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        cached_tokens = int(details["cached_tokens"])
    elif timings.get("cache_n") is not None:
        cached_tokens = int(timings["cache_n"])

    completion_tokens = 0
    if usage.get("completion_tokens") is not None:
        completion_tokens = int(usage["completion_tokens"])
    elif timings.get("predicted_n") is not None:
        completion_tokens = int(timings["predicted_n"])

    total_tokens = int(usage.get("total_tokens") or 0)
    if not total_tokens:
        total_tokens = (prompt_tokens or 0) + completion_tokens

    prefill_ms: float | None = None
    if timings.get("prompt_ms") is not None:
        try:
            prefill_ms = float(timings["prompt_ms"])
        except (TypeError, ValueError):
            prefill_ms = None

    speed: float | None = None
    speed_source = "estimated"
    if timings.get("predicted_per_second") is not None:
        try:
            tps = float(timings["predicted_per_second"])
            if tps > 0:
                speed = tps
                speed_source = "server"
        except (TypeError, ValueError):
            pass
    if speed is None:
        denom = max(elapsed, 0.001)
        speed = (completion_tokens or total_tokens) / denom

    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "prefill_ms": prefill_ms,
        "speed": speed,
        "speed_source": speed_source,
        "cache_reported": cached_tokens is not None,
    }


def _format_request_metrics_log(metrics: dict) -> str:
    parts: list[str] = []
    pt = metrics.get("prompt_tokens")
    ct = metrics.get("cached_tokens")
    if pt is not None:
        if ct is not None and pt > 0:
            pct = round((ct / pt) * 100)
            parts.append(f"prompt {pt} tok (cached {ct}, {pct}% hit)")
        elif ct is not None:
            parts.append(f"prompt {pt} tok (cached {ct})")
        else:
            parts.append(f"prompt {pt} tok")
    pm = metrics.get("prefill_ms")
    if pm is not None:
        parts.append(f"prefill {pm:.0f} ms")
    sp = metrics.get("speed")
    comp = metrics.get("completion_tokens")
    if sp is not None:
        gen_part = f"gen {sp:.1f} tok/s"
        if comp:
            gen_part += f" ({comp} tok)"
        parts.append(gen_part)
    return "Request: " + ", ".join(parts) if parts else "Request completed."


async def _publish_metrics_snapshot(
    request: Request,
    *,
    extra: dict | None = None,
    live: bool = False,
) -> None:
    events = getattr(request.app.state, "events", None)
    if events is None:
        return
    s = request.app.state.store.get("session") or {}
    payload = {
        "type": "metrics",
        "live": live,
        "request_count": int(s.get("request_count") or 0),
        "token_count": int(s.get("token_count") or 0),
        "generation_speed": round(max(0.0, float(s.get("generation_speed") or 0.0)), 2),
        "total_prompt_tokens": int(s.get("total_prompt_tokens") or 0),
        "total_completion_tokens": int(s.get("total_completion_tokens") or 0),
        "total_cached_tokens": int(s.get("total_cached_tokens") or 0),
        "last_prompt_tokens": int(s.get("last_prompt_tokens") or 0),
        "last_cached_tokens": int(s.get("last_cached_tokens") or 0),
        "last_completion_tokens": int(s.get("last_completion_tokens") or 0),
        "last_prefill_ms": round(max(0.0, float(s.get("last_prefill_ms") or 0.0)), 1),
        "last_cache_reported": bool(s.get("last_cache_reported")),
        "last_metrics_source": s.get("last_metrics_source"),
        "last_activity": s.get("last_activity"),
    }
    if extra:
        payload.update(extra)
    await events.publish(payload)


async def _record_request_metrics(request: Request, metrics: dict) -> None:
    await asyncio.to_thread(
        request.app.state.store.increment_metrics,
        tokens=int(metrics.get("total_tokens") or 0),
        speed=metrics.get("speed"),
        prompt_tokens=metrics.get("prompt_tokens"),
        cached_tokens=metrics.get("cached_tokens"),
        prefill_ms=metrics.get("prefill_ms"),
        completion_tokens=metrics.get("completion_tokens"),
        cache_reported=metrics.get("cache_reported"),
        metrics_source=metrics.get("speed_source"),
    )
    events = getattr(request.app.state, "events", None)
    if events is not None:
        await events.publish({
            "type": "log",
            "level": "info",
            "message": _format_request_metrics_log(metrics),
        })
    await _publish_metrics_snapshot(
        request,
        extra={
            "prompt_tokens": metrics.get("prompt_tokens"),
            "cached_tokens": metrics.get("cached_tokens"),
            "completion_tokens": metrics.get("completion_tokens"),
            "total_tokens": metrics.get("total_tokens"),
            "prefill_ms": metrics.get("prefill_ms"),
            "cache_reported": metrics.get("cache_reported"),
            "metrics_source": metrics.get("speed_source"),
            "generation_speed": round(max(0.0, float(metrics.get("speed") or 0.0)), 2),
        },
        live=False,
    )


async def _upstream(request: Request) -> httpx.AsyncClient:
    """Create an upstream HTTP client when a session is running."""
    status = request.app.state.store.get("session", "status")
    if status == "reconnecting":
        raise HTTPException(
            status_code=503,
            detail={
                "message": "The private SSH tunnel to Colab is reconnecting. Please retry shortly.",
                "type": "service_unavailable",
                "code": "tunnel_reconnecting",
            },
            headers={"Retry-After": "5"},
        )
    if status != "running":
        raise HTTPException(status_code=503, detail="No model session is currently running.")
    return httpx.AsyncClient(timeout=httpx.Timeout(settings.request_timeout_seconds, connect=5.0),
                             limits=httpx.Limits(max_connections=12, max_keepalive_connections=6))


@router.get("/models")
async def models(request: Request):
    acquired = await _acquire_v1_slot()
    client: httpx.AsyncClient | None = None
    try:
        client = await _upstream(request)
        response = await client.get(f"http://{settings.local_api_host}:{settings.local_api_port}/v1/models")
        if response.status_code >= 400:
            err_payload, err_msg = _parse_upstream_error(response.status_code, response.content)
            await _log_upstream_error(request, response.status_code, err_msg)
            return JSONResponse(status_code=response.status_code, content=err_payload)
        return JSONResponse(response.json())
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=502, detail="The Colab model server is unavailable.") from None
    finally:
        if client is not None:
            await client.aclose()
        if acquired:
            _release_v1_slot()


async def forward_chat_completion_payload(request: Request, payload: dict) -> JSONResponse | StreamingResponse:
    """Forward a validated chat completion JSON payload through the active Colab tunnel gateway."""
    _enforce_vision_capability(request, payload)
    streaming = bool(payload.get("stream"))
    prompt_caching = bool(request.app.state.store.get("settings", "prompt_caching", default=True))
    upstream_body = _prepare_upstream_payload(payload, streaming, cache_prompt=prompt_caching)
    acquired = await _acquire_v1_slot()
    client: httpx.AsyncClient | None = None
    url = f"http://{settings.local_api_host}:{settings.local_api_port}/v1/chat/completions"
    started = time.monotonic()

    if streaming:
        response: httpx.Response | None = None
        try:
            client = await _upstream(request)
            had_countdown = bool(request.app.state.store.get("session", "idle_auto_stop_deadline"))
            await asyncio.to_thread(request.app.state.store.increment_metrics, requests=1)
            base_tokens = int(request.app.state.store.get("session", "token_count", default=0) or 0)
            await _publish_metrics_snapshot(request, live=True)
            if had_countdown:
                events = getattr(request.app.state, "events", None)
                if events is not None:
                    cancel_msg = "New request received; idle auto-stop countdown cancelled."
                    await events.publish({"type": "log", "level": "info", "message": cancel_msg})
                    await events.publish({"type": "idle_auto_stop", "status": "cancelled", "message": cancel_msg})
            req = client.build_request("POST", url, content=upstream_body,
                                       headers={"content-type": "application/json"})
            response = await client.send(req, stream=True)
            if response.status_code >= 400:
                raw_err = await response.aread()
                err_payload, err_msg = _parse_upstream_error(response.status_code, raw_err)
                await _log_upstream_error(request, response.status_code, err_msg)
                await response.aclose()
                await client.aclose()
                if acquired:
                    _release_v1_slot()
                return JSONResponse(status_code=response.status_code, content=err_payload)
        except HTTPException:
            if response is not None:
                await response.aclose()
            if client is not None:
                await client.aclose()
            if acquired:
                _release_v1_slot()
            raise
        except (httpx.HTTPError, OSError):
            if response is not None:
                await response.aclose()
            if client is not None:
                await client.aclose()
            if acquired:
                _release_v1_slot()
            raise HTTPException(status_code=502, detail="Connection to the Colab model server failed.") from None

        active_client = client
        active_response = response

        async def iterator() -> AsyncIterator[bytes]:
            output_chars = 0
            completed = False
            disconnected = False
            sse_buf = b""
            captured_usage: dict | None = None
            captured_timings: dict | None = None
            streamed_tokens = 0
            first_token_ts: float | None = None
            last_live_push = 0.0
            try:
                async for chunk in active_response.aiter_bytes():
                    if await request.is_disconnected():
                        disconnected = True
                        break
                    output_chars += len(chunk)
                    sse_buf += chunk
                    while b"\n" in sse_buf:
                        raw_line, sse_buf = sse_buf.split(b"\n", 1)
                        line = raw_line.strip()
                        if line.startswith(b"data:"):
                            data_part = line[5:].strip()
                            if data_part and data_part != b"[DONE]":
                                try:
                                    parsed = json.loads(data_part)
                                    if isinstance(parsed, dict):
                                        if isinstance(parsed.get("usage"), dict):
                                            captured_usage = parsed["usage"]
                                        if isinstance(parsed.get("timings"), dict):
                                            captured_timings = parsed["timings"]
                                        choices = parsed.get("choices")
                                        if isinstance(choices, list) and choices:
                                            first_choice = choices[0]
                                            delta = first_choice.get("delta") if isinstance(first_choice, dict) else None
                                            if isinstance(delta, dict) and (delta.get("content") or delta.get("reasoning_content")):
                                                streamed_tokens += 1
                                                now = time.monotonic()
                                                if first_token_ts is None:
                                                    first_token_ts = now
                                                if streamed_tokens == 1 or now - last_live_push >= 0.4:
                                                    last_live_push = now
                                                    await _publish_metrics_snapshot(
                                                        request,
                                                        live=True,
                                                        extra={
                                                            "token_count": base_tokens + streamed_tokens,
                                                            "generation_speed": round(
                                                                streamed_tokens / max(now - first_token_ts, 0.05),
                                                                2,
                                                            ),
                                                        },
                                                    )
                                except (ValueError, TypeError):
                                    pass
                    yield chunk
                completed = not disconnected
            except (asyncio.CancelledError, GeneratorExit):
                raise
            except (httpx.HTTPError, OSError) as exc:
                await _log_upstream_error(request, 502, f"Stream interrupted: {exc}")
                err_json = json.dumps({"error": {"message": f"Connection to the Colab model server was lost: {exc}",
                                                 "type": "upstream_error", "code": 502}}).encode("utf-8")
                yield b"data: " + err_json + b"\n\n"
                yield b"data: [DONE]\n\n"
            finally:
                await active_response.aclose()
                await active_client.aclose()
                if acquired:
                    _release_v1_slot()
                if completed:
                    elapsed = max(time.monotonic() - started, 0.001)
                    if captured_usage or captured_timings:
                        meta = {}
                        if captured_usage:
                            meta["usage"] = captured_usage
                        if captured_timings:
                            meta["timings"] = captured_timings
                        metrics = _extract_request_metrics(meta, elapsed)
                        await _record_request_metrics(request, metrics)
                    else:
                        tokens = max(0, output_chars // 16)
                        await asyncio.to_thread(request.app.state.store.increment_metrics, tokens=tokens, speed=tokens / elapsed)
                        await _publish_metrics_snapshot(request, live=False)

        return StreamingResponse(iterator(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    try:
        client = await _upstream(request)
        had_countdown = bool(request.app.state.store.get("session", "idle_auto_stop_deadline"))
        await asyncio.to_thread(request.app.state.store.increment_metrics, requests=1)
        await _publish_metrics_snapshot(request, live=True)
        if had_countdown:
            events = getattr(request.app.state, "events", None)
            if events is not None:
                cancel_msg = "New request received; idle auto-stop countdown cancelled."
                await events.publish({"type": "log", "level": "info", "message": cancel_msg})
                await events.publish({"type": "idle_auto_stop", "status": "cancelled", "message": cancel_msg})
        response = await client.post(url, content=upstream_body, headers={"content-type": "application/json"})
        if response.status_code >= 400:
            err_payload, err_msg = _parse_upstream_error(response.status_code, response.content)
            await _log_upstream_error(request, response.status_code, err_msg)
            return JSONResponse(status_code=response.status_code, content=err_payload)
        result = response.json()
        elapsed = max(time.monotonic() - started, 0.001)
        metrics = _extract_request_metrics(result if isinstance(result, dict) else {}, elapsed)
        if not metrics["total_tokens"] and isinstance(result, dict):
            choices = result.get("choices") or []
            text = "".join((choice.get("message") or {}).get("content", "") for choice in choices if isinstance(choice, dict))
            metrics["total_tokens"] = max(0, len(text) // 4)
            if not metrics["completion_tokens"]:
                metrics["completion_tokens"] = metrics["total_tokens"]
                metrics["speed"] = metrics["total_tokens"] / elapsed
        await _record_request_metrics(request, metrics)
        return JSONResponse(result)
    except HTTPException:
        raise
    except (httpx.HTTPError, OSError, ValueError, TypeError):
        raise HTTPException(status_code=502, detail="Connection to the Colab model server failed.") from None
    finally:
        if client is not None:
            await client.aclose()
        if acquired:
            _release_v1_slot()


def _validate_playground_payload(request: Request, payload: dict) -> dict:
    """Validate Playground chat input (text or OpenAI image_url content parts, bounded params)."""
    for forbidden in ("images", "attachments", "files"):
        if forbidden in payload:
            raise HTTPException(status_code=400, detail="Use OpenAI-style image_url content parts inside messages instead of top-level attachment fields.")

    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list) or not (1 <= len(raw_messages) <= 200):
        raise HTTPException(status_code=400, detail="Messages must be a list containing between 1 and 200 entries.")

    clean_messages: list[dict] = []
    allowed_roles = {"system", "user", "assistant"}
    max_image_bytes, max_images = _image_limits()
    total_images = 0
    for item in raw_messages:
        if not isinstance(item, dict):
            raise HTTPException(status_code=400, detail="Each message must be an object with role and content.")
        role = item.get("role")
        content = item.get("content")
        if role not in allowed_roles:
            raise HTTPException(status_code=400, detail="Message role must be system, user, or assistant.")
        if isinstance(content, str):
            clean_messages.append({"role": role, "content": content})
        elif isinstance(content, list):
            if role != "user":
                raise HTTPException(status_code=400, detail="Multipart content with images is only supported for user messages.")
            clean_parts: list[dict] = []
            for part in content:
                if not isinstance(part, dict):
                    raise HTTPException(status_code=400, detail="Each content part must be an object.")
                ptype = part.get("type")
                if ptype == "text":
                    txt = part.get("text")
                    if not isinstance(txt, str):
                        raise HTTPException(status_code=400, detail="Text content part must contain a string 'text' field.")
                    clean_parts.append({"type": "text", "text": txt})
                elif ptype == "image_url":
                    total_images += 1
                    if total_images > max_images:
                        raise HTTPException(
                            status_code=400,
                            detail=f"Too many images in request ({total_images}); maximum allowed is {max_images}.",
                        )
                    img_obj = part.get("image_url")
                    if not isinstance(img_obj, dict) or not isinstance(img_obj.get("url"), str):
                        raise HTTPException(
                            status_code=400,
                            detail="Each image_url content part must be an object with a non-empty 'url' string.",
                        )
                    _validate_image_url_value(img_obj["url"], max_image_bytes=max_image_bytes)
                    clean_parts.append({"type": "image_url", "image_url": dict(img_obj)})
                else:
                    raise HTTPException(status_code=400, detail="Only 'text' and 'image_url' content parts are supported.")
            if not clean_parts:
                raise HTTPException(status_code=400, detail="Message content list cannot be empty.")
            clean_messages.append({"role": role, "content": clean_parts})
        else:
            raise HTTPException(status_code=400, detail="Message content must be plain text or a list of content parts.")

    last_content = clean_messages[-1]["content"]
    if isinstance(last_content, str):
        if not last_content.strip():
            raise HTTPException(status_code=400, detail="The last message cannot be empty.")
    else:
        has_text = any(p.get("type") == "text" and p.get("text", "").strip() for p in last_content)
        has_image = any(p.get("type") == "image_url" for p in last_content)
        if not (has_text or has_image):
            raise HTTPException(status_code=400, detail="The last message cannot be empty.")

    repo_id = str(request.app.state.store.get("session", "repo_id") or "").strip()
    default_model = repo_id.split("/")[-1] if repo_id else "local-model"
    raw_model = payload.get("model")
    if raw_model is None:
        model = default_model
    elif isinstance(raw_model, str) and raw_model.strip() and len(raw_model.strip()) <= 194:
        model = raw_model.strip()
    else:
        raise HTTPException(status_code=400, detail="Invalid model identifier.")

    clean_payload: dict = {
        "model": model,
        "messages": clean_messages,
        "stream": bool(payload.get("stream", True)),
    }

    if "temperature" in payload and payload["temperature"] is not None:
        temp = payload["temperature"]
        if isinstance(temp, bool) or not isinstance(temp, (int, float)) or not (0.0 <= float(temp) <= 2.0):
            raise HTTPException(status_code=400, detail="temperature must be a number between 0 and 2.")
        clean_payload["temperature"] = float(temp)

    if "top_p" in payload and payload["top_p"] is not None:
        top_p = payload["top_p"]
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not (0.0 < float(top_p) <= 1.0):
            raise HTTPException(status_code=400, detail="top_p must be a number greater than 0 and at most 1.")
        clean_payload["top_p"] = float(top_p)

    if "max_tokens" in payload and payload["max_tokens"] is not None:
        mt = payload["max_tokens"]
        if isinstance(mt, bool) or not isinstance(mt, int) or not (1 <= mt <= 32768):
            raise HTTPException(status_code=400, detail="max_tokens must be an integer between 1 and 32768.")
        clean_payload["max_tokens"] = mt

    return clean_payload


async def playground_chat_completions(request: Request) -> JSONResponse | StreamingResponse:
    """Admin-authenticated Playground proxy; never exposes /v1 API keys or persists/logs prompt text."""
    body = await _read_bounded_body(request, settings.max_request_bytes)
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Request body must be valid JSON.") from None
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object.")

    clean_payload = _validate_playground_payload(request, payload)
    return await forward_chat_completion_payload(request, clean_payload)


@router.post("/chat/completions")
async def chat_completions(request: Request):
    body = await _read_bounded_body(request, settings.max_request_bytes)
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Request body must be valid JSON.") from None
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object.")

    return await forward_chat_completion_payload(request, payload)
