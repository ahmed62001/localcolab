from __future__ import annotations

import asyncio
import json
import time
from typing import AsyncIterator

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import settings
from app.core.security import verify_api_key

#: Maximum number of concurrent /v1 requests allowed.
V1_MAX_CONCURRENT = 12
#: Maximum queue size; new requests receive 429 when the queue is full.
V1_MAX_QUEUE = 24
#: Admission rate per second (rough token bucket).
V1_ADMISSION_RATE = 4.0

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


def _parse_upstream_error(status_code: int, raw_body: bytes) -> tuple[dict, str]:
    """Extract the real upstream error payload and human-readable message."""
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
            payload["error"] = normalized_err
            return payload, msg
        if isinstance(err, str) and err.strip():
            msg = err.strip()
            return {"error": {"message": msg, "type": "upstream_error", "code": status_code}}, msg
        detail = parsed.get("detail")
        if isinstance(detail, str) and detail.strip():
            msg = detail.strip()
            return {"error": {"message": msg, "type": "upstream_error", "code": status_code}}, msg
        if isinstance(detail, dict) and detail.get("message"):
            msg = str(detail["message"]).strip()
            return {"error": {"message": msg, "type": "upstream_error", "code": status_code}}, msg

    msg = text[:500] if text else f"Upstream model server returned HTTP {status_code}."
    return {"error": {"message": msg, "type": "upstream_error", "code": status_code}}, msg


async def _log_upstream_error(request: Request, status_code: int, message: str) -> None:
    events = getattr(request.app.state, "events", None)
    if events is not None:
        await events.publish({
            "type": "log",
            "level": "error",
            "message": f"Model server error (HTTP {status_code}): {message[:400]}",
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
        await events.publish({
            "type": "metrics",
            "prompt_tokens": metrics.get("prompt_tokens"),
            "cached_tokens": metrics.get("cached_tokens"),
            "completion_tokens": metrics.get("completion_tokens"),
            "total_tokens": metrics.get("total_tokens"),
            "prefill_ms": metrics.get("prefill_ms"),
            "cache_reported": metrics.get("cache_reported"),
            "metrics_source": metrics.get("speed_source"),
            "generation_speed": round(max(0.0, float(metrics.get("speed") or 0.0)), 2),
        })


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

        return StreamingResponse(iterator(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    try:
        client = await _upstream(request)
        had_countdown = bool(request.app.state.store.get("session", "idle_auto_stop_deadline"))
        await asyncio.to_thread(request.app.state.store.increment_metrics, requests=1)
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
    """Strictly validate Playground chat input (text-only messages, bounded params, no attachments)."""
    for forbidden in ("images", "attachments", "files"):
        if forbidden in payload:
            raise HTTPException(status_code=400, detail="Image and file attachments are not supported in Playground.")

    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list) or not (1 <= len(raw_messages) <= 200):
        raise HTTPException(status_code=400, detail="Messages must be a list containing between 1 and 200 entries.")

    clean_messages: list[dict[str, str]] = []
    allowed_roles = {"system", "user", "assistant"}
    for item in raw_messages:
        if not isinstance(item, dict):
            raise HTTPException(status_code=400, detail="Each message must be an object with role and content.")
        role = item.get("role")
        content = item.get("content")
        if role not in allowed_roles:
            raise HTTPException(status_code=400, detail="Message role must be system, user, or assistant.")
        if not isinstance(content, str):
            raise HTTPException(status_code=400, detail="Message content must be plain text.")
        clean_messages.append({"role": role, "content": content})

    if not clean_messages[-1]["content"].strip():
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
