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


async def _upstream(request: Request) -> httpx.AsyncClient:
    """Create an upstream HTTP client when a session is running."""
    if request.app.state.store.get("session", "status") != "running":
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


@router.post("/chat/completions")
async def chat_completions(request: Request):
    body = await _read_bounded_body(request, settings.max_request_bytes)
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Request body must be valid JSON.") from None
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object.")

    streaming = bool(payload.get("stream"))
    acquired = await _acquire_v1_slot()
    client: httpx.AsyncClient | None = None
    url = f"http://{settings.local_api_host}:{settings.local_api_port}/v1/chat/completions"
    started = time.monotonic()

    if streaming:
        response: httpx.Response | None = None
        try:
            client = await _upstream(request)
            await asyncio.to_thread(request.app.state.store.increment_metrics, requests=1)
            req = client.build_request("POST", url, content=body,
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
            try:
                async for chunk in active_response.aiter_bytes():
                    if await request.is_disconnected():
                        break
                    output_chars += len(chunk)
                    yield chunk
                completed = True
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
                    tokens = max(0, output_chars // 16)
                    elapsed = max(time.monotonic() - started, 0.001)
                    await asyncio.to_thread(request.app.state.store.increment_metrics, tokens=tokens, speed=tokens / elapsed)

        return StreamingResponse(iterator(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    try:
        client = await _upstream(request)
        await asyncio.to_thread(request.app.state.store.increment_metrics, requests=1)
        response = await client.post(url, content=body, headers={"content-type": "application/json"})
        if response.status_code >= 400:
            err_payload, err_msg = _parse_upstream_error(response.status_code, response.content)
            await _log_upstream_error(request, response.status_code, err_msg)
            return JSONResponse(status_code=response.status_code, content=err_payload)
        result = response.json()
        usage = result.get("usage") if isinstance(result, dict) else {}
        usage = usage if isinstance(usage, dict) else {}
        total_tokens = int(usage.get("total_tokens") or usage.get("completion_tokens") or 0)
        elapsed = max(time.monotonic() - started, 0.001)
        if not total_tokens and isinstance(result, dict):
            choices = result.get("choices") or []
            text = "".join((choice.get("message") or {}).get("content", "") for choice in choices if isinstance(choice, dict))
            total_tokens = max(0, len(text) // 4)
        await asyncio.to_thread(
            request.app.state.store.increment_metrics,
            tokens=total_tokens,
            speed=(int(usage.get("completion_tokens") or total_tokens) / elapsed),
        )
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
