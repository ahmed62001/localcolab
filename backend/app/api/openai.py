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


async def _upstream(request: Request) -> httpx.AsyncClient | None:
    """Check admission / concurrency limits; return None if 429 should be sent."""
    if request.app.state.store.get("session", "status") != "running":
        raise HTTPException(status_code=503, detail="No model session is currently running.")
    await _ensure_v1_limiter()
    # Admission control: if the queue is full, immediately return 429.
    if _v1_queue is not None and _v1_queue.full():
        raise HTTPException(status_code=429, detail="Too many concurrent requests; please try again later.")
    # Reserve a slot (non-blocking; if somehow full, 429).
    if _v1_queue is not None:
        try:
            _v1_queue.put_nowait(None)
        except asyncio.QueueFull:
            raise HTTPException(status_code=429, detail="Too many concurrent requests; please try again later.")
    async with _v1_limiter:
        return httpx.AsyncClient(timeout=httpx.Timeout(settings.request_timeout_seconds, connect=5.0),
                                 limits=httpx.Limits(max_connections=12, max_keepalive_connections=6))


@router.get("/models")
async def models(request: Request):
    client = await _upstream(request)
    try:
        response = await client.get(f"http://{settings.local_api_host}:{settings.local_api_port}/v1/models")
        response.raise_for_status()
        return JSONResponse(response.json())
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=502, detail="The Colab model server is unavailable.") from None
    finally:
        await client.aclose()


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
    client = await _upstream(request)
    url = f"http://{settings.local_api_host}:{settings.local_api_port}/v1/chat/completions"
    started = time.monotonic()
    await asyncio.to_thread(request.app.state.store.increment_metrics, requests=1)

    if streaming:
        async def iterator() -> AsyncIterator[bytes]:
            output_chars = 0
            try:
                async with client.stream("POST", url, content=body,
                                         headers={"content-type": "application/json"}) as response:
                    if response.status_code >= 400:
                        detail = b'{"error":{"message":"The Colab model server rejected the request."}}'
                        yield b"data: " + detail + b"\n\n"
                        yield b"data: [DONE]\n\n"
                        return
                    async for chunk in response.aiter_bytes():
                        output_chars += len(chunk)
                        yield chunk
                tokens = max(0, output_chars // 16)
                elapsed = max(time.monotonic() - started, 0.001)
                await asyncio.to_thread(request.app.state.store.increment_metrics, tokens=tokens, speed=tokens / elapsed)
            except (httpx.HTTPError, OSError):
                yield b'data: {"error":{"message":"Connection to the Colab model server was lost."}}\n\n'
                yield b"data: [DONE]\n\n"
            finally:
                await client.aclose()
        return StreamingResponse(iterator(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    try:
        response = await client.post(url, content=body, headers={"content-type": "application/json"})
        if response.status_code >= 400:
            raise HTTPException(status_code=502, detail="The Colab model server rejected the request.")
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
    except (httpx.HTTPError, OSError, ValueError, TypeError):
        raise HTTPException(status_code=502, detail="Connection to the Colab model server failed.") from None
    finally:
        await client.aclose()
