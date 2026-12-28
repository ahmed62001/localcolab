from __future__ import annotations

import logging
import os
import secrets
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.api.openai import playground_chat_completions, router as openai_router
from app.colab.auth import AuthManager
from app.colab.cli import ColabCLI
from app.colab.public_api import ColabPublicAPIClient, validate_gcp_quota_project
from app.config import ensure_directories, settings
from app.core.events import EventBus
from app.core.history import HistoryStore
from app.core.local_access import LocalAccessGuard
from app.core.metrics import compute_session_metrics_summary
from app.core.notifications import NotificationStore
from app.core.presets import apply_preset_settings
from app.core.security import ValidationError, validate_gguf_file, validate_repo_id
from app.core.state import StateStore
from app.services.build_manager import BuildManager
from app.services.huggingface import HuggingFaceError, HuggingFaceService, build_repo_model_info, select_default_gguf
from app.services.recommendations import get_recommendations_for_tier
from app.services.session_manager import SessionError, SessionManager, _UNFINISHED_HISTORY_STATUSES
from app.tunnel.ssh import SSHTunnel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("localcolab")

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
ADMIN_COOKIE_NAME = "localcolab_admin_session"
ADMIN_SESSION_TTL_SECONDS = 12 * 3600
MAX_ADMIN_SESSIONS = 64
MAX_WS_SUBSCRIBERS = 20
AUTH_FAILURE_WINDOW_SECONDS = 60.0
MAX_AUTH_FAILURES_PER_WINDOW = 10
MAX_AUTH_FAILURE_CLIENTS = 1024


class StartRequest(BaseModel):
    repo_id: str = Field(min_length=3, max_length=194)
    filename: str = Field(min_length=5, max_length=512)
    gpu_selection: str | None = Field(default=None, pattern="^(AUTO|A100|L4|T4)$")
    context_size: str | None = Field(default=None, pattern="^(AUTO|16k|32k|64k|128k|256k|500k)$")
    parallel_requests: str | None = Field(default=None, pattern="^(AUTO|1|2|4)$")
    usage_preset: str | None = Field(default=None, pattern="^(agent|chat|custom)$")
    prompt_caching: bool | None = None


class CodeRequest(BaseModel):
    code: str = Field(min_length=1, max_length=4096)


class SignoutRequest(BaseModel):
    stop_active_session: bool = False
    force_signout: bool = False


class CLIV1MigrationRequest(BaseModel):
    enabled: bool
    confirm_authenticated: bool = False


class UnlockRequest(BaseModel):
    token: str = Field(min_length=1, max_length=512)


class SettingsRequest(BaseModel):
    upload_build_to_drive: bool | None = None
    language: str | None = Field(default=None, pattern="^(en|ar)$")
    theme: str | None = Field(default=None, pattern="^(dark|light)$")
    gpu_selection: str | None = Field(default=None, pattern="^(AUTO|A100|L4|T4)$")
    context_size: str | None = Field(default=None, pattern="^(AUTO|16k|32k|64k|128k|256k|500k)$")
    parallel_requests: str | None = Field(default=None, pattern="^(AUTO|1|2|4)$")
    usage_preset: str | None = Field(default=None, pattern="^(agent|chat|custom)$")
    prompt_caching: bool | None = None
    idle_auto_stop_enabled: bool | None = None
    idle_auto_stop_minutes: Literal[15, 30, 60] | None = None
    use_colab_public_api: bool | None = None
    gcp_quota_project: str | None = Field(default=None, max_length=64)


class NotificationRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    level: str = Field(default="info", pattern="^(info|success|warning|error)$")


def _event_to_notification(event: dict[str, Any]) -> tuple[str, str] | None:
    etype = event.get("type")
    if etype == "notification":
        return None
    status = str(event.get("status") or "").lower()
    message = str(event.get("message") or event.get("error") or "").strip()
    if etype == "session":
        if status == "running":
            return "success", message or "Model server is ready."
        if status == "error":
            return "error", message or "Session startup failed."
        if status == "stale":
            return "warning", message or "Colab session connection became stale."
        if status == "idle" and "stopped" in message.lower():
            return "info", message or "Session stopped."
    elif etype == "auth":
        if status == "authenticated":
            return "success", message or "Google Colab authentication completed."
        if status == "signed_out":
            return "info", message or "Signed out of Google Colab."
        if status in {"error", "blocked"}:
            return "error", message or "Authentication error."
    elif etype == "build":
        if status == "ready":
            return "success", message or "llama.cpp build is ready."
        if status == "error":
            return "error", message or "llama.cpp build failed."
    elif etype == "idle_warning":
        return "warning", message or "The model has been idle for a while."
    elif etype == "idle_auto_stop":
        if status == "countdown":
            return "warning", message or "Session idle: auto-stop countdown started."
        if status == "stopping":
            return "warning", message or "Idle timeout reached; stopping Colab session."
        if status == "stopped":
            return "info", message or "Session auto-stopped after inactivity."
        if status == "stop_failed":
            return "error", message or "Idle auto-stop failed to release the Colab runtime."
    return None


def _install_notification_hook(events: EventBus, notifications: NotificationStore) -> None:
    orig_publish = events.publish

    async def _hooked_publish(event: dict[str, Any]) -> None:
        await orig_publish(event)
        mapped = _event_to_notification(event)
        if mapped is not None:
            level, message = mapped
            rec = notifications.add(message, level=level)
            await orig_publish({"type": "notification", "notification": rec})

    events.publish = _hooked_publish  # type: ignore[method-assign]


def _parse_allowed_hosts() -> set[str]:
    return {
        host.strip().lower()
        for host in os.getenv("LOCALCOLAB_ALLOWED_HOSTS", "127.0.0.1,localhost,::1").split(",")
        if host.strip()
    }


def _configured_admin_token() -> str:
    return os.getenv("LOCALCOLAB_ADMIN_TOKEN", "").strip()


def _admin_auth_required(app: FastAPI) -> bool:
    return bool(getattr(app.state, "admin_token", "")) or bool(getattr(app.state, "require_ui_auth", False))


def _prune_admin_sessions(sessions: dict[str, float]) -> None:
    now = time.monotonic()
    expired = [k for k, exp in sessions.items() if exp <= now]
    for key in expired:
        sessions.pop(key, None)
    while len(sessions) > MAX_ADMIN_SESSIONS:
        oldest = min(sessions, key=sessions.get)
        sessions.pop(oldest, None)


def _client_ip(conn: Request | WebSocket) -> str:
    if conn.client and conn.client.host:
        return conn.client.host
    return "unknown"


def _get_auth_failures_store(app: FastAPI) -> dict[str, deque[float]]:
    store = getattr(app.state, "auth_failures", None)
    if not isinstance(store, dict):
        store = {}
        app.state.auth_failures = store
    return store


def _prune_ip_failures(store: dict[str, deque[float]], client_ip: str, now: float) -> deque[float] | None:
    bucket = store.get(client_ip)
    if bucket is None:
        return None
    while bucket and now - bucket[0] > AUTH_FAILURE_WINDOW_SECONDS:
        bucket.popleft()
    if not bucket:
        store.pop(client_ip, None)
        return None
    return bucket


def _is_auth_rate_limited(app: FastAPI, client_ip: str, now: float | None = None) -> bool:
    current = time.monotonic() if now is None else now
    store = _get_auth_failures_store(app)
    bucket = _prune_ip_failures(store, client_ip, current)
    return bucket is not None and len(bucket) >= MAX_AUTH_FAILURES_PER_WINDOW


def _record_auth_failure(app: FastAPI, client_ip: str, now: float | None = None) -> None:
    current = time.monotonic() if now is None else now
    store = _get_auth_failures_store(app)
    bucket = _prune_ip_failures(store, client_ip, current)
    if bucket is None:
        if len(store) >= MAX_AUTH_FAILURE_CLIENTS:
            for ip in list(store.keys()):
                _prune_ip_failures(store, ip, current)
            if len(store) >= MAX_AUTH_FAILURE_CLIENTS:
                oldest_ip = min(store, key=lambda ip: store[ip][-1])
                store.pop(oldest_ip, None)
        bucket = deque(maxlen=MAX_AUTH_FAILURES_PER_WINDOW * 2)
        store[client_ip] = bucket
    bucket.append(current)


def _extract_header_admin_tokens(headers: dict[str, str]) -> list[str]:
    candidates: list[str] = []
    auth_header = headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        bearer_val = auth_header[7:].strip()
        if bearer_val:
            candidates.append(bearer_val)
    token_header = headers.get("x-localcolab-admin-token", "").strip()
    if token_header:
        candidates.append(token_header)
    return candidates


def _check_admin_credential(
    app: FastAPI,
    headers: dict[str, str],
    cookies: dict[str, str],
    client_ip: str,
) -> Literal["ok", "unauthorized", "rate_limited"]:
    if not _admin_auth_required(app):
        return "ok"
    expected = getattr(app.state, "admin_token", "")
    if not expected:
        return "unauthorized"
    candidates = _extract_header_admin_tokens(headers)
    if candidates:
        if _is_auth_rate_limited(app, client_ip):
            return "rate_limited"
        expected_bytes = expected.encode("utf-8")
        if any(secrets.compare_digest(expected_bytes, candidate.encode("utf-8")) for candidate in candidates):
            return "ok"
        _record_auth_failure(app, client_ip)
        return "unauthorized"
    cookie_token = cookies.get(ADMIN_COOKIE_NAME, "")
    if cookie_token:
        sessions: dict[str, float] = getattr(app.state, "admin_sessions", {})
        _prune_admin_sessions(sessions)
        expires = sessions.get(cookie_token)
        if expires is not None and expires > time.monotonic():
            return "ok"
    return "unauthorized"


async def require_admin(request: Request) -> None:
    headers = {k.lower(): v for k, v in request.headers.items()}
    result = _check_admin_credential(request.app, headers, request.cookies, _client_ip(request))
    if result == "rate_limited":
        raise HTTPException(status_code=429, detail="Too many failed authentication attempts. Try again shortly.")
    if result != "ok":
        raise HTTPException(
            status_code=401,
            detail={"message": "Admin authentication required.", "code": "admin_auth_required"},
        )


async def require_csrf_header(request: Request) -> None:
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        if request.headers.get("x-localcolab-request") == "1":
            return
        # Allow non-browser admin automation that explicitly presents a valid admin token header.
        expected = getattr(request.app.state, "admin_token", "")
        if expected:
            headers = {k.lower(): v for k, v in request.headers.items()}
            candidates = _extract_header_admin_tokens(headers)
            if candidates:
                client_ip = _client_ip(request)
                if _is_auth_rate_limited(request.app, client_ip):
                    raise HTTPException(
                        status_code=429,
                        detail="Too many failed authentication attempts. Try again shortly.",
                    )
                expected_bytes = expected.encode("utf-8")
                if any(secrets.compare_digest(expected_bytes, candidate.encode("utf-8")) for candidate in candidates):
                    return
                _record_auth_failure(request.app, client_ip)
        raise HTTPException(status_code=403, detail="Missing required X-LocalColab-Request header.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_directories()
    admin_token = _configured_admin_token()
    allowed = _parse_allowed_hosts()
    non_loopback = allowed - LOOPBACK_HOSTS
    if non_loopback and len(admin_token) < 16:
        raise RuntimeError(
            "LOCALCOLAB_ADMIN_TOKEN (minimum 16 characters) is required when "
            f"LOCALCOLAB_ALLOWED_HOSTS includes non-loopback hosts: {', '.join(sorted(non_loopback))}"
        )
    store = StateStore()
    history = HistoryStore(path=store.path.parent / "history.json")
    notifications = NotificationStore(path=store.path.parent / "notifications.json")
    events = EventBus()
    _install_notification_hook(events, notifications)
    cli = ColabCLI()
    auth = AuthManager(cli, store, events)
    tunnel = SSHTunnel(cli, events)
    builds = BuildManager()
    hf = HuggingFaceService()
    public_api = ColabPublicAPIClient()
    manager = SessionManager(
        cli, auth, tunnel, store, events,
        history=history, builds=builds, hf=hf, public_api=public_api,
    )
    persisted_status = store.get("session", "status")
    if persisted_status in {"running", "provisioning", "bootstrapping", "building", "downloading_model", "connecting_tunnel", "reconnecting"}:
        store.replace_session({
            "status": "stale",
            "message": "LocalColab restarted. Reconnect with Quick restart or stop the saved Colab runtime.",
        })
    app.state.store = store
    app.state.history = history
    app.state.notifications = notifications
    app.state.events = events
    app.state.cli = cli
    app.state.auth = auth
    app.state.tunnel = tunnel
    app.state.manager = manager
    app.state.hf = hf
    app.state.builds = builds
    app.state.public_api = public_api
    app.state.admin_token = admin_token
    app.state.require_ui_auth = os.getenv("LOCALCOLAB_REQUIRE_UI_AUTH", "").strip().lower() in {"1", "true", "yes"}
    app.state.admin_sessions = {}
    app.state.auth_failures = {}
    yield
    await tunnel.stop()
    if auth.process and auth.process.returncode is None:
        await auth.cancel()


app = FastAPI(title="LocalColab", version="2.3.0", lifespan=lifespan)
allowed_hosts = _parse_allowed_hosts()
app.add_middleware(LocalAccessGuard, allowed_hosts=allowed_hosts)
app.include_router(openai_router)


@app.exception_handler(Exception)
async def safe_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled application error")
    return JSONResponse({"detail": "An unexpected internal error occurred."}, status_code=500)


@app.get("/healthz")
async def healthz():
    return {"status": "ok", "service": "localcolab"}


@app.post("/api/ui/unlock", dependencies=[Depends(require_csrf_header)])
async def ui_unlock(payload: UnlockRequest, request: Request, response: Response):
    expected = getattr(request.app.state, "admin_token", "")
    if not expected:
        return {"unlocked": True, "auth_required": False}
    now = time.monotonic()
    client_ip = _client_ip(request)
    if _is_auth_rate_limited(request.app, client_ip, now):
        raise HTTPException(status_code=429, detail="Too many failed unlock attempts. Try again shortly.")
    if not secrets.compare_digest(expected.encode("utf-8"), payload.token.encode("utf-8")):
        _record_auth_failure(request.app, client_ip, now)
        raise HTTPException(status_code=401, detail="Invalid admin token.")
    sessions: dict[str, float] = request.app.state.admin_sessions
    _prune_admin_sessions(sessions)
    session_id = secrets.token_urlsafe(32)
    sessions[session_id] = now + ADMIN_SESSION_TTL_SECONDS
    response.set_cookie(
        key=ADMIN_COOKIE_NAME,
        value=session_id,
        max_age=ADMIN_SESSION_TTL_SECONDS,
        httponly=True,
        samesite="strict",
        secure=request.url.scheme == "https",
        path="/",
    )
    return {"unlocked": True, "auth_required": True}


@app.post("/api/ui/logout", dependencies=[Depends(require_csrf_header)])
async def ui_logout(request: Request, response: Response):
    cookie_token = request.cookies.get(ADMIN_COOKIE_NAME, "")
    if cookie_token:
        request.app.state.admin_sessions.pop(cookie_token, None)
    response.delete_cookie(key=ADMIN_COOKIE_NAME, path="/", samesite="strict")
    return {"logged_out": True}


@app.get("/api/state", dependencies=[Depends(require_admin)])
async def get_state(request: Request):
    state = request.app.state.store.snapshot()
    session = state["session"]
    validated_host = getattr(request.state, "validated_host", None) or f"127.0.0.1:{settings.public_port}"
    scheme = "https" if request.url.scheme == "https" else "http"
    build_statuses = (
        request.app.state.builds.get_build_statuses()
        if getattr(request.app.state, "builds", None) is not None
        else BuildManager().get_build_statuses()
    )
    any_verified_build = any(item.get("verified") for item in build_statuses)
    legacy_cached = settings.build_cache.exists()
    legacy_bytes = settings.build_cache.stat().st_size if legacy_cached else 0
    cached_bytes = legacy_bytes or sum(int(item.get("size_bytes") or 0) for item in build_statuses if item.get("verified"))
    auth_status = await request.app.state.auth.status()
    return {
        "auth": auth_status,
        "session": session,
        "session_metrics": compute_session_metrics_summary(session),
        "settings": state["settings"],
        "connection": {
            "base_url": f"{scheme}://{validated_host}/v1",
            "model_id": (session["repo_id"].split("/")[-1] if session.get("repo_id") else None),
            "api_key": None,
            "api_key_configured": bool(state.get("api_key")),
            "tunnel_status": (
                "reconnecting"
                if session.get("status") == "reconnecting"
                else ("connected" if request.app.state.tunnel.process and request.app.state.tunnel.process.returncode is None else "disconnected")
            ),
        },
        "cache": {"build_cached": legacy_cached or any_verified_build,
                  "build_cache_bytes": cached_bytes},
        "builds": build_statuses,
        "cli_available": request.app.state.cli.available(),
        "cli_version": auth_status.get("cli_version"),
        "cli_supported_range": auth_status.get("cli_supported_range"),
        "ui_auth_required": _admin_auth_required(request.app),
    }


@app.post("/api/key/reveal", dependencies=[Depends(require_admin), Depends(require_csrf_header)])
async def reveal_key(request: Request):
    return {"api_key": request.app.state.store.get("api_key", default="")}


@app.post("/api/auth/start", dependencies=[Depends(require_admin), Depends(require_csrf_header)])
async def auth_start(request: Request):
    try:
        return await request.app.state.auth.start()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.post("/api/auth/code", dependencies=[Depends(require_admin), Depends(require_csrf_header)])
async def auth_code(payload: CodeRequest, request: Request):
    try:
        await request.app.state.auth.submit_code(payload.code)
        return {"accepted": True}
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.post("/api/auth/cancel", dependencies=[Depends(require_admin), Depends(require_csrf_header)])
async def auth_cancel(request: Request):
    await request.app.state.auth.cancel()
    return {"cancelled": True}


@app.post("/api/auth/cli-v1-migration", dependencies=[Depends(require_admin), Depends(require_csrf_header)])
async def auth_cli_v1_migration(payload: CLIV1MigrationRequest, request: Request):
    try:
        return await request.app.state.auth.set_v1_migration(
            enabled=payload.enabled,
            confirm_authenticated=payload.confirm_authenticated,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.post("/api/auth/signout", dependencies=[Depends(require_admin), Depends(require_csrf_header)])
async def auth_signout(request: Request, payload: SignoutRequest | None = None):
    body = payload or SignoutRequest()
    session = request.app.state.store.get("session", default={}) or {}
    live_states = {
        "running",
        "provisioning",
        "bootstrapping",
        "building",
        "downloading_model",
        "connecting_tunnel",
        "reconnecting",
    }
    has_live = session.get("status") in live_states
    has_stale_or_named = (not has_live) and (
        session.get("status") == "stale" or bool(session.get("session_name"))
    )
    history = getattr(request.app.state, "history", None)

    def _unfinished_history_names() -> list[str]:
        if history is None:
            return []
        names: list[str] = []
        seen: set[str] = set()
        for entry in history.list_entries():
            sname = entry.get("session_name")
            if sname and entry.get("final_status") in _UNFINISHED_HISTORY_STATUSES and sname not in seen:
                seen.add(sname)
                names.append(str(sname))
        return names

    if body.force_signout:
        remaining_names = _unfinished_history_names()
        if session.get("session_name") and session.get("session_name") not in remaining_names:
            remaining_names.insert(0, str(session["session_name"]))
        if remaining_names or has_live or has_stale_or_named:
            label = ", ".join(remaining_names) if remaining_names else "active session"
            await request.app.state.events.publish({
                "type": "log",
                "level": "warning",
                "message": f"User confirmed sign-out while Colab session record(s) still existed ({label}). Runtime may still be running in Colab.",
            })
        try:
            await request.app.state.auth.signout()
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        return {"signed_out": True, "forced": True}

    if has_live and not body.stop_active_session:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "session_active",
                "message": "A Colab session is currently running. Stop it before signing out so no runtime is orphaned.",
            },
        )
    if (has_live and body.stop_active_session) or has_stale_or_named:
        try:
            result = await request.app.state.manager.stop()
        except SessionError as exc:
            result = {"stopped": False, "error": str(exc)}
        if not result.get("stopped"):
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "stop_failed",
                    "message": "Could not stop the active Colab session. Sign-out was aborted so the runtime is not orphaned.",
                },
            )
    unfinished_names = _unfinished_history_names()
    if unfinished_names and hasattr(request.app.state.manager, "stop_unfinished_history_sessions"):
        ok, failed_names = await request.app.state.manager.stop_unfinished_history_sessions()
        if not ok:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "stop_failed",
                    "message": f"Could not confirm stop for Colab session(s) {', '.join(failed_names)}. Sign-out was aborted so the runtime is not orphaned.",
                },
            )
    try:
        await request.app.state.auth.signout()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    return {"signed_out": True}


@app.get("/api/recommendations", dependencies=[Depends(require_admin)])
async def get_recommendations(request: Request, gpu: str | None = None):
    if gpu is not None and gpu.strip().upper() not in {"AUTO", "A100", "L4", "T4"}:
        raise HTTPException(status_code=400, detail=f"Unsupported GPU tier: {gpu!r}. Expected 'AUTO', 'A100', 'L4', or 'T4'.")
    session = request.app.state.store.get("session", default={}) or {}
    allocated_gpu = (
        session.get("gpu")
        if session.get("status") in {"running", "reconnecting", "provisioning", "bootstrapping", "building", "downloading_model", "connecting_tunnel"}
        else None
    )
    selected_gpu = gpu.strip().upper() if gpu is not None else str(request.app.state.store.get("settings", "gpu_selection", default="AUTO") or "AUTO")
    return get_recommendations_for_tier(selected_gpu, allocated_gpu=allocated_gpu)


@app.get("/api/hf/search", dependencies=[Depends(require_admin)])
async def hf_search(q: str, request: Request):
    try:
        return {"items": await request.app.state.hf.search_models(q)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except Exception:
        raise HTTPException(status_code=502, detail="Could not reach Hugging Face right now.") from None


@app.get("/api/hf/models/{repo_id:path}/files", dependencies=[Depends(require_admin)])
async def hf_files(repo_id: str, request: Request, filename: str | None = None):
    try:
        cleaned = validate_repo_id(repo_id)
        selected_file = validate_gguf_file(filename) if filename is not None else None
        hf = request.app.state.hf
        if hasattr(hf, "inspect_repo_files"):
            return await hf.inspect_repo_files(cleaned, selected_filename=selected_file)
        raw_files = await hf.list_gguf_files(cleaned)
        return build_repo_model_info(cleaned, raw_files, selected_filename=selected_file)
    except (ValidationError, HuggingFaceError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except Exception:
        raise HTTPException(status_code=502, detail="Could not reach Hugging Face right now.") from None


@app.post("/api/session/start", dependencies=[Depends(require_admin), Depends(require_csrf_header)])
async def session_start(payload: StartRequest, request: Request):
    try:
        repo = validate_repo_id(payload.repo_id)
        filename = validate_gguf_file(payload.filename)
        overrides = {
            k: v
            for k, v in (
                ("gpu_selection", payload.gpu_selection),
                ("context_size", payload.context_size),
                ("parallel_requests", payload.parallel_requests),
                ("usage_preset", payload.usage_preset),
                ("prompt_caching", payload.prompt_caching),
            )
            if v is not None
        }
        if overrides:
            current = request.app.state.store.get("settings", default={}) or {}
            normalized = apply_preset_settings(current, overrides)
            request.app.state.store.update("settings", normalized)
        return await request.app.state.manager.start(repo, filename)
    except (ValidationError, SessionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.post("/api/session/stop", dependencies=[Depends(require_admin), Depends(require_csrf_header)])
async def session_stop(request: Request):
    try:
        return await request.app.state.manager.stop()
    except SessionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.post("/api/session/restart", dependencies=[Depends(require_admin), Depends(require_csrf_header)])
async def session_restart(request: Request):
    try:
        return await request.app.state.manager.restart()
    except SessionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.post("/api/key/rotate", dependencies=[Depends(require_admin), Depends(require_csrf_header)])
async def rotate_key(request: Request):
    return {"api_key": request.app.state.store.rotate_api_key()}


@app.post("/api/playground/chat", dependencies=[Depends(require_admin), Depends(require_csrf_header)])
async def playground_chat(request: Request):
    return await playground_chat_completions(request)


@app.patch("/api/settings", dependencies=[Depends(require_admin), Depends(require_csrf_header)])
async def update_settings(payload: SettingsRequest, request: Request):
    values = payload.model_dump(exclude_none=True)
    if "gcp_quota_project" in values:
        try:
            values["gcp_quota_project"] = validate_gcp_quota_project(values["gcp_quota_project"])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
    current = request.app.state.store.get("settings", default={}) or {}
    normalized = apply_preset_settings(current, values)
    request.app.state.store.update("settings", normalized)
    if normalized.get("idle_auto_stop_enabled") is False:
        if request.app.state.store.get("session", "idle_auto_stop_deadline"):
            request.app.state.store.replace_session({
                "idle_auto_stop_deadline": None,
                "idle_auto_stop_countdown_seconds": None,
            })
            await request.app.state.events.publish({
                "type": "log",
                "level": "info",
                "message": "Idle auto-stop disabled; pending countdown cancelled.",
            })
            await request.app.state.events.publish({
                "type": "idle_auto_stop",
                "status": "cancelled",
                "message": "Idle auto-stop disabled; pending countdown cancelled.",
            })
    await request.app.state.events.publish({"type": "settings", "message": "Settings saved."})
    return {"settings": request.app.state.store.get("settings")}


@app.get("/api/builds", dependencies=[Depends(require_admin)])
async def list_builds(request: Request):
    builds = getattr(request.app.state, "builds", None)
    if builds is None:
        builds = BuildManager()
        request.app.state.builds = builds
    return {"builds": builds.get_build_statuses()}


@app.post("/api/builds/{tier}/download", dependencies=[Depends(require_admin), Depends(require_csrf_header)])
async def download_build(tier: str, request: Request):
    norm_tier = tier.strip().upper()
    if norm_tier not in ("T4", "L4", "A100"):
        raise HTTPException(status_code=400, detail=f"Unsupported build tier: {tier!r}. Expected 'T4', 'L4', or 'A100'.")
    builds = getattr(request.app.state, "builds", None)
    if builds is None:
        builds = BuildManager()
        request.app.state.builds = builds
    try:
        status = await builds.download_pinned_build(norm_tier, request.app.state.events)
        return {"build": status}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None


@app.get("/api/history", dependencies=[Depends(require_admin)])
async def get_history(request: Request):
    history = getattr(request.app.state, "history", None)
    if history is None:
        return {"items": []}
    return {"items": history.list_entries()}


@app.post("/api/history/{entry_id}/rerun", dependencies=[Depends(require_admin), Depends(require_csrf_header)])
async def rerun_history(entry_id: str, request: Request):
    history = getattr(request.app.state, "history", None)
    entry = history.get(entry_id) if history is not None else None
    if entry is None:
        raise HTTPException(status_code=404, detail="History entry not found.")
    try:
        repo = validate_repo_id(entry.get("repo_id", ""))
        filename = validate_gguf_file(entry.get("filename", ""))
        entry_ctx = entry.get("context_size", "AUTO")
        entry_par = entry.get("parallel_requests", "AUTO")
        entry_cache = bool(entry.get("prompt_caching", True))
        entry_preset = entry.get("usage_preset")
        if entry_preset not in ("agent", "chat", "custom"):
            entry_preset = "agent" if (entry_ctx == "AUTO" and entry_par == "AUTO" and entry_cache) else "custom"
        request.app.state.store.update("settings", {
            "gpu_selection": entry.get("gpu_selection", "AUTO"),
            "context_size": entry_ctx,
            "parallel_requests": entry_par,
            "usage_preset": entry_preset,
            "prompt_caching": entry_cache,
            "upload_build_to_drive": bool(entry.get("upload_build_to_drive", False)),
        })
        return await request.app.state.manager.start(repo, filename)
    except (ValidationError, SessionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.delete("/api/history/{entry_id}", dependencies=[Depends(require_admin), Depends(require_csrf_header)])
@app.post("/api/history/{entry_id}/terminate", dependencies=[Depends(require_admin), Depends(require_csrf_header)])
async def terminate_history(entry_id: str, request: Request):
    try:
        return await request.app.state.manager.terminate_and_delete(entry_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="History entry not found.") from None
    except SessionError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": "terminate_failed", "message": str(exc)},
        ) from None


@app.get("/api/notifications", dependencies=[Depends(require_admin)])
async def get_notifications(request: Request):
    notifications = getattr(request.app.state, "notifications", None)
    if notifications is None:
        return {"items": [], "unread_count": 0}
    return {"items": notifications.list_entries(), "unread_count": notifications.unread_count()}


@app.post("/api/notifications", dependencies=[Depends(require_admin), Depends(require_csrf_header)])
async def create_notification(payload: NotificationRequest, request: Request):
    notifications = getattr(request.app.state, "notifications", None)
    if notifications is None:
        notifications = NotificationStore(path=request.app.state.store.path.parent / "notifications.json")
        request.app.state.notifications = notifications
    rec = notifications.add(payload.message, level=payload.level)
    await request.app.state.events.publish({"type": "notification", "notification": rec})
    return {"notification": rec, "unread_count": notifications.unread_count()}


@app.post("/api/notifications/read", dependencies=[Depends(require_admin), Depends(require_csrf_header)])
async def mark_notifications_read(request: Request):
    notifications = getattr(request.app.state, "notifications", None)
    if notifications is None:
        return {"marked_read": 0, "unread_count": 0}
    count = notifications.mark_all_read()
    return {"marked_read": count, "unread_count": 0}


@app.delete("/api/notifications", dependencies=[Depends(require_admin), Depends(require_csrf_header)])
async def clear_notifications(request: Request):
    notifications = getattr(request.app.state, "notifications", None)
    if notifications is not None:
        notifications.clear()
    return {"cleared": True, "unread_count": 0}


@app.get("/api/events/history", dependencies=[Depends(require_admin)])
async def event_history(request: Request):
    return {"events": list(request.app.state.events.history)}


@app.websocket("/api/events")
async def events_socket(websocket: WebSocket):
    headers = {k.lower(): v for k, v in websocket.headers.items()}
    auth_result = _check_admin_credential(websocket.app, headers, websocket.cookies, _client_ip(websocket))
    if auth_result != "ok":
        await websocket.close(code=1013 if auth_result == "rate_limited" else 1008)
        return
    if len(websocket.app.state.events.subscribers) >= MAX_WS_SUBSCRIBERS:
        await websocket.close(code=1013)
        return
    await websocket.accept()
    queue = await websocket.app.state.events.subscribe()
    try:
        for event in list(websocket.app.state.events.history)[-40:]:
            if event.get("type") == "metrics":
                continue
            await websocket.send_json(event)
        while True:
            event = await queue.get()
            await websocket.send_json(event)
    except WebSocketDisconnect:
        pass
    finally:
        await websocket.app.state.events.unsubscribe(queue)


FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIR), name="assets")


@app.get("/")
async def index():
    return FileResponse(FRONTEND_DIR / "index.html")
