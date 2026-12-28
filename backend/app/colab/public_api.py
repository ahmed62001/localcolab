from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import filelock
import httpx

from app.colab.keyring_backend import PersistentFileKeyring, TokenStorageError
from app.core.security import redact

COLAB_PUBLIC_API_BASE = "https://colaboratory.googleapis.com"
COLABORATORY_SCOPE = "https://www.googleapis.com/auth/colaboratory"
KEYRING_SERVICE_NAME = "google-colab-cli"
KEYRING_USERNAME = "oauth_token"
DEFAULT_TOKEN_URI = "https://oauth2.googleapis.com/token"
GCP_PROJECT_ID_RE = re.compile(r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$")
TOKEN_REFRESH_MARGIN_SECONDS = 600
_OAUTH_TOKEN_EXPIRY_BUFFER_SECONDS = 120
_OWNER_ONLY_MODE = 0o600
_RUNTIME_NAME_RE = re.compile(r"^runtimes/[A-Za-z0-9._-]+$")
_OPERATION_NAME_RE = re.compile(r"^operations/[A-Za-z0-9._/-]+$")


def validate_gcp_quota_project(raw: str | None) -> str:
    """Validate and normalize an optional GCP quota project ID."""
    cleaned = str(raw or "").strip()
    if not cleaned:
        return ""
    if not GCP_PROJECT_ID_RE.fullmatch(cleaned):
        raise ValueError(
            "Invalid GCP quota project ID. Use 6-30 lowercase letters, digits, or hyphens, "
            "starting with a letter and ending with a letter or digit."
        )
    return cleaned


@dataclass(frozen=True)
class PublicRuntime:
    name: str
    endpoint: str
    url: str
    token: str
    token_expires_at: datetime
    accelerator: str
    shape: str
    variant: str = "GPU"


class ColabPublicAPIError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        http_status: int | None = None,
        grpc_status: str | None = None,
        reason: str | None = None,
        auth_required: bool = False,
    ) -> None:
        safe_message = redact(message)
        super().__init__(safe_message)
        self.message = safe_message
        self.http_status = http_status
        self.grpc_status = grpc_status
        self.reason = reason
        self.auth_required = auth_required


def _parse_scopes(raw_scopes: Any) -> set[str]:
    if isinstance(raw_scopes, (list, tuple, set)):
        return {str(s).strip() for s in raw_scopes if str(s).strip()}
    if isinstance(raw_scopes, str):
        return {s.strip() for s in raw_scopes.split() if s.strip()}
    return set()


def _parse_utc_datetime(raw: Any) -> datetime | None:
    if not raw:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_utc_z(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def inspect_colaboratory_scope(
    keyring_factory: Callable[[], Any] = PersistentFileKeyring,
) -> bool | None:
    """Inspect stored OAuth scopes locally without exposing or logging tokens."""
    try:
        kr = keyring_factory()
        raw = kr.get_password(KEYRING_SERVICE_NAME, KEYRING_USERNAME)
    except (TokenStorageError, OSError, Exception):
        return None
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    if "scopes" not in data:
        return None
    scopes = _parse_scopes(data.get("scopes"))
    return COLABORATORY_SCOPE in scopes


async def _load_and_refresh_access_token(
    http_client: httpx.AsyncClient,
    keyring_factory: Callable[[], Any] = PersistentFileKeyring,
) -> str:
    """Load OAuth access token from keyring, refreshing via refresh_token if near expiry."""
    try:
        kr = keyring_factory()
        raw = kr.get_password(KEYRING_SERVICE_NAME, KEYRING_USERNAME)
    except (TokenStorageError, OSError) as exc:
        raise ColabPublicAPIError(
            f"Could not read Google credentials from token storage: {exc}",
            reason="NOT_AUTHENTICATED",
            auth_required=True,
        ) from None
    if not raw:
        raise ColabPublicAPIError(
            "Sign in to Google Colab from Settings before using the official Colab API.",
            reason="NOT_AUTHENTICATED",
            auth_required=True,
        )
    try:
        creds = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        raise ColabPublicAPIError(
            "Stored Google credentials are unreadable. Sign out and sign in again in Settings → Account.",
            reason="NOT_AUTHENTICATED",
            auth_required=True,
        ) from None
    if not isinstance(creds, dict):
        raise ColabPublicAPIError(
            "Stored Google credentials are invalid. Sign out and sign in again in Settings → Account.",
            reason="NOT_AUTHENTICATED",
            auth_required=True,
        )

    if "scopes" in creds:
        scopes = _parse_scopes(creds.get("scopes"))
        if COLABORATORY_SCOPE not in scopes:
            raise ColabPublicAPIError(
                "Your Google sign-in is missing the required 'colaboratory' API scope. "
                "Sign out in Settings → Account and sign in again.",
                reason="MISSING_SCOPE",
                auth_required=True,
            )

    now = datetime.now(timezone.utc)
    access_token = str(creds.get("token") or "").strip()
    expiry = _parse_utc_datetime(creds.get("expiry"))
    if access_token and expiry is not None:
        if (expiry - now).total_seconds() > _OAUTH_TOKEN_EXPIRY_BUFFER_SECONDS:
            return access_token

    refresh_token = str(creds.get("refresh_token") or "").strip()
    client_id = str(creds.get("client_id") or "").strip()
    client_secret = str(creds.get("client_secret") or "").strip()
    if not (refresh_token and client_id and client_secret):
        if access_token and expiry is None:
            return access_token
        raise ColabPublicAPIError(
            "Google authentication expired and cannot be refreshed automatically. "
            "Sign in again in Settings → Account.",
            reason="NOT_AUTHENTICATED",
            auth_required=True,
        )

    token_uri = str(creds.get("token_uri") or DEFAULT_TOKEN_URI).strip() or DEFAULT_TOKEN_URI
    try:
        resp = await http_client.post(
            token_uri,
            data={
                "grant_type": "refresh_token",
                "client_id": client_id,
                "client_secret": client_secret,
                "refresh_token": refresh_token,
            },
            timeout=30.0,
        )
    except httpx.HTTPError as exc:
        raise ColabPublicAPIError(
            f"Could not refresh Google OAuth token: {type(exc).__name__}. Check connectivity and retry.",
            reason="TOKEN_REFRESH_FAILED",
        ) from None

    if resp.status_code in (400, 401):
        raise ColabPublicAPIError(
            "Google authentication expired or was revoked. Sign in again in Settings → Account.",
            http_status=resp.status_code,
            reason="NOT_AUTHENTICATED",
            auth_required=True,
        )
    if not resp.is_success:
        raise ColabPublicAPIError(
            f"Google OAuth token refresh failed (HTTP {resp.status_code}).",
            http_status=resp.status_code,
            reason="TOKEN_REFRESH_FAILED",
        )

    try:
        token_data = resp.json()
    except (json.JSONDecodeError, ValueError):
        raise ColabPublicAPIError(
            "Google OAuth token endpoint returned an invalid response.",
            reason="TOKEN_REFRESH_FAILED",
        ) from None

    new_token = str(token_data.get("access_token") or "").strip()
    if not new_token:
        raise ColabPublicAPIError(
            "Google OAuth token refresh did not return an access token. Sign in again in Settings → Account.",
            reason="NOT_AUTHENTICATED",
            auth_required=True,
        )

    expires_in_raw = token_data.get("expires_in", 3600)
    try:
        expires_in = max(60, int(expires_in_raw))
    except (TypeError, ValueError):
        expires_in = 3600
    creds["token"] = new_token
    creds["expiry"] = _format_utc_z(datetime.now(timezone.utc) + timedelta(seconds=expires_in))
    if isinstance(token_data.get("scope"), str) and token_data["scope"].strip():
        creds["scopes"] = token_data["scope"].strip().split()
    try:
        kr.set_password(KEYRING_SERVICE_NAME, KEYRING_USERNAME, json.dumps(creds))
    except (TokenStorageError, OSError):
        # Continue with the valid in-memory token for this request.
        pass
    return new_token


def is_public_api_capacity_error(exc: ColabPublicAPIError) -> bool:
    """Return True strictly for capacity refusals (NO_RUNTIMES) eligible for tier step-down."""
    return exc.reason == "NO_RUNTIMES"


def _extract_error_info(error_obj: dict[str, Any]) -> tuple[int | None, str | None, str, str | None]:
    raw_code = error_obj.get("code")
    code: int | None = raw_code if isinstance(raw_code, int) and not isinstance(raw_code, bool) else None
    grpc_status = str(error_obj.get("status") or "").strip() or None
    server_msg = str(error_obj.get("message") or "").strip()
    reason: str | None = None
    details = error_obj.get("details")
    if isinstance(details, list):
        for item in details:
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("@type") or "")
            if item_type.endswith("ErrorInfo") or "reason" in item:
                cand = str(item.get("reason") or "").strip()
                if cand:
                    reason = cand
                    break
    return code, grpc_status, server_msg, reason


def _raise_for_api_error(
    *,
    http_status: int | None,
    payload: Any,
    quota_project: str,
    gpu: str | None = None,
    raw_text: str = "",
) -> None:
    error_obj: dict[str, Any] = {}
    if isinstance(payload, dict):
        if isinstance(payload.get("error"), dict):
            error_obj = payload["error"]
        elif "code" in payload or "message" in payload or "details" in payload or "status" in payload:
            error_obj = payload
    code, grpc_status, server_msg, reason = _extract_error_info(error_obj)
    low_msg = (server_msg or raw_text or "").lower()
    gpu_label = gpu or "GPU"
    project_label = quota_project or "(unset)"

    if reason == "NO_RUNTIMES":
        raise ColabPublicAPIError(
            f"Google Colab currently has no available {gpu_label} capacity (NO_RUNTIMES). "
            "Try again later — LocalColab does not retry allocations automatically.",
            http_status=http_status,
            grpc_status=grpc_status or "FAILED_PRECONDITION",
            reason=reason,
        )
    if reason == "TOO_MANY_RUNTIMES":
        raise ColabPublicAPIError(
            "Your Google Colab account has reached the maximum number of active runtimes (TOO_MANY_RUNTIMES). "
            "Stop another session first.",
            http_status=http_status,
            grpc_status=grpc_status or "FAILED_PRECONDITION",
            reason=reason,
        )
    if reason == "USAGE_LIMIT_EXCEEDED":
        raise ColabPublicAPIError(
            "Your Google Colab usage or compute unit limit has been reached (USAGE_LIMIT_EXCEEDED).",
            http_status=http_status,
            grpc_status=grpc_status or "FAILED_PRECONDITION",
            reason=reason,
        )
    if reason == "SERVICE_DISABLED" or "has not been used in project" in low_msg or "it is disabled" in low_msg:
        raise ColabPublicAPIError(
            f"The Colab API (colaboratory.googleapis.com) is not enabled on GCP project '{project_label}'. "
            f"Enable it in Google Cloud Console or via 'gcloud services enable colaboratory.googleapis.com --project {project_label}'.",
            http_status=http_status,
            grpc_status=grpc_status or "PERMISSION_DENIED",
            reason=reason or "SERVICE_DISABLED",
        )
    if reason == "ACCESS_TOKEN_SCOPE_INSUFFICIENT":
        raise ColabPublicAPIError(
            "Your Google sign-in is missing the required 'colaboratory' API scope. "
            "Sign out in Settings → Account and sign in again.",
            http_status=http_status,
            grpc_status=grpc_status or "PERMISSION_DENIED",
            reason=reason,
            auth_required=True,
        )
    if reason in {"USER_PROJECT_DENIED", "CONSUMER_INVALID"} or (
        "quota project" in low_msg and (http_status == 403 or grpc_status == "PERMISSION_DENIED" or code == 7)
    ):
        raise ColabPublicAPIError(
            f"GCP quota project '{project_label}' was rejected (permission denied). "
            "Check the Project ID and ensure your account has Service Usage access on that project.",
            http_status=http_status,
            grpc_status=grpc_status or "PERMISSION_DENIED",
            reason=reason or "USER_PROJECT_DENIED",
        )
    if http_status == 429 or grpc_status == "RESOURCE_EXHAUSTED" or code == 8:
        raise ColabPublicAPIError(
            "Colab API quota or rate limit exceeded (RESOURCE_EXHAUSTED). Wait before trying again.",
            http_status=http_status,
            grpc_status=grpc_status or "RESOURCE_EXHAUSTED",
            reason=reason or "RESOURCE_EXHAUSTED",
        )
    if http_status == 401 or grpc_status == "UNAUTHENTICATED" or code == 16:
        raise ColabPublicAPIError(
            "Google authentication expired or was rejected (401). Sign in again in Settings → Account.",
            http_status=http_status,
            grpc_status=grpc_status or "UNAUTHENTICATED",
            reason=reason or "UNAUTHENTICATED",
            auth_required=True,
        )
    if http_status == 403 or grpc_status == "PERMISSION_DENIED" or code == 7:
        raise ColabPublicAPIError(
            f"Colab API permission denied (403). Verify GCP quota project '{project_label}', "
            "that colaboratory.googleapis.com is enabled, and that your sign-in includes the 'colaboratory' scope.",
            http_status=http_status,
            grpc_status=grpc_status or "PERMISSION_DENIED",
            reason=reason or "PERMISSION_DENIED",
        )
    if http_status == 409 or grpc_status == "ALREADY_EXISTS" or code == 6:
        raise ColabPublicAPIError(
            "A Colab runtime with that ID already exists.",
            http_status=http_status,
            grpc_status=grpc_status or "ALREADY_EXISTS",
            reason=reason or "ALREADY_EXISTS",
        )
    if grpc_status == "FAILED_PRECONDITION" or code == 9:
        detail = server_msg or "Runtime creation precondition failed."
        suffix = f" ({reason})" if reason else ""
        raise ColabPublicAPIError(
            f"Colab refused the request{suffix}: {detail}",
            http_status=http_status,
            grpc_status=grpc_status or "FAILED_PRECONDITION",
            reason=reason or "FAILED_PRECONDITION",
        )
    if http_status is not None and http_status >= 500:
        raise ColabPublicAPIError(
            f"Colab API returned HTTP {http_status}. LocalColab does not retry allocations automatically.",
            http_status=http_status,
            grpc_status=grpc_status,
            reason=reason,
        )
    msg = server_msg or f"Colab API request failed (HTTP {http_status})."
    raise ColabPublicAPIError(msg, http_status=http_status, grpc_status=grpc_status, reason=reason)


def _normalize_runtime_spec(item: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    spec = item.get("key") or item.get("runtimeSpec") or item
    if not isinstance(spec, dict):
        return None
    variant = str(spec.get("variant") or "").strip().upper()
    accelerator = str(spec.get("accelerator") or "").strip().upper()
    shape = str(spec.get("shape") or "SHAPE_STANDARD").strip().upper()
    if not variant or not accelerator:
        return None
    eligible = item.get("eligible")
    if eligible is None and isinstance(spec, dict):
        eligible = spec.get("eligible")
    return {
        "variant": variant,
        "accelerator": accelerator,
        "shape": shape or "SHAPE_STANDARD",
        "eligible": True if eligible is None else bool(eligible),
    }


def _select_spec_for_gpu(
    specs: list[dict[str, Any]],
    *,
    requested_gpus: list[str],
    strict_gpu: str | None,
) -> dict[str, Any]:
    eligible_gpu_specs = [
        s for s in specs
        if s.get("variant") == "VARIANT_GPU" and s.get("eligible") is not False
    ]

    def _pick_shape(gpu_name: str) -> dict[str, Any] | None:
        matches = [s for s in eligible_gpu_specs if s.get("accelerator") == gpu_name]
        if not matches:
            return None
        for preferred_shape in ("SHAPE_STANDARD", "SHAPE_HIGHMEM"):
            for m in matches:
                if m.get("shape") == preferred_shape:
                    return m
        return matches[0]

    if strict_gpu:
        target = strict_gpu.strip().upper()
        chosen = _pick_shape(target)
        if chosen is None:
            raise ColabPublicAPIError(
                f"Your account is not eligible for Colab {target} via the official API (no silent downgrade performed).",
                reason="INELIGIBLE_GPU",
            )
        return chosen

    for candidate in requested_gpus:
        target = str(candidate or "").strip().upper()
        if not target:
            continue
        chosen = _pick_shape(target)
        if chosen is not None:
            return chosen

    wanted = ", ".join(requested_gpus) if requested_gpus else "requested GPU"
    raise ColabPublicAPIError(
        f"No eligible Colab runtime spec found for: {wanted}.",
        reason="INELIGIBLE_GPU",
    )


def _parse_public_runtime(data: dict[str, Any], *, fallback_accelerator: str = "", fallback_shape: str = "") -> PublicRuntime:
    if not isinstance(data, dict):
        raise ColabPublicAPIError("Colab API returned an invalid runtime payload.")
    name = str(data.get("name") or "").strip()
    if not name or not _RUNTIME_NAME_RE.fullmatch(name):
        raise ColabPublicAPIError("Colab API runtime response is missing a valid runtime name.")
    conn = data.get("connectionInfo")
    if not isinstance(conn, dict):
        raise ColabPublicAPIError("Colab API runtime response is missing connectionInfo.")
    url = str(conn.get("url") or "").strip()
    token = str(conn.get("token") or "").strip()
    expire_raw = conn.get("expireTime")
    if not url or not token:
        raise ColabPublicAPIError("Colab API runtime response is missing proxy URL or token.")
    expires_at = _parse_utc_datetime(expire_raw)
    if expires_at is None:
        expires_at = datetime.now(timezone.utc) + timedelta(seconds=3600)
    endpoint = str(conn.get("endpoint") or "").strip() or name.removeprefix("runtimes/")
    spec = data.get("runtimeSpec") if isinstance(data.get("runtimeSpec"), dict) else {}
    accelerator = str(spec.get("accelerator") or fallback_accelerator or "NONE").strip().upper()
    shape = str(spec.get("shape") or fallback_shape or "SHAPE_STANDARD").strip().upper()
    raw_variant = str(spec.get("variant") or "VARIANT_GPU").strip().upper()
    if raw_variant == "VARIANT_TPU":
        variant = "TPU"
    elif raw_variant == "VARIANT_CPU":
        variant = "DEFAULT"
    else:
        variant = "GPU"
    return PublicRuntime(
        name=name,
        endpoint=endpoint,
        url=url,
        token=token,
        token_expires_at=expires_at,
        accelerator=accelerator,
        shape=shape,
        variant=variant,
    )


class ColabPublicAPIClient:
    """Async client for the official Colab public API (colaboratory.googleapis.com/v1beta)."""

    def __init__(
        self,
        *,
        base_url: str = COLAB_PUBLIC_API_BASE,
        transport: httpx.AsyncBaseTransport | None = None,
        keyring_factory: Callable[[], Any] = PersistentFileKeyring,
        operation_poll_interval: float = 2.0,
        operation_timeout_seconds: float = 180.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.transport = transport
        self.keyring_factory = keyring_factory
        self.operation_poll_interval = max(0.0, float(operation_poll_interval))
        self.operation_timeout_seconds = max(1.0, float(operation_timeout_seconds))

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=self.transport, timeout=60.0)

    def _require_quota_project(self, quota_project: str | None) -> str:
        raw = str(quota_project or "").strip()
        if not raw:
            raise ColabPublicAPIError(
                "Configure a GCP quota project ID in Settings → Account before using the official Colab API.",
                reason="MISSING_QUOTA_PROJECT",
            )
        try:
            return validate_gcp_quota_project(raw)
        except ValueError as exc:
            raise ColabPublicAPIError(str(exc), reason="MISSING_QUOTA_PROJECT") from None

    async def _headers(self, client: httpx.AsyncClient, project: str) -> dict[str, str]:
        token = await _load_and_refresh_access_token(client, self.keyring_factory)
        return {
            "Authorization": f"Bearer {token}",
            "X-Goog-User-Project": project,
            "Accept": "application/json",
        }

    @staticmethod
    def _safe_json(resp: httpx.Response) -> Any:
        try:
            return resp.json()
        except (json.JSONDecodeError, ValueError):
            return None

    async def list_runtime_specs(self, quota_project: str) -> list[dict[str, Any]]:
        project = self._require_quota_project(quota_project)
        async with self._client() as client:
            headers = await self._headers(client, project)
            try:
                resp = await client.get(f"{self.base_url}/v1beta/runtimespecs", headers=headers, timeout=30.0)
            except httpx.HTTPError as exc:
                raise ColabPublicAPIError(
                    f"Could not reach Colab API to list runtime specs: {type(exc).__name__}."
                ) from None
            payload = self._safe_json(resp)
            if not resp.is_success:
                _raise_for_api_error(
                    http_status=resp.status_code,
                    payload=payload,
                    quota_project=project,
                    raw_text=resp.text,
                )
        raw_list = []
        if isinstance(payload, dict):
            raw_list = payload.get("runtimeSpecs") or payload.get("runtime_specs") or []
        if not isinstance(raw_list, list):
            return []
        specs: list[dict[str, Any]] = []
        for item in raw_list:
            normalized = _normalize_runtime_spec(item)
            if normalized is not None:
                specs.append(normalized)
        return specs

    async def create_runtime(
        self,
        *,
        requested_gpus: list[str],
        strict_gpu: str | None,
        quota_project: str,
        specs: list[dict[str, Any]] | None = None,
    ) -> PublicRuntime:
        """Issue at most ONE POST /v1beta/runtimes (no allocation retries, no silent downgrade)."""
        project = self._require_quota_project(quota_project)
        if specs is None:
            specs = await self.list_runtime_specs(project)
        chosen = _select_spec_for_gpu(
            specs,
            requested_gpus=requested_gpus,
            strict_gpu=strict_gpu,
        )
        request_id = str(uuid.uuid4())
        body = {
            "runtimeSpec": {
                "variant": chosen["variant"],
                "accelerator": chosen["accelerator"],
                "shape": chosen["shape"],
            }
        }
        target_gpu = chosen["accelerator"]

        async with self._client() as client:
            headers = await self._headers(client, project)
            # Single POST /v1beta/runtimes — never retry allocation on any error or timeout.
            try:
                resp = await client.post(
                    f"{self.base_url}/v1beta/runtimes",
                    params={"requestId": request_id},
                    json=body,
                    headers=headers,
                    timeout=60.0,
                )
            except httpx.TimeoutException:
                raise ColabPublicAPIError(
                    f"Colab API request for {target_gpu} timed out. LocalColab does not retry allocations "
                    "automatically; check Colab before trying again.",
                    reason="ALLOCATION_TIMEOUT",
                ) from None
            except httpx.HTTPError as exc:
                raise ColabPublicAPIError(
                    f"Colab API allocation request failed: {type(exc).__name__}. "
                    "LocalColab does not retry allocations automatically."
                ) from None

            payload = self._safe_json(resp)
            if not resp.is_success:
                _raise_for_api_error(
                    http_status=resp.status_code,
                    payload=payload,
                    quota_project=project,
                    gpu=target_gpu,
                    raw_text=resp.text,
                )

            if not isinstance(payload, dict):
                raise ColabPublicAPIError("Colab API returned an invalid create runtime response.")

            # Direct Runtime response (no LRO wrapper)
            if "connectionInfo" in payload and "done" not in payload:
                return _parse_public_runtime(
                    payload,
                    fallback_accelerator=target_gpu,
                    fallback_shape=chosen["shape"],
                )

            op = payload
            deadline = asyncio.get_running_loop().time() + self.operation_timeout_seconds
            use_wait = True

            while not op.get("done"):
                if "error" in op and op.get("error"):
                    break
                op_name = str(op.get("name") or "").strip()
                if not op_name or not _OPERATION_NAME_RE.fullmatch(op_name):
                    raise ColabPublicAPIError(
                        "Colab API returned an incomplete operation without a valid operation name."
                    )
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise ColabPublicAPIError(
                        f"Timed out waiting for Colab {target_gpu} provisioning operation to finish. "
                        "Check Colab to confirm whether a runtime was created.",
                        reason="OPERATION_TIMEOUT",
                    )
                headers = await self._headers(client, project)
                try:
                    if use_wait:
                        wait_s = max(1, min(30, int(remaining)))
                        poll_resp = await client.get(
                            f"{self.base_url}/v1beta/{op_name}:wait",
                            params={"timeout": f"{wait_s}s"},
                            headers=headers,
                            timeout=wait_s + 15.0,
                        )
                        if poll_resp.status_code in (404, 405, 501):
                            use_wait = False
                            poll_resp = await client.get(
                                f"{self.base_url}/v1beta/{op_name}",
                                headers=headers,
                                timeout=30.0,
                            )
                    else:
                        if self.operation_poll_interval > 0:
                            await asyncio.sleep(min(self.operation_poll_interval, remaining))
                        poll_resp = await client.get(
                            f"{self.base_url}/v1beta/{op_name}",
                            headers=headers,
                            timeout=30.0,
                        )
                except httpx.HTTPError as exc:
                    raise ColabPublicAPIError(
                        f"Lost connection while waiting for Colab {target_gpu} operation: {type(exc).__name__}. "
                        "Check Colab before retrying."
                    ) from None

                poll_payload = self._safe_json(poll_resp)
                if not poll_resp.is_success:
                    _raise_for_api_error(
                        http_status=poll_resp.status_code,
                        payload=poll_payload,
                        quota_project=project,
                        gpu=target_gpu,
                        raw_text=poll_resp.text,
                    )
                if not isinstance(poll_payload, dict):
                    raise ColabPublicAPIError("Colab API returned an invalid operation status response.")
                op = poll_payload

            if op.get("error"):
                _raise_for_api_error(
                    http_status=None,
                    payload=op["error"],
                    quota_project=project,
                    gpu=target_gpu,
                )

            runtime_obj = op.get("response")
            if not isinstance(runtime_obj, dict):
                raise ColabPublicAPIError("Colab API operation finished without a runtime response.")
            return _parse_public_runtime(
                runtime_obj,
                fallback_accelerator=target_gpu,
                fallback_shape=chosen["shape"],
            )

    async def get_runtime(self, runtime_name: str, *, quota_project: str) -> PublicRuntime:
        project = self._require_quota_project(quota_project)
        name = str(runtime_name or "").strip()
        if not _RUNTIME_NAME_RE.fullmatch(name):
            raise ColabPublicAPIError(f"Invalid Colab runtime name: {name!r}.")
        async with self._client() as client:
            headers = await self._headers(client, project)
            try:
                resp = await client.get(
                    f"{self.base_url}/v1beta/{name}",
                    headers=headers,
                    timeout=30.0,
                )
            except httpx.HTTPError as exc:
                raise ColabPublicAPIError(
                    f"Could not fetch Colab runtime status: {type(exc).__name__}."
                ) from None
            payload = self._safe_json(resp)
            if not resp.is_success:
                _raise_for_api_error(
                    http_status=resp.status_code,
                    payload=payload,
                    quota_project=project,
                    raw_text=resp.text,
                )
        if not isinstance(payload, dict):
            raise ColabPublicAPIError("Colab API returned an invalid runtime response.")
        return _parse_public_runtime(payload)

    async def delete_runtime(self, runtime_name: str, *, quota_project: str) -> dict[str, bool]:
        project = self._require_quota_project(quota_project)
        name = str(runtime_name or "").strip()
        if not _RUNTIME_NAME_RE.fullmatch(name):
            raise ColabPublicAPIError(f"Invalid Colab runtime name: {name!r}.")
        async with self._client() as client:
            headers = await self._headers(client, project)
            try:
                resp = await client.delete(
                    f"{self.base_url}/v1beta/{name}",
                    headers=headers,
                    timeout=60.0,
                )
            except httpx.HTTPError as exc:
                raise ColabPublicAPIError(
                    f"Could not delete Colab runtime '{name}': {type(exc).__name__}."
                ) from None
            if resp.status_code == 404:
                return {"deleted": True, "already_gone": True}
            if resp.status_code in (200, 204) or resp.is_success:
                return {"deleted": True, "already_gone": False}
            payload = self._safe_json(resp)
            _raise_for_api_error(
                http_status=resp.status_code,
                payload=payload,
                quota_project=project,
                raw_text=resp.text,
            )
            return {"deleted": False, "already_gone": False}


# ---------------------------------------------------------------------------
# google-colab-cli 0.8.1 sessions.json compatibility helpers
# ---------------------------------------------------------------------------

def _private_opener(path: str, flags: int) -> int:
    return os.open(path, flags, _OWNER_ONLY_MODE)


def _make_private(path: Path) -> None:
    with contextlib.suppress(OSError):
        os.chmod(path, _OWNER_ONLY_MODE)


@contextlib.contextmanager
def _sessions_lock(config_path: Path, *, write: bool) -> Iterator[dict[str, Any]]:
    config_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    rwlock = filelock.ReadWriteLock(f"{config_path}.lock", is_singleton=False)
    if write:
        with rwlock.write_lock():
            with open(config_path, "a+", encoding="utf-8", opener=_private_opener) as handle:
                handle.seek(0)
                raw = handle.read()
                try:
                    data = json.loads(raw) if raw and not raw.isspace() else {}
                except json.JSONDecodeError:
                    data = {}
                if not isinstance(data, dict):
                    data = {}
                yield data
                handle.seek(0)
                handle.truncate()
                handle.write(json.dumps(data, indent=2))
                handle.flush()
                os.fsync(handle.fileno())
        _make_private(config_path)
    else:
        if not config_path.exists():
            yield {}
            return
        with rwlock.read_lock():
            try:
                raw = config_path.read_text("utf-8")
                data = json.loads(raw) if raw and not raw.isspace() else {}
            except (OSError, json.JSONDecodeError):
                data = {}
            yield data if isinstance(data, dict) else {}


def register_cli_session(config_path: Path, session_name: str, runtime: PublicRuntime) -> dict[str, Any]:
    """Write a SessionState entry byte-compatible with google-colab-cli 0.8.1."""
    entry: dict[str, Any] = {
        "name": session_name,
        "token": runtime.token,
        "url": runtime.url,
        "endpoint": runtime.endpoint,
        "token_expires_at": runtime.token_expires_at.astimezone(timezone.utc).isoformat(),
        "variant": runtime.variant,
        "accelerator": runtime.accelerator,
        "machine_shape": "HIGH_RAM" if runtime.shape == "SHAPE_HIGHMEM" else "STANDARD",
        "kernel_id": None,
        "session_id": None,
        "last_execution": None,
        "running": None,
    }
    with _sessions_lock(config_path, write=True) as sessions:
        sessions[session_name] = entry
    return dict(entry)


def read_cli_session(config_path: Path, session_name: str) -> Optional[dict[str, Any]]:
    with _sessions_lock(config_path, write=False) as sessions:
        entry = sessions.get(session_name)
        return dict(entry) if isinstance(entry, dict) else None


def update_cli_session_proxy(config_path: Path, session_name: str, runtime: PublicRuntime) -> bool:
    """Refresh only proxy url/token/expiry while preserving kernel_id/session_id/etc."""
    with _sessions_lock(config_path, write=True) as sessions:
        entry = sessions.get(session_name)
        if not isinstance(entry, dict):
            return False
        entry["token"] = runtime.token
        entry["url"] = runtime.url
        entry["token_expires_at"] = runtime.token_expires_at.astimezone(timezone.utc).isoformat()
        if not entry.get("endpoint") and runtime.endpoint:
            entry["endpoint"] = runtime.endpoint
        sessions[session_name] = entry
        return True


def remove_cli_session(config_path: Path, session_name: str) -> bool:
    with _sessions_lock(config_path, write=True) as sessions:
        if session_name in sessions:
            del sessions[session_name]
            return True
        return False
