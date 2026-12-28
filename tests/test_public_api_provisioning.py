from __future__ import annotations

import asyncio
import json
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from dataclasses import replace
from app.colab.auth import AuthManager
from app.colab.cli import ColabCLI, CommandResult
import app.config as app_config
import app.agent.runner as agent_runner_mod
import app.services.session_manager as sm_mod
from app.colab.public_api import (
    COLABORATORY_SCOPE,
    ColabPublicAPIClient,
    ColabPublicAPIError,
    KEYRING_SERVICE_NAME,
    KEYRING_USERNAME,
    PublicRuntime,
    inspect_colaboratory_scope,
    read_cli_session,
    register_cli_session,
    remove_cli_session,
    update_cli_session_proxy,
    validate_gcp_quota_project,
)
from app.core.events import EventBus
from app.core.history import HistoryStore
from app.core.state import StateStore
from app.main import app
from app.services.session_manager import SessionError, SessionManager


class _FakeKeyring:
    def __init__(self, initial: dict[str, Any] | None = None) -> None:
        self.data: dict[tuple[str, str], str] = {}
        if initial is not None:
            self.data[(KEYRING_SERVICE_NAME, KEYRING_USERNAME)] = json.dumps(initial)

    def get_password(self, service: str, username: str) -> str | None:
        return self.data.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        self.data[(service, username)] = password


def _valid_creds(
    *,
    scopes: list[str] | None = None,
    expires_in_seconds: int = 3600,
    token: str = "secret-access-token-12345",
) -> dict[str, Any]:
    return {
        "token": token,
        "refresh_token": "secret-refresh-token-99999",
        "token_uri": "https://oauth2.googleapis.com/token",
        "client_id": "764086051850-fake.apps.googleusercontent.com",
        "client_secret": "secret-client-secret-abcde",
        "scopes": scopes if scopes is not None else [
            "openid",
            "https://www.googleapis.com/auth/userinfo.email",
            "https://www.googleapis.com/auth/cloud-platform",
            COLABORATORY_SCOPE,
        ],
        "expiry": (datetime.now(timezone.utc) + timedelta(seconds=expires_in_seconds)).isoformat().replace("+00:00", "Z"),
    }


def _runtime_payload(
    *,
    name: str = "runtimes/rt-l4-abc",
    accelerator: str = "L4",
    shape: str = "SHAPE_HIGHMEM",
    url: str = "https://8080-gpu-l4-s-abc.prod.colab.dev",
    token: str = "proxy-token-xyz",
    expires_in_seconds: int = 3600,
    endpoint: str | None = "gpu-l4-s-abc",
) -> dict[str, Any]:
    conn: dict[str, Any] = {
        "url": url,
        "token": token,
        "expireTime": (datetime.now(timezone.utc) + timedelta(seconds=expires_in_seconds)).isoformat().replace("+00:00", "Z"),
    }
    if endpoint is not None:
        conn["endpoint"] = endpoint
    return {
        "name": name,
        "runtimeSpec": {
            "variant": "VARIANT_GPU",
            "accelerator": accelerator,
            "shape": shape,
        },
        "connectionInfo": conn,
    }


def _specs_payload(*items: tuple[str, str, str, bool]) -> dict[str, Any]:
    return {
        "runtimeSpecs": [
            {
                "key": {"variant": variant, "accelerator": acc, "shape": shape},
                "eligible": eligible,
            }
            for variant, acc, shape, eligible in items
        ]
    }


class _DummyCLI:
    def __init__(self, config_path: Path, results: list[CommandResult] | None = None) -> None:
        self.binary = "colab-mock"
        self.config_path = config_path
        self._results = list(results or [])
        self.calls: list[tuple[str, ...]] = []

    def available(self) -> bool:
        return True

    def version_status(self, *, allow_v1_migration: bool = False, refresh: bool = False) -> dict[str, Any]:
        return {
            "installed_version": "0.8.1",
            "supported_range": ">=0.8.0,<1.0.0",
            "supported": True,
            "is_v1_or_newer": False,
            "migration_required": False,
            "migration_enabled": False,
            "error": None,
            "migration_steps": [],
        }

    def ensure_supported_version(self, *, allow_v1_migration: bool = False, refresh: bool = False) -> dict[str, Any]:
        return self.version_status()

    async def run(self, *args: str, **kwargs: Any) -> CommandResult:
        self.calls.append(tuple(args))
        if self._results:
            return self._results.pop(0)
        return CommandResult(0, "ok")


class _DummyTunnel:
    def __init__(self) -> None:
        self.process = None
        self.is_running = False
        self.started: list[str] = []
        self.stopped = 0

    async def start(self, session_name: str, **kwargs: Any) -> None:
        self.started.append(session_name)

    async def stop(self) -> None:
        self.stopped += 1

    async def probe(self) -> bool:
        return True


def _make_runtime(*, name: str = "runtimes/rt-l4-1", accelerator: str = "L4", expires_in: int = 3600, token: str = "tok-1") -> PublicRuntime:
    return PublicRuntime(
        name=name,
        endpoint="gpu-l4-s-1",
        url="https://8080-gpu-l4-s-1.prod.colab.dev",
        token=token,
        token_expires_at=datetime.now(timezone.utc) + timedelta(seconds=expires_in),
        accelerator=accelerator,
        shape="SHAPE_HIGHMEM",
        variant="GPU",
    )


def test_validate_gcp_quota_project():
    assert validate_gcp_quota_project("") == ""
    assert validate_gcp_quota_project("  my-colab-proj-1  ") == "my-colab-proj-1"
    for bad in ("MyProject", "ab", "1project", "bad_proj", "proj-", "a" * 35):
        with pytest.raises(ValueError):
            validate_gcp_quota_project(bad)


def test_inspect_colaboratory_scope():
    kr_ok = _FakeKeyring(_valid_creds())
    assert inspect_colaboratory_scope(lambda: kr_ok) is True

    kr_missing = _FakeKeyring(_valid_creds(scopes=["openid", "https://www.googleapis.com/auth/cloud-platform"]))
    assert inspect_colaboratory_scope(lambda: kr_missing) is False

    kr_empty = _FakeKeyring(None)
    assert inspect_colaboratory_scope(lambda: kr_empty) is None

    kr_str_scope = _FakeKeyring({**_valid_creds(), "scopes": f"openid {COLABORATORY_SCOPE}"})
    assert inspect_colaboratory_scope(lambda: kr_str_scope) is True


def test_create_runtime_sync_l4_single_post_and_headers():
    requests_seen: list[httpx.Request] = []
    kr = _FakeKeyring(_valid_creds())

    def handler(req: httpx.Request) -> httpx.Response:
        requests_seen.append(req)
        if req.method == "GET" and req.url.path == "/v1beta/runtimespecs":
            return httpx.Response(200, json=_specs_payload(
                ("VARIANT_GPU", "T4", "SHAPE_STANDARD", True),
                ("VARIANT_GPU", "L4", "SHAPE_HIGHMEM", True),
            ))
        if req.method == "POST" and req.url.path == "/v1beta/runtimes":
            body = json.loads(req.content)
            assert body == {"runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_HIGHMEM"}}
            assert req.url.params.get("requestId")
            assert req.headers["X-Goog-User-Project"] == "my-gcp-project"
            assert req.headers["Authorization"] == "Bearer secret-access-token-12345"
            return httpx.Response(200, json={"name": "operations/op-1", "done": True, "response": _runtime_payload()})
        return httpx.Response(404, json={"error": {"code": 404, "message": "unexpected"}})

    client = ColabPublicAPIClient(transport=httpx.MockTransport(handler), keyring_factory=lambda: kr)
    rt = asyncio.run(client.create_runtime(requested_gpus=["L4"], strict_gpu="L4", quota_project="my-gcp-project"))
    assert rt.name == "runtimes/rt-l4-abc"
    assert rt.endpoint == "gpu-l4-s-abc"
    assert rt.accelerator == "L4"
    assert rt.shape == "SHAPE_HIGHMEM"
    post_calls = [r for r in requests_seen if r.method == "POST"]
    assert len(post_calls) == 1


def test_create_runtime_lro_wait_does_not_retry_post():
    requests_seen: list[httpx.Request] = []
    kr = _FakeKeyring(_valid_creds())

    def handler(req: httpx.Request) -> httpx.Response:
        requests_seen.append(req)
        if req.method == "GET" and req.url.path == "/v1beta/runtimespecs":
            return httpx.Response(200, json=_specs_payload(("VARIANT_GPU", "L4", "SHAPE_STANDARD", True)))
        if req.method == "POST" and req.url.path == "/v1beta/runtimes":
            return httpx.Response(200, json={"name": "operations/op-lro-1", "done": False})
        if req.method == "GET" and req.url.path == "/v1beta/operations/op-lro-1:wait":
            return httpx.Response(200, json={"name": "operations/op-lro-1", "done": True, "response": _runtime_payload(shape="SHAPE_STANDARD")})
        return httpx.Response(404, json={})

    client = ColabPublicAPIClient(
        transport=httpx.MockTransport(handler),
        keyring_factory=lambda: kr,
        operation_poll_interval=0.0,
    )
    rt = asyncio.run(client.create_runtime(requested_gpus=["L4"], strict_gpu="L4", quota_project="my-gcp-project"))
    assert rt.accelerator == "L4"
    assert len([r for r in requests_seen if r.method == "POST"]) == 1
    assert len([r for r in requests_seen if r.url.path.endswith(":wait")]) == 1


def test_create_runtime_l4_no_silent_downgrade():
    requests_seen: list[httpx.Request] = []
    kr = _FakeKeyring(_valid_creds())

    def handler(req: httpx.Request) -> httpx.Response:
        requests_seen.append(req)
        return httpx.Response(200, json=_specs_payload(("VARIANT_GPU", "T4", "SHAPE_STANDARD", True)))

    client = ColabPublicAPIClient(transport=httpx.MockTransport(handler), keyring_factory=lambda: kr)
    with pytest.raises(ColabPublicAPIError) as exc_info:
        asyncio.run(client.create_runtime(requested_gpus=["L4"], strict_gpu="L4", quota_project="my-gcp-project"))
    assert exc_info.value.reason == "INELIGIBLE_GPU"
    assert "no silent downgrade" in str(exc_info.value).lower()
    assert len([r for r in requests_seen if r.method == "POST"]) == 0


@pytest.mark.parametrize("mode", ["503", "timeout", "no_runtimes"])
def test_create_runtime_never_retries_allocation(mode: str):
    post_count = 0
    kr = _FakeKeyring(_valid_creds())

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal post_count
        if req.method == "GET" and req.url.path == "/v1beta/runtimespecs":
            return httpx.Response(200, json=_specs_payload(("VARIANT_GPU", "L4", "SHAPE_STANDARD", True)))
        if req.method == "POST" and req.url.path == "/v1beta/runtimes":
            post_count += 1
            if mode == "503":
                return httpx.Response(503, json={"error": {"code": 503, "message": "Service unavailable"}})
            if mode == "timeout":
                raise httpx.ReadTimeout("timed out", request=req)
            return httpx.Response(200, json={
                "name": "operations/op-fail",
                "done": True,
                "error": {
                    "code": 9,
                    "status": "FAILED_PRECONDITION",
                    "message": "No capacity",
                    "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "NO_RUNTIMES"}],
                },
            })
        return httpx.Response(404)

    client = ColabPublicAPIClient(transport=httpx.MockTransport(handler), keyring_factory=lambda: kr)
    with pytest.raises(ColabPublicAPIError) as exc_info:
        asyncio.run(client.create_runtime(requested_gpus=["L4"], strict_gpu="L4", quota_project="my-gcp-project"))
    assert post_count == 1
    if mode == "no_runtimes":
        assert exc_info.value.reason == "NO_RUNTIMES"
        assert "NO_RUNTIMES" in str(exc_info.value)


@pytest.mark.parametrize(
    ("http_status", "error_body", "expected_reason", "expected_auth"),
    [
        (400, {"error": {"code": 9, "status": "FAILED_PRECONDITION", "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "TOO_MANY_RUNTIMES"}]}}, "TOO_MANY_RUNTIMES", False),
        (400, {"error": {"code": 9, "status": "FAILED_PRECONDITION", "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "USAGE_LIMIT_EXCEEDED"}]}}, "USAGE_LIMIT_EXCEEDED", False),
        (429, {"error": {"code": 8, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded"}}, "RESOURCE_EXHAUSTED", False),
        (403, {"error": {"code": 7, "status": "PERMISSION_DENIED", "message": "Colab API has not been used in project my-gcp-project", "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "SERVICE_DISABLED"}]}}, "SERVICE_DISABLED", False),
        (403, {"error": {"code": 7, "status": "PERMISSION_DENIED", "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "USER_PROJECT_DENIED"}]}}, "USER_PROJECT_DENIED", False),
        (403, {"error": {"code": 7, "status": "PERMISSION_DENIED", "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "ACCESS_TOKEN_SCOPE_INSUFFICIENT"}]}}, "ACCESS_TOKEN_SCOPE_INSUFFICIENT", True),
        (401, {"error": {"code": 16, "status": "UNAUTHENTICATED", "message": "Invalid credentials"}}, "UNAUTHENTICATED", True),
    ],
)
def test_error_mapping(http_status: int, error_body: dict[str, Any], expected_reason: str, expected_auth: bool):
    kr = _FakeKeyring(_valid_creds())

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(http_status, json=error_body)

    client = ColabPublicAPIClient(transport=httpx.MockTransport(handler), keyring_factory=lambda: kr)
    with pytest.raises(ColabPublicAPIError) as exc_info:
        asyncio.run(client.list_runtime_specs("my-gcp-project"))
    assert exc_info.value.reason == expected_reason
    assert exc_info.value.auth_required is expected_auth


def test_missing_quota_project_and_missing_scope():
    kr_ok = _FakeKeyring(_valid_creds())
    client_ok = ColabPublicAPIClient(transport=httpx.MockTransport(lambda r: httpx.Response(200)), keyring_factory=lambda: kr_ok)
    with pytest.raises(ColabPublicAPIError) as exc1:
        asyncio.run(client_ok.list_runtime_specs(""))
    assert exc1.value.reason == "MISSING_QUOTA_PROJECT"

    kr_bad_scope = _FakeKeyring(_valid_creds(scopes=["openid"]))
    client_bad = ColabPublicAPIClient(transport=httpx.MockTransport(lambda r: httpx.Response(200)), keyring_factory=lambda: kr_bad_scope)
    with pytest.raises(ColabPublicAPIError) as exc2:
        asyncio.run(client_bad.list_runtime_specs("my-gcp-project"))
    assert exc2.value.reason == "MISSING_SCOPE"
    assert exc2.value.auth_required is True


def test_oauth_token_refresh_persists_without_leaking_secrets():
    kr = _FakeKeyring(_valid_creds(expires_in_seconds=-30, token="old-token"))
    seen_refresh = False

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal seen_refresh
        if str(req.url) == "https://oauth2.googleapis.com/token":
            seen_refresh = True
            return httpx.Response(200, json={
                "access_token": "brand-new-access-token",
                "expires_in": 3600,
            })
        assert req.headers["Authorization"] == "Bearer brand-new-access-token"
        return httpx.Response(200, json=_specs_payload(("VARIANT_GPU", "L4", "SHAPE_STANDARD", True)))

    client = ColabPublicAPIClient(transport=httpx.MockTransport(handler), keyring_factory=lambda: kr)
    specs = asyncio.run(client.list_runtime_specs("my-gcp-project"))
    assert seen_refresh is True
    assert len(specs) == 1
    saved = json.loads(kr.get_password(KEYRING_SERVICE_NAME, KEYRING_USERNAME) or "{}")
    assert saved["token"] == "brand-new-access-token"

    # Error path must not leak secrets
    kr_fail = _FakeKeyring(_valid_creds(expires_in_seconds=-30))
    def fail_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "invalid_grant", "error_description": "secret-refresh-token-99999"})
    client_fail = ColabPublicAPIClient(transport=httpx.MockTransport(fail_handler), keyring_factory=lambda: kr_fail)
    with pytest.raises(ColabPublicAPIError) as exc_info:
        asyncio.run(client_fail.list_runtime_specs("my-gcp-project"))
    assert exc_info.value.auth_required is True
    assert "secret-refresh-token-99999" not in str(exc_info.value)
    assert "secret-client-secret-abcde" not in str(exc_info.value)


def test_delete_runtime_statuses():
    kr = _FakeKeyring(_valid_creds())
    for code, expected in ((200, {"deleted": True, "already_gone": False}), (204, {"deleted": True, "already_gone": False}), (404, {"deleted": True, "already_gone": True})):
        client = ColabPublicAPIClient(transport=httpx.MockTransport(lambda r, c=code: httpx.Response(c)), keyring_factory=lambda: kr)
        res = asyncio.run(client.delete_runtime("runtimes/rt-1", quota_project="my-gcp-project"))
        assert res == expected

    client_err = ColabPublicAPIClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(500, json={"error": {"code": 500, "message": "boom"}})),
        keyring_factory=lambda: kr,
    )
    with pytest.raises(ColabPublicAPIError):
        asyncio.run(client_err.delete_runtime("runtimes/rt-1", quota_project="my-gcp-project"))


def test_sessions_json_helpers_schema_and_mode(tmp_path: Path):
    cfg = tmp_path / "sessions.json"
    rt1 = _make_runtime(name="runtimes/rt-1", token="tok-1", expires_in=3600)
    register_cli_session(cfg, "localcolab-aaaa", rt1)
    assert stat.S_IMODE(cfg.stat().st_mode) == 0o600

    # Simulate colab exec populating kernel_id/session_id
    raw = json.loads(cfg.read_text("utf-8"))
    assert set(raw["localcolab-aaaa"].keys()) == {
        "name", "token", "url", "endpoint", "token_expires_at",
        "variant", "accelerator", "machine_shape",
        "kernel_id", "session_id", "last_execution", "running",
    }
    assert raw["localcolab-aaaa"]["machine_shape"] == "HIGH_RAM"
    raw["localcolab-aaaa"]["kernel_id"] = "kern-99"
    raw["localcolab-aaaa"]["session_id"] = "sess-88"
    raw["other-session"] = {**raw["localcolab-aaaa"], "name": "other-session"}
    cfg.write_text(json.dumps(raw), encoding="utf-8")

    rt2 = _make_runtime(name="runtimes/rt-1", token="tok-refreshed", expires_in=7200)
    assert update_cli_session_proxy(cfg, "localcolab-aaaa", rt2) is True
    updated = read_cli_session(cfg, "localcolab-aaaa")
    assert updated is not None
    assert updated["token"] == "tok-refreshed"
    assert updated["kernel_id"] == "kern-99"
    assert updated["session_id"] == "sess-88"

    assert remove_cli_session(cfg, "localcolab-aaaa") is True
    assert read_cli_session(cfg, "localcolab-aaaa") is None
    assert read_cli_session(cfg, "other-session") is not None


class _FakePublicAPI:
    def __init__(self, *, runtime: PublicRuntime | None = None, create_exc: Exception | None = None, delete_res: dict[str, bool] | None = None, delete_exc: Exception | None = None) -> None:
        self.runtime = runtime or _make_runtime()
        self.create_exc = create_exc
        self.delete_res = delete_res or {"deleted": True, "already_gone": False}
        self.delete_exc = delete_exc
        self.create_calls: list[dict[str, Any]] = []
        self.get_calls: list[str] = []
        self.delete_calls: list[str] = []

    async def create_runtime(self, *, requested_gpus: list[str], strict_gpu: str | None, quota_project: str) -> PublicRuntime:
        self.create_calls.append({"requested_gpus": requested_gpus, "strict_gpu": strict_gpu, "quota_project": quota_project})
        if self.create_exc:
            raise self.create_exc
        return self.runtime

    async def get_runtime(self, runtime_name: str, *, quota_project: str) -> PublicRuntime:
        self.get_calls.append(runtime_name)
        return _make_runtime(name=runtime_name, token="refreshed-proxy-tok", expires_in=3600)

    async def delete_runtime(self, runtime_name: str, *, quota_project: str) -> dict[str, bool]:
        self.delete_calls.append(runtime_name)
        if self.delete_exc:
            raise self.delete_exc
        return self.delete_res


def _make_manager(tmp_path: Path, *, cli: _DummyCLI, public_api: _FakePublicAPI, use_public_api: bool, gpu: str = "L4", monkeypatch=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    if monkeypatch is not None:
        fake_settings = replace(app_config.settings, data_dir=tmp_path, cache_dir=tmp_path / "cache", home_dir=tmp_path / "home")
        monkeypatch.setattr(app_config, "settings", fake_settings)
        monkeypatch.setattr(agent_runner_mod, "settings", fake_settings)
        monkeypatch.setattr(sm_mod, "settings", fake_settings)
    store = StateStore(tmp_path / "state.json")
    store.update("auth", {"authenticated": True, "status": "authenticated", "cli_auth_major": 0})
    store.update("settings", {
        "use_colab_public_api": use_public_api,
        "gcp_quota_project": "my-gcp-project",
        "gpu_selection": gpu,
    })
    events = EventBus()
    history = HistoryStore(path=tmp_path / "history.json")
    auth = AuthManager(cli, store, events)  # type: ignore[arg-type]
    tunnel = _DummyTunnel()
    manager = SessionManager(cli, auth, tunnel, store, events, history=history, public_api=public_api)  # type: ignore[arg-type]
    return store, history, events, tunnel, manager


def test_session_manager_toggle_off_is_legacy_cli_identical(tmp_path: Path, monkeypatch):
    cli = _DummyCLI(tmp_path / "sessions.json")
    pub = _FakePublicAPI()
    store, _history, _events, tunnel, manager = _make_manager(tmp_path, cli=cli, public_api=pub, use_public_api=False, gpu="L4", monkeypatch=monkeypatch)

    async def scenario():
        await manager._start_workflow("org/repo", "model.gguf")
        await manager.stop()

    asyncio.run(scenario())
    assert len(pub.create_calls) == 0
    assert len(pub.delete_calls) == 0
    assert cli.calls[0][0] == "new"
    assert cli.calls[-1][0] == "stop"
    assert tunnel.started


def test_session_manager_public_api_full_lifecycle(tmp_path: Path, monkeypatch):
    cfg = tmp_path / "sessions.json"
    cli = _DummyCLI(cfg)
    pub = _FakePublicAPI(runtime=_make_runtime(name="runtimes/rt-l4-live", accelerator="L4"))
    store, history, _events, tunnel, manager = _make_manager(tmp_path, cli=cli, public_api=pub, use_public_api=True, gpu="L4", monkeypatch=monkeypatch)

    async def scenario():
        await manager._start_workflow("org/repo", "model.gguf")
        assert len(pub.create_calls) == 1
        assert pub.create_calls[0]["strict_gpu"] == "L4"
        assert store.get("session", "provision_mode") == "public_api"
        assert store.get("session", "public_api_runtime_name") == "runtimes/rt-l4-live"
        sname = store.get("session", "session_name")
        assert read_cli_session(cfg, sname) is not None
        assert not any(c[0] == "new" for c in cli.calls)
        assert any(c[0] == "exec" for c in cli.calls)
        assert tunnel.started == [sname]

        res = await manager.stop()
        assert res["stopped"] is True
        assert pub.delete_calls == ["runtimes/rt-l4-live"]
        assert not any(c[0] == "stop" for c in cli.calls)
        assert read_cli_session(cfg, sname) is None
        assert store.get("session", "provision_mode") is None
        assert store.get("session", "public_api_runtime_name") is None

    asyncio.run(scenario())


def test_session_manager_rollback_orphan_reporting_and_already_gone(tmp_path: Path, monkeypatch):
    # Case 1: DeleteRuntime fails during rollback -> orphan record preserved
    cfg1 = tmp_path / "sessions1.json"
    cli1 = _DummyCLI(cfg1, results=[CommandResult(1, "agent boom")])
    pub1 = _FakePublicAPI(delete_exc=ColabPublicAPIError("Delete failed (500)", http_status=500))
    store1, _h1, _e1, _t1, mgr1 = _make_manager(tmp_path / "m1", cli=cli1, public_api=pub1, use_public_api=True, monkeypatch=monkeypatch)
    asyncio.run(mgr1._start_workflow("org/repo", "model.gguf"))
    assert pub1.delete_calls == ["runtimes/rt-l4-1"]
    assert store1.get("session", "session_name") is not None
    assert store1.get("session", "public_api_runtime_name") == "runtimes/rt-l4-1"
    assert "may still be allocated" in store1.get("session", "message", default="")

    # Case 2: DeleteRuntime returns 404 already_gone -> session record cleared
    cfg2 = tmp_path / "sessions2.json"
    cli2 = _DummyCLI(cfg2, results=[CommandResult(1, "agent boom")])
    pub2 = _FakePublicAPI(delete_res={"deleted": True, "already_gone": True})
    store2, _h2, _e2, _t2, mgr2 = _make_manager(tmp_path / "m2", cli=cli2, public_api=pub2, use_public_api=True, monkeypatch=monkeypatch)
    asyncio.run(mgr2._start_workflow("org/repo", "model.gguf"))
    assert store2.get("session", "session_name") is None
    assert store2.get("session", "provision_mode") is None
    assert "released" in store2.get("session", "message", default="").lower()


def test_proactive_token_refresh_gate(tmp_path: Path):
    cfg = tmp_path / "sessions.json"
    cli = _DummyCLI(cfg)
    pub = _FakePublicAPI()
    store, _h, _e, _t, manager = _make_manager(tmp_path, cli=cli, public_api=pub, use_public_api=True)
    store.replace_session({
        "session_name": "localcolab-ref",
        "provision_mode": "public_api",
        "public_api_runtime_name": "runtimes/rt-ref",
    })

    # >10 min left -> skip refresh
    register_cli_session(cfg, "localcolab-ref", _make_runtime(name="runtimes/rt-ref", expires_in=1800, token="orig"))
    asyncio.run(manager._maybe_refresh_public_api_token("localcolab-ref"))
    assert pub.get_calls == []

    # <=10 min left -> refresh via get_runtime
    register_cli_session(cfg, "localcolab-ref", _make_runtime(name="runtimes/rt-ref", expires_in=300, token="expiring"))
    asyncio.run(manager._maybe_refresh_public_api_token("localcolab-ref"))
    assert pub.get_calls == ["runtimes/rt-ref"]
    updated = read_cli_session(cfg, "localcolab-ref")
    assert updated is not None and updated["token"] == "refreshed-proxy-tok"


def test_history_cleanup_uses_delete_runtime(tmp_path: Path):
    cfg = tmp_path / "sessions.json"
    cli = _DummyCLI(cfg)
    pub = _FakePublicAPI()
    store, history, _e, _t, manager = _make_manager(tmp_path, cli=cli, public_api=pub, use_public_api=True)
    entry = history.add({
        "repo_id": "org/repo",
        "filename": "model.gguf",
        "session_name": "localcolab-hist1",
        "final_status": "stale",
        "provision_mode": "public_api",
        "public_api_runtime_name": "runtimes/rt-hist1",
    })
    register_cli_session(cfg, "localcolab-hist1", _make_runtime(name="runtimes/rt-hist1"))

    ok, failed = asyncio.run(manager.stop_unfinished_history_sessions())
    assert ok is True and failed == []
    assert pub.delete_calls == ["runtimes/rt-hist1"]
    assert not any(c[0] == "stop" for c in cli.calls)

    # Also test terminate_and_delete
    entry2 = history.add({
        "repo_id": "org/repo",
        "filename": "model.gguf",
        "session_name": "localcolab-hist2",
        "final_status": "running",
        "provision_mode": "public_api",
        "public_api_runtime_name": "runtimes/rt-hist2",
    })
    res = asyncio.run(manager.terminate_and_delete(entry2["id"]))
    assert res["deleted"] is True and res["stopped_runtime"] is True
    assert pub.delete_calls[-1] == "runtimes/rt-hist2"


def test_settings_and_auth_status_endpoints(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    store = StateStore(tmp_path / "state.json")
    events = EventBus()
    cli = _DummyCLI(tmp_path / "sessions.json")
    auth = AuthManager(cli, store, events)  # type: ignore[arg-type]
    app.state.store = store
    app.state.events = events
    app.state.cli = cli
    app.state.auth = auth
    app.state.tunnel = _DummyTunnel()
    app.state.manager = SessionManager(cli, auth, app.state.tunnel, store, events)  # type: ignore[arg-type]
    app.state.admin_token = ""
    app.state.require_ui_auth = False
    app.state.admin_sessions = {}

    headers = {"X-LocalColab-Request": "1"}
    client = TestClient(app, base_url="http://127.0.0.1")
    st = client.get("/api/state")
    assert st.status_code == 200
    body = st.json()
    assert body["settings"]["use_colab_public_api"] is False
    assert body["settings"]["gcp_quota_project"] == ""
    assert "has_colaboratory_scope" in body["auth"]

    r_bad = client.patch("/api/settings", json={"gcp_quota_project": "INVALID_PROJ"}, headers=headers)
    assert r_bad.status_code == 400

    r_ok = client.patch("/api/settings", json={"use_colab_public_api": True, "gcp_quota_project": "my-colab-proj-1"}, headers=headers)
    assert r_ok.status_code == 200
    assert r_ok.json()["settings"]["use_colab_public_api"] is True
    assert r_ok.json()["settings"]["gcp_quota_project"] == "my-colab-proj-1"

    r_clear = client.patch("/api/settings", json={"gcp_quota_project": ""}, headers=headers)
    assert r_clear.status_code == 200
    assert r_clear.json()["settings"]["gcp_quota_project"] == ""
