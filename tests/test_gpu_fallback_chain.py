from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

import app.agent.runner as agent_runner_mod
import app.config as app_config
import app.services.session_manager as sm_mod
from app.colab.auth import AuthManager
from app.colab.cli import CommandResult
from app.colab.public_api import ColabPublicAPIError, PublicRuntime
from app.core.events import EventBus
from app.core.history import HistoryStore
from app.core.state import StateStore
from app.services.build_manager import PINNED_RELEASES
from app.services.recommendations import check_model_fits_tier, resolve_gpu_chain
from app.services.session_manager import (
    SessionError,
    SessionManager,
    classify_legacy_allocation_error,
)

GiB = 1024 ** 3


def _make_runtime(accelerator: str, name: str | None = None) -> PublicRuntime:
    rt_name = name or f"runtimes/rt-{accelerator.lower()}-1"
    return PublicRuntime(
        name=rt_name,
        endpoint=f"gpu-{accelerator.lower()}-s-1",
        url=f"https://8080-gpu-{accelerator.lower()}-s-1.prod.colab.dev",
        token=f"proxy-secret-{accelerator.lower()}",
        token_expires_at=datetime.now(timezone.utc) + timedelta(seconds=3600),
        accelerator=accelerator,
        shape="SHAPE_HIGHMEM",
        variant="GPU",
    )


class _DummyCLI:
    def __init__(
        self,
        config_path: Path,
        new_responses: list[CommandResult] | None = None,
        exec_code: int = 0,
    ) -> None:
        self.binary = "colab-mock"
        self.config_path = config_path
        self._new_responses = list(new_responses or [])
        self._exec_code = exec_code
        self.calls: list[tuple[str, ...]] = []
        self.new_gpus: list[str] = []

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
        if args and args[0] == "new":
            if "--gpu" in args:
                self.new_gpus.append(args[args.index("--gpu") + 1])
            if self._new_responses:
                return self._new_responses.pop(0)
            return CommandResult(0, "created")
        if args and args[0] == "exec":
            return CommandResult(self._exec_code, "ok" if self._exec_code == 0 else "exec fail")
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


class _ChainPublicAPI:
    def __init__(
        self,
        *,
        specs: list[dict[str, Any]] | None = None,
        outcomes: dict[str, PublicRuntime | Exception] | None = None,
        list_specs_exc: Exception | None = None,
    ) -> None:
        self.specs = specs if specs is not None else [
            {"variant": "VARIANT_GPU", "accelerator": t, "shape": "SHAPE_HIGHMEM", "eligible": True}
            for t in ("A100", "L4", "T4")
        ]
        self.outcomes = outcomes or {}
        self.list_specs_exc = list_specs_exc
        self.list_specs_calls = 0
        self.create_calls: list[dict[str, Any]] = []
        self.delete_calls: list[str] = []

    async def list_runtime_specs(self, quota_project: str) -> list[dict[str, Any]]:
        self.list_specs_calls += 1
        if self.list_specs_exc is not None:
            raise self.list_specs_exc
        return list(self.specs)

    async def create_runtime(
        self,
        *,
        requested_gpus: list[str],
        strict_gpu: str | None,
        quota_project: str,
        specs: list[dict[str, Any]] | None = None,
    ) -> PublicRuntime:
        tier = str(strict_gpu or requested_gpus[0]).upper()
        self.create_calls.append({
            "tier": tier,
            "requested_gpus": list(requested_gpus),
            "strict_gpu": strict_gpu,
            "reused_specs": specs is not None,
        })
        if specs is not None:
            eligible = {s["accelerator"] for s in specs if s.get("eligible") is not False}
            if tier not in eligible:
                raise ColabPublicAPIError(
                    f"Account not eligible for {tier}.",
                    reason="INELIGIBLE_GPU",
                )
        outcome = self.outcomes.get(tier)
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, PublicRuntime):
            return outcome
        return _make_runtime(tier)

    async def delete_runtime(self, runtime_name: str, *, quota_project: str) -> dict[str, bool]:
        self.delete_calls.append(runtime_name)
        return {"deleted": True, "already_gone": False}


def _make_manager(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    gpu_selection: str = "AUTO",
    use_public_api: bool = False,
    cli: _DummyCLI | None = None,
    public_api: _ChainPublicAPI | None = None,
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    fake_settings = replace(
        app_config.settings,
        data_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        home_dir=tmp_path / "home",
    )
    monkeypatch.setattr(app_config, "settings", fake_settings)
    monkeypatch.setattr(agent_runner_mod, "settings", fake_settings)
    monkeypatch.setattr(sm_mod, "settings", fake_settings)
    store = StateStore(tmp_path / "state.json")
    store.update("auth", {"authenticated": True, "status": "authenticated", "cli_auth_major": 0})
    store.update("settings", {
        "gpu_selection": gpu_selection,
        "use_colab_public_api": use_public_api,
        "gcp_quota_project": "my-gcp-project",
    })
    events = EventBus()
    history = HistoryStore(path=tmp_path / "history.json")
    mock_cli = cli or _DummyCLI(tmp_path / "sessions.json")
    mock_pub = public_api or _ChainPublicAPI()
    auth = AuthManager(mock_cli, store, events)  # type: ignore[arg-type]
    tunnel = _DummyTunnel()
    manager = SessionManager(
        mock_cli, auth, tunnel, store, events,  # type: ignore[arg-type]
        history=history,
        public_api=mock_pub,  # type: ignore[arg-type]
    )
    return store, history, events, mock_cli, mock_pub, manager


def test_resolve_gpu_chain_ordering():
    assert resolve_gpu_chain("AUTO") == ["A100", "L4", "T4"]
    assert resolve_gpu_chain("A100") == ["A100", "L4", "T4"]
    assert resolve_gpu_chain("L4") == ["L4", "T4"]
    assert resolve_gpu_chain("T4") == ["T4"]
    assert resolve_gpu_chain("auto") == ["A100", "L4", "T4"]


@pytest.mark.parametrize("target_tier", ["A100", "L4", "T4"])
def test_public_api_auto_chain_success_at_each_tier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target_tier: str
):
    order = ["A100", "L4", "T4"]
    outcomes: dict[str, PublicRuntime | Exception] = {}
    for tier in order:
        if tier == target_tier:
            outcomes[tier] = _make_runtime(tier)
            break
        outcomes[tier] = ColabPublicAPIError(f"No {tier} capacity", reason="NO_RUNTIMES")

    pub = _ChainPublicAPI(outcomes=outcomes)
    store, history, events, cli, _, manager = _make_manager(
        tmp_path, monkeypatch, gpu_selection="AUTO", use_public_api=True, public_api=pub
    )
    asyncio.run(manager._start_workflow("org/repo", "small-model.gguf", model_size_bytes=2 * GiB))

    expected_calls = order[: order.index(target_tier) + 1]
    assert [c["tier"] for c in pub.create_calls] == expected_calls
    assert all(c["reused_specs"] is True for c in pub.create_calls)
    assert pub.list_specs_calls == 1
    assert not any(c[0] == "new" for c in cli.calls)

    # Verify session state & downgrade flag
    assert store.get("session", "gpu") == target_tier
    assert store.get("session", "gpu_chain") == ["A100", "L4", "T4"]
    assert store.get("session", "gpu_downgraded") is (target_tier != "A100")
    summary = store.get("session", "gpu_fallback_summary")
    assert target_tier in summary
    assert "A100 → L4 → T4" in summary

    # Verify history records requested chain, attempts, and final GPU obtained
    hist_entry = history.list_entries()[0]
    assert hist_entry["gpu_selection"] == "AUTO"
    assert hist_entry["gpu_allocated"] == target_tier
    assert hist_entry["gpu_chain"] == ["A100", "L4", "T4"]
    assert hist_entry["gpu_downgraded"] is (target_tier != "A100")
    assert len(hist_entry["gpu_attempts"]) == len(expected_calls)
    assert hist_entry["gpu_attempts"][-1]["status"] == "allocated"
    assert hist_entry["gpu_attempts"][-1]["tier"] == target_tier

    # Verify pinned b13514 build embedded in generated bootstrap matches obtained GPU
    bootstrap_path = tmp_path / "jobs" / "bootstrap.py"
    ns: dict[str, Any] = {}
    exec(compile(bootstrap_path.read_text("utf-8"), str(bootstrap_path), "exec"), ns)
    assert ns["CONFIG"]["pinned_release"]["arch"] == PINNED_RELEASES[target_tier]["arch"]
    assert ns["CONFIG"]["pinned_release"]["sha256"] == PINNED_RELEASES[target_tier]["sha256"]

    # Verify logs announced chain and downgrade clearly
    logs = [e["message"] for e in events.history if e.get("type") == "log"]
    assert any("A100 → L4 → T4" in m for m in logs)
    if target_tier != "A100":
        assert any(
            e.get("type") == "log" and e.get("level") == "warning" and "stepped down" in e.get("message", "")
            for e in events.history
        )


@pytest.mark.parametrize("target_tier", ["A100", "L4", "T4"])
def test_legacy_cli_auto_chain_success_at_each_tier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target_tier: str
):
    order = ["A100", "L4", "T4"]
    responses: list[CommandResult] = []
    for tier in order:
        if tier == target_tier:
            responses.append(CommandResult(0, f"created {tier}"))
            break
        responses.append(CommandResult(1, "HTTP 503 Service Unavailable: capacity exhausted"))

    cli = _DummyCLI(tmp_path / "sessions.json", new_responses=responses)
    store, history, events, _, pub, manager = _make_manager(
        tmp_path, monkeypatch, gpu_selection="AUTO", use_public_api=False, cli=cli
    )
    asyncio.run(manager._start_workflow("org/repo", "small-model.gguf", model_size_bytes=2 * GiB))

    expected_calls = order[: order.index(target_tier) + 1]
    assert cli.new_gpus == expected_calls
    assert len(pub.create_calls) == 0
    assert store.get("session", "gpu") == target_tier
    assert store.get("session", "gpu_downgraded") is (target_tier != "A100")

    hist_entry = history.list_entries()[0]
    assert hist_entry["gpu_allocated"] == target_tier
    assert hist_entry["gpu_chain"] == ["A100", "L4", "T4"]
    assert len(hist_entry["gpu_attempts"]) == len(expected_calls)
    for prev in hist_entry["gpu_attempts"][:-1]:
        assert prev["status"] == "capacity"
        assert prev["reason"] == "LEGACY_503_CAPACITY"

    bootstrap_path = tmp_path / "jobs" / "bootstrap.py"
    ns: dict[str, Any] = {}
    exec(compile(bootstrap_path.read_text("utf-8"), str(bootstrap_path), "exec"), ns)
    assert ns["CONFIG"]["pinned_release"]["arch"] == PINNED_RELEASES[target_tier]["arch"]


@pytest.mark.parametrize(
    ("selection", "expected_chain"),
    [
        ("A100", ["A100", "L4", "T4"]),
        ("L4", ["L4", "T4"]),
        ("T4", ["T4"]),
    ],
)
def test_explicit_gpu_step_down_and_t4_failure_ends_chain_both_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selection: str, expected_chain: list[str]
):
    # Public API: all tiers refuse capacity -> ends at T4, 1 request per tier, no loop back up
    pub = _ChainPublicAPI(
        outcomes={t: ColabPublicAPIError(f"No {t}", reason="NO_RUNTIMES") for t in ("A100", "L4", "T4")}
    )
    store_api, hist_api, _, _, _, mgr_api = _make_manager(
        tmp_path / f"api-{selection}",
        monkeypatch,
        gpu_selection=selection,
        use_public_api=True,
        public_api=pub,
    )
    asyncio.run(mgr_api._start_workflow("org/repo", "small.gguf", model_size_bytes=2 * GiB))
    assert [c["tier"] for c in pub.create_calls] == expected_chain
    assert store_api.get("session", "status") == "error"
    assert store_api.get("session", "gpu_chain") == expected_chain
    assert len(hist_api.list_entries()[0]["gpu_attempts"]) == len(expected_chain)
    assert all(a["status"] == "capacity" for a in hist_api.list_entries()[0]["gpu_attempts"])

    # Legacy CLI: all tiers refuse with 503 capacity -> ends at T4, 1 `colab new` per tier
    cli = _DummyCLI(
        tmp_path / f"cli-{selection}" / "sessions.json",
        new_responses=[CommandResult(1, "503 Service Unavailable") for _ in expected_chain],
    )
    store_cli, hist_cli, _, _, _, mgr_cli = _make_manager(
        tmp_path / f"cli-{selection}",
        monkeypatch,
        gpu_selection=selection,
        use_public_api=False,
        cli=cli,
    )
    asyncio.run(mgr_cli._start_workflow("org/repo", "small.gguf", model_size_bytes=2 * GiB))
    assert cli.new_gpus == expected_chain
    assert store_cli.get("session", "status") == "error"
    assert store_cli.get("session", "gpu_chain") == expected_chain
    assert len(hist_cli.list_entries()[0]["gpu_attempts"]) == len(expected_chain)


@pytest.mark.parametrize(
    "reason",
    [
        "TOO_MANY_RUNTIMES",
        "USAGE_LIMIT_EXCEEDED",
        "PERMISSION_DENIED",
        "UNAUTHENTICATED",
        "SERVICE_DISABLED",
        "ALLOCATION_TIMEOUT",
    ],
)
def test_public_api_auth_quota_permission_stop_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: str
):
    pub = _ChainPublicAPI(
        outcomes={
            "A100": ColabPublicAPIError(f"Fatal error ({reason})", reason=reason),
            "L4": _make_runtime("L4"),
        }
    )
    store, _, events, _, _, manager = _make_manager(
        tmp_path / reason, monkeypatch, gpu_selection="AUTO", use_public_api=True, public_api=pub
    )
    with pytest.raises(SessionError, match=reason):
        asyncio.run(manager._create_gpu_session(model_size_bytes=2 * GiB))
    assert [c["tier"] for c in pub.create_calls] == ["A100"]
    attempts = store.get("session", "gpu_attempts")
    assert len(attempts) == 1
    assert attempts[0]["status"] == "stopped"
    assert attempts[0]["reason"] == reason
    assert any("Stopping GPU allocation" in e.get("message", "") for e in events.history if e.get("type") == "log")


@pytest.mark.parametrize(
    ("returncode", "output", "expected_reason"),
    [
        (1, "401 Unauthorized: token expired", "UNAUTHENTICATED"),
        (1, "403 PERMISSION_DENIED on quota project", "PERMISSION_DENIED"),
        (1, "TOO_MANY_RUNTIMES: too many active sessions", "TOO_MANY_RUNTIMES"),
        (1, "USAGE_LIMIT_EXCEEDED: compute unit limit reached", "USAGE_LIMIT_EXCEEDED"),
        (1, "429 RESOURCE_EXHAUSTED: rate limit", "RESOURCE_EXHAUSTED"),
        (124, "Command timed out.", "ALLOCATION_TIMEOUT"),
    ],
)
def test_legacy_cli_auth_quota_permission_stop_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncode: int, output: str, expected_reason: str
):
    cat, reason, _ = classify_legacy_allocation_error(returncode, output)
    assert cat == "stopped"
    assert reason == expected_reason

    cli = _DummyCLI(
        tmp_path / expected_reason / "sessions.json",
        new_responses=[CommandResult(returncode, output), CommandResult(0, "should not run")],
    )
    store, _, _, _, _, manager = _make_manager(
        tmp_path / expected_reason, monkeypatch, gpu_selection="AUTO", use_public_api=False, cli=cli
    )
    with pytest.raises(SessionError):
        asyncio.run(manager._create_gpu_session(model_size_bytes=2 * GiB))
    assert cli.new_gpus == ["A100"]
    attempts = store.get("session", "gpu_attempts")
    assert len(attempts) == 1
    assert attempts[0]["status"] == "stopped"
    assert attempts[0]["reason"] == expected_reason


def test_public_api_ineligible_gpu_auto_skips_vs_explicit_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    only_l4_t4 = [
        {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_HIGHMEM", "eligible": True},
        {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD", "eligible": True},
    ]

    # AUTO skips ineligible A100 and allocates L4
    pub_auto = _ChainPublicAPI(specs=only_l4_t4, outcomes={"L4": _make_runtime("L4")})
    store_auto, _, _, _, _, mgr_auto = _make_manager(
        tmp_path / "auto", monkeypatch, gpu_selection="AUTO", use_public_api=True, public_api=pub_auto
    )
    _, gpu = asyncio.run(mgr_auto._create_gpu_session(model_size_bytes=2 * GiB))
    assert gpu == "L4"
    assert store_auto.get("session", "gpu_downgraded") is True
    assert store_auto.get("session", "gpu_attempts")[0]["status"] == "ineligible"

    # Explicit A100 stops immediately with INELIGIBLE_GPU
    pub_exp = _ChainPublicAPI(specs=only_l4_t4, outcomes={"L4": _make_runtime("L4")})
    store_exp, _, _, _, _, mgr_exp = _make_manager(
        tmp_path / "explicit", monkeypatch, gpu_selection="A100", use_public_api=True, public_api=pub_exp
    )
    with pytest.raises(SessionError, match="not eligible"):
        asyncio.run(mgr_exp._create_gpu_session(model_size_bytes=2 * GiB))
    assert store_exp.get("session", "gpu_attempts")[0]["status"] == "stopped"
    assert store_exp.get("session", "gpu_attempts")[0]["reason"] == "INELIGIBLE_GPU"


def test_model_fit_check_includes_mmproj_and_skips_too_small_tiers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Case 1: Model alone (12.0 GiB) would fit T4 (~14.27 GiB req < 15),
    #         but adding 1.0 GiB mmproj pushes it over T4 VRAM (~15.27 GiB > 15)!
    assert check_model_fits_tier("T4", 12 * GiB, None)["fits"] is True
    fit_with_mm = check_model_fits_tier("T4", 12 * GiB, 1 * GiB)
    assert fit_with_mm["fits"] is False
    assert "mmproj" in fit_with_mm["reason"]
    assert check_model_fits_tier("L4", 12 * GiB, 1 * GiB)["fits"] is True

    # Verify both paths skip T4 without issuing an allocation request for T4
    pub = _ChainPublicAPI(
        outcomes={
            "A100": ColabPublicAPIError("no A100", reason="NO_RUNTIMES"),
            "L4": ColabPublicAPIError("no L4", reason="NO_RUNTIMES"),
        }
    )
    store_api, _, events_api, _, _, mgr_api = _make_manager(
        tmp_path / "mm-api", monkeypatch, gpu_selection="AUTO", use_public_api=True, public_api=pub
    )
    with pytest.raises(SessionError, match="skipped"):
        asyncio.run(mgr_api._create_gpu_session(model_size_bytes=12 * GiB, mmproj_size_bytes=1 * GiB))
    assert [c["tier"] for c in pub.create_calls] == ["A100", "L4"]
    assert store_api.get("session", "gpu_attempts")[-1] == {
        "tier": "T4",
        "status": "skipped_fit",
        "reason": "MODEL_TOO_BIG",
        "message": fit_with_mm["reason"],
    }
    assert any("Skipping T4" in e.get("message", "") and "mmproj" in e.get("message", "") for e in events_api.history if e.get("type") == "log")

    # Legacy CLI skips L4 and T4 when model fits A100 only (23 GiB)
    cli = _DummyCLI(
        tmp_path / "big-cli" / "sessions.json",
        new_responses=[CommandResult(1, "503 Service Unavailable")],
    )
    store_cli, _, _, _, _, mgr_cli = _make_manager(
        tmp_path / "big-cli", monkeypatch, gpu_selection="AUTO", use_public_api=False, cli=cli
    )
    with pytest.raises(SessionError):
        asyncio.run(mgr_cli._create_gpu_session(model_size_bytes=23 * GiB))
    assert cli.new_gpus == ["A100"]
    statuses = [(a["tier"], a["status"]) for a in store_cli.get("session", "gpu_attempts")]
    assert statuses == [("A100", "capacity"), ("L4", "skipped_fit"), ("T4", "skipped_fit")]


def test_model_too_big_for_all_tiers_fails_before_any_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Explicit L4 chain (L4 -> T4) with 25 GiB model -> 0 allocation calls
    pub = _ChainPublicAPI()
    cli = _DummyCLI(tmp_path / "none-cli" / "sessions.json")
    store_api, hist_api, _, _, _, mgr_api = _make_manager(
        tmp_path / "none-api", monkeypatch, gpu_selection="L4", use_public_api=True, public_api=pub
    )
    asyncio.run(mgr_api._start_workflow("org/huge", "huge-25g.gguf", model_size_bytes=25 * GiB))
    assert pub.list_specs_calls == 0
    assert pub.create_calls == []
    assert store_api.get("session", "status") == "error"
    assert "does not fit any GPU tier" in store_api.get("session", "error")
    hist = hist_api.list_entries()[0]
    assert hist["final_status"] == "error"
    assert [(a["tier"], a["status"]) for a in hist["gpu_attempts"]] == [
        ("L4", "skipped_fit"),
        ("T4", "skipped_fit"),
    ]

    # AUTO chain (A100 -> L4 -> T4) with 42 GiB model -> 0 `colab new` calls
    store_cli, _, _, _, _, mgr_cli = _make_manager(
        tmp_path / "none-cli", monkeypatch, gpu_selection="AUTO", use_public_api=False, cli=cli
    )
    asyncio.run(mgr_cli._start_workflow("org/colossal", "colossal-42g.gguf", model_size_bytes=42 * GiB))
    assert cli.new_gpus == []
    assert store_cli.get("session", "status") == "error"
    assert [(a["tier"], a["status"]) for a in store_cli.get("session", "gpu_attempts")] == [
        ("A100", "skipped_fit"),
        ("L4", "skipped_fit"),
        ("T4", "skipped_fit"),
    ]


def test_history_redacts_secrets_in_gpu_fallback_fields(tmp_path: Path):
    store = HistoryStore(path=tmp_path / "history.json")
    entry = store.add({
        "repo_id": "org/repo",
        "filename": "model.gguf",
        "gpu_selection": "AUTO",
        "gpu_chain": ["a100", "l4", "t4"],
        "gpu_attempts": [
            {
                "tier": "A100",
                "status": "stopped",
                "reason": "UNAUTHENTICATED",
                "message": "Authorization: Bearer ya29.super-secret-token-value",
            }
        ],
        "gpu_downgraded": False,
        "gpu_fallback_summary": "access_token=secret-value-12345",
    })
    assert entry["gpu_chain"] == ["A100", "L4", "T4"]
    assert "ya29.super-secret-token-value" not in entry["gpu_attempts"][0]["message"]
    assert "secret-value-12345" not in entry["gpu_fallback_summary"]


def test_sizing_recomputes_context_and_tuning_for_obtained_gpu(tmp_path: Path):
    template_path = Path(__file__).resolve().parents[1] / "backend" / "app" / "agent" / "bootstrap_template.py"
    rendered = template_path.read_text("utf-8").replace(
        "__CONFIG_JSON__",
        repr(json.dumps({"context_size": "AUTO", "parallel_requests": "AUTO", "usage_preset": "agent"})),
    )
    ns: dict[str, Any] = {}
    exec(compile(rendered, str(template_path), "exec"), ns)

    model_file = tmp_path / "model-10g.gguf"
    with model_file.open("wb") as fh:
        fh.seek(int(10.0 * GiB) - 1)
        fh.write(b"\0")

    t4 = ns["choose_runtime_details"](model_file, 15.0, 14.5)
    l4 = ns["choose_runtime_details"](model_file, 24.0, 23.0)
    a100 = ns["choose_runtime_details"](model_file, 40.0, 39.0)
    assert t4["context"] < l4["context"] < a100["context"]
    assert ns["select_server_tuning"]("Tesla T4", 15.0)["batch_size"] == ns["T4_BATCH_SIZE"]
    assert ns["select_server_tuning"]("NVIDIA L4", 24.0)["batch_size"] == ns["L4_BATCH_SIZE"]
    assert ns["select_server_tuning"]("NVIDIA A100-SXM4-40GB", 40.0)["batch_size"] == ns["L4_BATCH_SIZE"]
