from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.agent import runner
from app.colab.cli import CommandResult
from app.core.events import EventBus
from app.core.state import StateStore
from app.main import app
from app.services.session_manager import SessionError, SessionManager

GiB = 1024 ** 3


class _FakeCLI:
    def __init__(self, codes):
        self.codes = list(codes)
        self.gpus = []

    async def run(self, *args, **kwargs):
        if "--gpu" in args:
            self.gpus.append(args[args.index("--gpu") + 1])
        code = self.codes.pop(0) if self.codes else 1
        return CommandResult(code, "GPU unavailable" if code else "created")


def test_state_store_defaults_are_auto(tmp_path):
    store = StateStore(tmp_path / "state.json")
    assert store.get("settings", "gpu_selection") == "AUTO"
    assert store.get("settings", "context_size") == "AUTO"
    assert store.get("settings", "parallel_requests") == "AUTO"


def test_manual_gpu_selection_steps_down_explicit_chain(tmp_path):
    expected_chains = {
        "A100": ["A100", "L4", "T4"],
        "L4": ["L4", "T4"],
        "T4": ["T4"],
    }
    for chosen, expected_chain in expected_chains.items():
        store = StateStore(tmp_path / f"state-{chosen}.json")
        store.update("settings", {"gpu_selection": chosen})
        cli = _FakeCLI([1] * len(expected_chain))
        manager = SessionManager(cli, object(), object(), store, EventBus())
        with pytest.raises(SessionError):
            asyncio.run(manager._create_gpu_session())
        assert cli.gpus == expected_chain


def test_auto_gpu_never_includes_explicit_tiers_without_flag(tmp_path):
    store = StateStore(tmp_path / "state.json")
    store.update("settings", {
        "gpu_selection": "AUTO",
        "gpu_tier_attempts": "G4,H100",
        "gpu_tier_attempts_explicit": False,
    })
    cli = _FakeCLI([1, 1, 1])
    manager = SessionManager(cli, object(), object(), store, EventBus())
    with pytest.raises(SessionError):
        asyncio.run(manager._create_gpu_session())
    assert cli.gpus == ["A100", "L4", "T4"]


def test_script_builder_embeds_context_and_parallel(tmp_path, monkeypatch):
    fake_settings = SimpleNamespace(
        build_cache=tmp_path / "missing-cache.tar.gz",
        jobs_dir=tmp_path / "jobs",
    )
    monkeypatch.setattr(runner, "settings", fake_settings)
    script_path = runner.AgentScriptBuilder().build(
        "owner/model",
        "model-Q4_K_M.gguf",
        upload_build_to_drive=False,
        context_size="64k",
        parallel_requests="2",
    )
    content = script_path.read_text("utf-8")
    assert "64k" in content
    assert '"parallel_requests": "2"' in content or '\\"parallel_requests\\": \\"2\\"' in content

    ns: dict = {}
    exec(compile(content, str(script_path), "exec"), ns)
    assert ns["CONFIG"]["context_size"] == "64k"
    assert ns["CONFIG"]["parallel_requests"] == "2"


def test_choose_runtime_auto_and_manual_overrides(tmp_path):
    template_path = Path(__file__).resolve().parents[1] / "backend" / "app" / "agent" / "bootstrap_template.py"
    template = template_path.read_text("utf-8")
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"0" * 1024)

    def _load(config: dict):
        rendered = template.replace("__CONFIG_JSON__", repr(json.dumps(config)))
        ns: dict = {}
        exec(compile(rendered, str(template_path), "exec"), ns)
        return ns["choose_runtime"]

    auto_fn = _load({"context_size": "AUTO", "parallel_requests": "AUTO"})
    auto_parallel, auto_ctx, _ = auto_fn(model_file, 24.0, 22.0)
    # Non-GGUF tiny fixture falls back to conservative 32 KB/token estimate -> large context on 24 GB
    # Default Agent preset caps AUTO parallel at 2 slots (131072 per slot).
    assert auto_ctx == 262144
    assert auto_parallel == 2
    assert auto_ctx // auto_parallel == 131072

    # T4 (15 GB) with ~5.5 GB non-GGUF file: conservative q8_0 68 KB/token fallback
    # budget = 15.0 - 5.5 - 0.75 - 0.75 = 8.0 GiB -> ~123361 raw -> 98304 base + 4096 headroom = 102400 tokens x 1 slot
    t4_model = tmp_path / "model-9b.gguf"
    with t4_model.open("wb") as fh:
        fh.seek(int(5.5 * GiB) - 1)
        fh.write(b"\0")
    t4_parallel, t4_ctx, _ = auto_fn(t4_model, 15.0, 14.5)
    assert t4_parallel == 1
    assert t4_ctx == 102400
    assert t4_ctx // t4_parallel >= 32768

    # L4 (24 GB) with ~5.5 GB model: scales up vs T4; default Agent preset caps AUTO parallel at 2 slots
    l4_parallel, l4_ctx, _ = auto_fn(t4_model, 24.0, 22.0)
    assert l4_ctx == 262144
    assert l4_parallel == 2
    assert l4_ctx // l4_parallel == 131072

    # Manual 32k + AUTO parallel: must use parallel 1 so per-slot stays 32768
    manual_32k_auto_p = _load({"context_size": "32k", "parallel_requests": "AUTO"})
    p32, c32, _ = manual_32k_auto_p(t4_model, 24.0, 22.0)
    assert p32 == 1
    assert c32 == 32768

    manual_64k = _load({"context_size": "64k", "parallel_requests": "1"})
    p, c, _ = manual_64k(model_file, 24.0, 22.0)
    assert p == 1
    assert c == 65536

    manual_500k = _load({"context_size": "500k", "parallel_requests": "2"})
    p, c, _ = manual_500k(model_file, 24.0, 22.0)
    assert p == 2
    assert c == 500000

    manual_p4 = _load({"context_size": "AUTO", "parallel_requests": "4"})
    p, c, _ = manual_p4(model_file, 15.0, 1.0)
    assert p == 4
    assert c == 262144


def test_patch_settings_validates_runtime_options(tmp_path):
    app.state.store = StateStore(tmp_path / "state.json")
    app.state.events = EventBus()
    app.state.admin_token = ""
    app.state.require_ui_auth = False

    client = TestClient(app, base_url="http://127.0.0.1:8765")
    ok = client.patch(
        "/api/settings",
        headers={"X-LocalColab-Request": "1"},
        json={"gpu_selection": "L4", "context_size": "128k", "parallel_requests": "2"},
    )
    assert ok.status_code == 200
    saved = ok.json()["settings"]
    assert saved["gpu_selection"] == "L4"
    assert saved["context_size"] == "128k"
    assert saved["parallel_requests"] == "2"

    ok_a100 = client.patch(
        "/api/settings",
        headers={"X-LocalColab-Request": "1"},
        json={"gpu_selection": "A100"},
    )
    assert ok_a100.status_code == 200
    assert ok_a100.json()["settings"]["gpu_selection"] == "A100"

    for bad in (
        {"gpu_selection": "H100"},
        {"context_size": "999k"},
        {"parallel_requests": "8"},
    ):
        resp = client.patch(
            "/api/settings",
            headers={"X-LocalColab-Request": "1"},
            json=bad,
        )
        assert resp.status_code == 422
