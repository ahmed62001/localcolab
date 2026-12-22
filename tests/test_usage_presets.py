from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

import app.api.openai as openai_module
from app.agent import runner
from app.core.events import EventBus
from app.core.presets import apply_preset_settings
from app.core.state import StateStore
from app.main import app


def test_default_preset_is_agent_with_prompt_caching_on(tmp_path):
    store = StateStore(tmp_path / "state.json")
    assert store.get("settings", "usage_preset") == "agent"
    assert store.get("settings", "prompt_caching") is True
    assert store.get("settings", "context_size") == "AUTO"
    assert store.get("settings", "parallel_requests") == "AUTO"


def test_apply_preset_and_manual_customization_persist(tmp_path):
    state_file = tmp_path / "state.json"
    app.state.store = StateStore(state_file)
    app.state.events = EventBus()
    app.state.admin_token = ""
    app.state.require_ui_auth = False
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    headers = {"X-LocalColab-Request": "1"}

    # Switch to Chat preset: sets underlying options visibly and persists
    r_chat = client.patch("/api/settings", headers=headers, json={"usage_preset": "chat"})
    assert r_chat.status_code == 200
    s_chat = r_chat.json()["settings"]
    assert s_chat["usage_preset"] == "chat"
    assert s_chat["context_size"] == "AUTO"
    assert s_chat["parallel_requests"] == "4"
    assert s_chat["prompt_caching"] is True

    # Reload from disk to verify persistence across restarts
    reloaded = StateStore(state_file)
    assert reloaded.get("settings", "usage_preset") == "chat"
    assert reloaded.get("settings", "parallel_requests") == "4"

    # Changing gpu_selection alone does not customize the preset
    r_gpu = client.patch("/api/settings", headers=headers, json={"gpu_selection": "L4"})
    assert r_gpu.status_code == 200
    assert r_gpu.json()["settings"]["usage_preset"] == "chat"

    # Manual edit to a managed key marks preset as customized
    r_manual = client.patch("/api/settings", headers=headers, json={"context_size": "64k"})
    assert r_manual.status_code == 200
    assert r_manual.json()["settings"]["usage_preset"] == "custom"
    assert r_manual.json()["settings"]["context_size"] == "64k"
    assert StateStore(state_file).get("settings", "usage_preset") == "custom"

    # Switching back to Agent restores Agent values
    r_agent = client.patch("/api/settings", headers=headers, json={"usage_preset": "agent"})
    assert r_agent.status_code == 200
    s_agent = r_agent.json()["settings"]
    assert s_agent["usage_preset"] == "agent"
    assert s_agent["context_size"] == "AUTO"
    assert s_agent["parallel_requests"] == "AUTO"
    assert s_agent["prompt_caching"] is True

    # Toggling prompt_caching off marks custom
    r_cache = client.patch("/api/settings", headers=headers, json={"prompt_caching": False})
    assert r_cache.status_code == 200
    assert r_cache.json()["settings"]["usage_preset"] == "custom"
    assert r_cache.json()["settings"]["prompt_caching"] is False


def test_apply_preset_settings_conflicting_override_marks_custom():
    out = apply_preset_settings(
        {"usage_preset": "agent", "context_size": "AUTO", "parallel_requests": "AUTO", "prompt_caching": True},
        {"usage_preset": "chat", "parallel_requests": "2"},
    )
    assert out["usage_preset"] == "custom"
    assert out["context_size"] == "AUTO"
    assert out["parallel_requests"] == "2"
    assert out["prompt_caching"] is True


def test_script_builder_and_bootstrap_honor_prompt_caching_flag(tmp_path, monkeypatch):
    fake_settings = SimpleNamespace(
        build_cache=tmp_path / "missing-cache.tar.gz",
        jobs_dir=tmp_path / "jobs",
    )
    monkeypatch.setattr(runner, "settings", fake_settings)

    # prompt_caching=False
    script_off = runner.AgentScriptBuilder().build(
        "owner/model", "model-Q4_K_M.gguf", False, prompt_caching=False,
    )
    ns_off: dict = {}
    exec(compile(script_off.read_text("utf-8"), str(script_off), "exec"), ns_off)
    assert ns_off["CONFIG"]["prompt_caching"] is False
    tuning_off = ns_off["select_server_tuning"]("Tesla T4", 15.0)
    assert tuning_off["cache_prompt"] is False
    cmd_off = ns_off["build_llama_server_command"](
        Path("/usr/bin/llama-server"), tmp_path / "m.gguf", 65536, 1, "m", tuning_off,
    )
    assert "--no-cache-prompt" in cmd_off
    assert "--cache-prompt" not in cmd_off

    # prompt_caching=True
    script_on = runner.AgentScriptBuilder().build(
        "owner/model", "model-Q4_K_M.gguf", False, prompt_caching=True,
    )
    ns_on: dict = {}
    exec(compile(script_on.read_text("utf-8"), str(script_on), "exec"), ns_on)
    tuning_on = ns_on["select_server_tuning"]("Tesla T4", 15.0)
    assert tuning_on["cache_prompt"] is True
    cmd_on = ns_on["build_llama_server_command"](
        Path("/usr/bin/llama-server"), tmp_path / "m.gguf", 65536, 1, "m", tuning_on,
    )
    assert "--cache-prompt" in cmd_on
    assert "--no-cache-prompt" not in cmd_on


def test_openai_prepare_upstream_payload_respects_prompt_caching_setting():
    payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    out_on = json.loads(openai_module._prepare_upstream_payload(payload, False, cache_prompt=True))
    assert out_on["cache_prompt"] is True
    out_off = json.loads(openai_module._prepare_upstream_payload(payload, False, cache_prompt=False))
    assert out_off["cache_prompt"] is False
    # Explicit caller override still wins
    out_override = json.loads(
        openai_module._prepare_upstream_payload({**payload, "cache_prompt": True}, False, cache_prompt=False)
    )
    assert out_override["cache_prompt"] is True
