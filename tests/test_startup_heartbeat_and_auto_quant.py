from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from app.core.events import EventBus
from app.core.state import StateStore

GiB = 1024 ** 3
TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "backend" / "app" / "agent" / "bootstrap_template.py"


def _load_bootstrap(config: dict | None = None) -> dict:
    cfg = config or {
        "repo_id": "owner/DeepSeek-V4-Pro-Qwen3.5-9B",
        "filename": "__auto__",
        "context_size": "AUTO",
        "parallel_requests": "AUTO",
    }
    rendered = TEMPLATE_PATH.read_text("utf-8").replace("__CONFIG_JSON__", repr(json.dumps(cfg)))
    ns: dict = {}
    exec(compile(rendered, str(TEMPLATE_PATH), "exec"), ns)
    return ns


def test_server_health_wait_emits_heartbeat_at_least_every_10s_with_last_log_line(tmp_path, monkeypatch):
    ns = _load_bootstrap()
    server_log = tmp_path / "llama-server.log"
    ns["SERVER_LOG"] = server_log

    # Heartbeat default must be <= 10s
    assert ns["SERVER_HEALTH_HEARTBEAT_INTERVAL"] <= 10.0

    clock = {"t": 1000.0}
    events: list[tuple[float, dict]] = []
    ns["emit"] = lambda phase, message, progress=None, step_progress=None: events.append(
        (clock["t"], {"phase": phase, "message": message, "progress": progress})
    )

    class _FakeProc:
        pid = 4242

        def poll(self):
            return None

        def terminate(self):
            pass

    def _fake_popen(cmd, stdout=None, **kwargs):
        stdout.write(b"llama_model_load: loading tensors...\n")
        stdout.flush()
        stdout.close()
        return _FakeProc()

    class _FakeResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    polls = {"n": 0}

    def _fake_urlopen(url, timeout=2):
        polls["n"] += 1
        # Simulate server loading for 34s (17 polls * 2s) before becoming healthy
        if polls["n"] == 6:
            with server_log.open("ab") as fh:
                fh.write(b"llama_kv_cache_init: allocating 262144 tokens on CUDA0\n")
        if polls["n"] == 12:
            with server_log.open("ab") as fh:
                fh.write(b"srv  load_model: warming up the model\n")
        if polls["n"] < 18:
            raise ConnectionRefusedError("still starting")
        return _FakeResp()

    def _fake_sleep(seconds):
        clock["t"] += seconds

    monkeypatch.setattr(ns["subprocess"], "Popen", _fake_popen)
    monkeypatch.setattr(ns["urllib"].request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(ns["time"], "monotonic", lambda: clock["t"])
    monkeypatch.setattr(ns["time"], "sleep", _fake_sleep)

    proc, ctx, par, retries = ns["start_llama_server"](
        Path("/usr/bin/llama-server"),
        tmp_path / "model.gguf",
        65536,
        1,
        poll_interval=2.0,
        max_polls=40,
    )
    assert proc.pid == 4242
    assert (ctx, par, retries) == (65536, 1, 0)

    # Verify heartbeats fired at least every 10s and included elapsed + last log line
    heartbeats = [(t, e) for t, e in events if e["phase"] == "starting_server"]
    assert len(heartbeats) >= 3
    times = [1000.0] + [t for t, _ in heartbeats]
    for prev_t, cur_t in zip(times, times[1:]):
        assert (cur_t - prev_t) <= 10.0, f"Heartbeat gap exceeded 10s: {cur_t - prev_t}s"
    messages = [e["message"] for _, e in heartbeats]
    assert any("elapsed" in m and "loading tensors" in m for m in messages)
    assert any("elapsed" in m and "allocating 262144 tokens" in m for m in messages)
    assert any("elapsed" in m and "warming up the model" in m for m in messages)


def test_server_health_deadline_fails_with_last_server_log_lines_and_terminates_proc(tmp_path, monkeypatch):
    ns = _load_bootstrap()
    server_log = tmp_path / "llama-server.log"
    ns["SERVER_LOG"] = server_log
    ns["emit"] = lambda *a, **kw: None

    clock = {"t": 500.0}
    terminated = {"called": False}

    class _HungProc:
        pid = 9999

        def poll(self):
            return None

        def terminate(self):
            terminated["called"] = True

    def _fake_popen(cmd, stdout=None, **kwargs):
        stdout.write(b"line1: loading model weights\nline2: stuck initializing cuda graph\n")
        stdout.flush()
        stdout.close()
        return _HungProc()

    def _fake_urlopen(url, timeout=2):
        raise ConnectionRefusedError("not ready")

    def _fake_sleep(seconds):
        clock["t"] += seconds

    monkeypatch.setattr(ns["subprocess"], "Popen", _fake_popen)
    monkeypatch.setattr(ns["urllib"].request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(ns["time"], "monotonic", lambda: clock["t"])
    monkeypatch.setattr(ns["time"], "sleep", _fake_sleep)

    with pytest.raises(RuntimeError) as exc_info:
        ns["start_llama_server"](
            Path("/usr/bin/llama-server"),
            tmp_path / "model.gguf",
            65536,
            1,
            poll_interval=5.0,
            max_polls=100,
            heartbeat_interval=10.0,
            health_timeout=25.0,
        )
    msg = str(exc_info.value)
    assert "did not become healthy" in msg
    assert "25s elapsed" in msg
    assert "stuck initializing cuda graph" in msg
    assert terminated["called"] is True


def test_bootstrap_exec_passes_silence_timeout_only_for_server_start_phase(tmp_path, monkeypatch):
    import app.services.session_manager as sm
    import app.agent.runner as runner_mod

    monkeypatch.setattr(runner_mod, "settings", SimpleNamespace(
        build_cache=tmp_path / "missing-build.tar.gz",
        jobs_dir=tmp_path / "jobs",
    ))

    # Create a valid local fallback cache for sm75 so we test BOTH primary and fallback bootstrap exec
    import hashlib
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    archive = cache_dir / "llama-build-sm75.tar.gz"
    archive.write_bytes(b"fake-archive")
    digest = hashlib.sha256(b"fake-archive").hexdigest()
    (cache_dir / "llama-build-sm75.tar.gz.sha256").write_text(f"{digest}\n", encoding="ascii")
    (cache_dir / "llama-build-sm75.metadata.json").write_text(
        json.dumps({"gpu_arch": "sm75", "build_source": "pinned-release", "archive_sha256": digest}),
        encoding="utf-8",
    )
    monkeypatch.setattr(sm, "resolve_local_cache", lambda arch: (archive, digest, "sm75"))

    cli_calls: list[tuple[str, ...]] = []
    exec_count = {"n": 0}

    class FakeCLI:
        async def run(self, *args, **kwargs):
            cli_calls.append(tuple(str(a) for a in args))
            on_line = kwargs.get("on_line")
            if args[0] == "new":
                return sm.CommandResult(0, "created")
            if args[0] == "upload":
                return sm.CommandResult(0, "uploaded")
            if args[0] == "exec":
                exec_count["n"] += 1
                if exec_count["n"] == 1:
                    if on_line:
                        await on_line(
                            'LOCALCOLAB_EVENT={"phase":"downloading_build","progress":20,'
                            '"message":"Pinned T4 (sm75) build download failed","build_download_failed":true,"gpu_arch":"sm75"}'
                        )
                    return sm.CommandResult(1, "Pinned T4 build download failed")
                if exec_count["n"] == 2:
                    if on_line:
                        await on_line(
                            'LOCALCOLAB_RESULT={"gpu_name":"Tesla T4","vram_total_gb":15.0,"vram_free_gb":14.0,'
                            '"filename":"model-Q4_K_M.gguf","gpu_arch":"sm75","build_source":"cache"}'
                        )
                    return sm.CommandResult(0, "ok")
                # 3rd exec is remote_status.py during monitoring
                store.replace_session({"status": "idle"})
                return sm.CommandResult(0, 'LOCALCOLAB_STATUS={"gpu_name":"Tesla T4","vram_total_gb":15.0,"vram_free_gb":10.0,"server_ready":true}')
            return sm.CommandResult(0, "ok")

    class FakeTunnel:
        is_running = True

        async def start(self, name, *, force=False):
            return None

        async def stop(self):
            return None

        async def probe(self):
            return True

    store = StateStore(tmp_path / "state.json")
    store.update("auth", {"authenticated": True})
    store.update("settings", {"gpu_selection": "T4"})
    events = EventBus()
    manager = sm.SessionManager(FakeCLI(), object(), FakeTunnel(), store, events)
    manager._monitor_interval = 0.01

    async def run():
        await manager._start_workflow("owner/model", "__auto__")
        assert manager.last_error is None, f"workflow failed: {manager.last_error}"
        # Stop the auto-spawned monitor task, then run one explicit monitor cycle
        if manager._monitor_task:
            manager._monitor_task.cancel()
            try:
                await manager._monitor_task
            except asyncio.CancelledError:
                pass
            manager._monitor_task = None
        store.replace_session({"status": "running", "session_name": "localcolab-test"})
        await manager._monitor()

    asyncio.run(run())

    exec_calls = [c for c in cli_calls if c[0] == "exec"]
    assert len(exec_calls) == 3

    # Primary and fallback bootstrap exec calls pass --timeout <BOOTSTRAP_EXEC_SILENCE_TIMEOUT_SECONDS>
    for bootstrap_call in exec_calls[:2]:
        assert "--timeout" in bootstrap_call
        idx = bootstrap_call.index("--timeout")
        assert bootstrap_call[idx + 1] == str(sm.BOOTSTRAP_EXEC_SILENCE_TIMEOUT_SECONDS)
        assert sm.BOOTSTRAP_EXEC_SILENCE_TIMEOUT_SECONDS >= 120

    # Status check exec does NOT raise the silence timeout
    status_call = exec_calls[2]
    assert "--timeout" not in status_call


def _mock_hf_siblings(monkeypatch, siblings_spec: list[tuple[str, int]]):
    fake_mod = ModuleType("huggingface_hub")

    class _FakeHfApi:
        def model_info(self, repo_id, files_metadata=True):
            return SimpleNamespace(
                siblings=[
                    SimpleNamespace(rfilename=name, size=size, lfs=None)
                    for name, size in siblings_spec
                ]
            )

    fake_mod.HfApi = _FakeHfApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)


def test_auto_quant_prefers_q4_k_m_over_q8_0_and_logs_reason(monkeypatch):
    ns = _load_bootstrap()
    events: list[dict] = []
    ns["emit"] = lambda phase, message, progress=None, step_progress=None: events.append(
        {"phase": phase, "message": message}
    )

    _mock_hf_siblings(monkeypatch, [
        ("DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q8_0.gguf", int(9.11 * GiB)),
        ("DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q6_K.gguf", int(7.40 * GiB)),
        ("DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q5_K_M.gguf", int(6.40 * GiB)),
        ("DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q4_K_M.gguf", int(5.68 * GiB)),
        ("DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q4_K_S.gguf", int(5.30 * GiB)),
    ])

    selected = ns["choose_gguf_file"]("owner/DeepSeek-V4-Pro-Qwen3.5-9B", free_vram=14.7)
    assert selected == "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q4_K_M.gguf"
    assert any("Q4_K_M" in e["message"] and "preferred balanced default" in e["message"] for e in events)


def test_auto_quant_preference_order_and_fallback_to_larger_when_needed(monkeypatch):
    ns = _load_bootstrap()
    events: list[dict] = []
    ns["emit"] = lambda phase, message, progress=None, step_progress=None: events.append(
        {"phase": phase, "message": message}
    )

    # No Q4_K_M -> picks Q5_K_M over Q4_K_S and Q8_0
    _mock_hf_siblings(monkeypatch, [
        ("model.Q8_0.gguf", int(9.11 * GiB)),
        ("model.Q5_K_M.gguf", int(6.40 * GiB)),
        ("model.Q4_K_S.gguf", int(5.30 * GiB)),
    ])
    assert ns["choose_gguf_file"]("owner/model", free_vram=14.7) == "model.Q5_K_M.gguf"

    # No Q4_K_M or Q5_K_M -> picks Q4_K_S over Q8_0
    _mock_hf_siblings(monkeypatch, [
        ("model.Q8_0.gguf", int(9.11 * GiB)),
        ("model.Q4_K_S.gguf", int(5.30 * GiB)),
    ])
    assert ns["choose_gguf_file"]("owner/model", free_vram=14.7) == "model.Q4_K_S.gguf"

    # Only Q8_0 exists -> falls back to Q8_0 and logs fallback reason
    events.clear()
    _mock_hf_siblings(monkeypatch, [
        ("model.Q8_0.gguf", int(9.11 * GiB)),
    ])
    assert ns["choose_gguf_file"]("owner/model", free_vram=14.7) == "model.Q8_0.gguf"
    assert any("fell back to larger Q8_0" in e["message"] for e in events)

    # Q4_K_M exceeds VRAM budget -> picks fitting Q3_K_M
    _mock_hf_siblings(monkeypatch, [
        ("big-model.Q4_K_M.gguf", int(12.5 * GiB)),
        ("big-model.Q3_K_M.gguf", int(9.5 * GiB)),
    ])
    assert ns["choose_gguf_file"]("owner/big-model", free_vram=14.7) == "big-model.Q3_K_M.gguf"


def test_manual_file_selection_bypasses_auto_quant(tmp_path, monkeypatch):
    explicit_file = "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q8_0.gguf"
    ns = _load_bootstrap({
        "repo_id": "owner/DeepSeek-V4-Pro-Qwen3.5-9B",
        "filename": explicit_file,
        "context_size": "AUTO",
        "parallel_requests": "AUTO",
    })
    ns["MODEL_DIR"] = tmp_path / "models"
    ns["emit"] = lambda *a, **kw: None

    def _fail_if_called(*a, **kw):
        raise AssertionError("choose_gguf_file must not be called for manual filename selection")

    ns["choose_gguf_file"] = _fail_if_called

    downloaded: list[tuple[str, str]] = []
    fake_mod = ModuleType("huggingface_hub")

    def _fake_download(repo_id, filename, local_dir, tqdm_class=None):
        downloaded.append((repo_id, filename))
        out = Path(local_dir) / filename
        out.write_bytes(b"gguf")
        return str(out)

    fake_mod.hf_hub_download = _fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)

    path, chosen = ns["download_model"](free_vram=14.7)
    assert chosen == explicit_file
    assert path.name == explicit_file
    assert downloaded == [("owner/DeepSeek-V4-Pro-Qwen3.5-9B", explicit_file)]
