from __future__ import annotations

import asyncio
import json
import struct
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import app.agent.runner as runner_mod
import app.services.session_manager as sm
from app.colab.cli import CommandResult
from app.core.events import EventBus
from app.core.state import StateStore
from app.services.huggingface import build_repo_model_info
from app.services.recommendations import CURATED_MODELS, estimate_model_fit

GiB = 1024 ** 3
TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "backend" / "app" / "agent" / "bootstrap_template.py"


def _load_bootstrap(config: dict | None = None) -> dict:
    cfg = config or {
        "repo_id": "unsloth/Qwen3.5-9B-GGUF",
        "filename": "Qwen3.5-9B-Q4_K_M.gguf",
        "mmproj_filename": "mmproj-F16.gguf",
        "mmproj_size_bytes": 918166080,
        "context_size": "AUTO",
        "parallel_requests": "AUTO",
    }
    rendered = TEMPLATE_PATH.read_text("utf-8").replace("__CONFIG_JSON__", repr(json.dumps(cfg)))
    ns: dict = {}
    exec(compile(rendered, str(TEMPLATE_PATH), "exec"), ns)
    return ns


def _pack_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_gguf(path: Path, kv_entries: list[tuple[str, int, object]], total_size_bytes: int) -> Path:
    buf = bytearray(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, 0, len(kv_entries)))
    for key, vtype, value in kv_entries:
        buf.extend(_pack_str(key))
        buf.extend(struct.pack("<I", vtype))
        if vtype == 4:
            buf.extend(struct.pack("<I", int(value)))
        elif vtype == 8:
            buf.extend(_pack_str(str(value)))
        else:
            raise ValueError(vtype)
    with path.open("wb") as fh:
        fh.write(buf)
        if total_size_bytes > len(buf):
            fh.seek(total_size_bytes - 1)
            fh.write(b"\0")
    return path


def _make_fake_hf_hub(monkeypatch, *, fail_on: str | None = None, write_empty: str | None = None, downloaded: list[str] | None = None):
    fake_mod = ModuleType("huggingface_hub")

    def hf_hub_download(repo_id, filename, local_dir, tqdm_class=None):
        if downloaded is not None:
            downloaded.append(filename)
        if fail_on and filename == fail_on:
            raise RuntimeError("404 Not Found")
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"" if (write_empty and filename == write_empty) else b"gguf-bytes")
        if tqdm_class is not None:
            with tqdm_class(desc=filename, total=100, initial=0, name="huggingface_hub.xet_get") as bar:
                bar.update(50)
                bar.update(50)
                bar.close()
        return str(target)

    fake_mod.hf_hub_download = hf_hub_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)


def test_download_plan_includes_mmproj_only_for_vision():
    ns = _load_bootstrap()
    vis_plan = ns["build_download_plan"]("Qwen3.5-9B-Q4_K_M.gguf", "mmproj-F16.gguf")
    assert vis_plan == [
        {"role": "model", "filename": "Qwen3.5-9B-Q4_K_M.gguf"},
        {"role": "mmproj", "filename": "mmproj-F16.gguf"},
    ]
    txt_plan = ns["build_download_plan"]("coder-Q4_K_M.gguf", None)
    assert txt_plan == [{"role": "model", "filename": "coder-Q4_K_M.gguf"}]


def test_download_session_files_downloads_both_with_per_file_progress(tmp_path, monkeypatch):
    ns = _load_bootstrap()
    ns["MODEL_DIR"] = tmp_path
    events: list[dict] = []
    ns["emit"] = lambda phase, message, progress=None, step_progress=None: events.append(
        {"phase": phase, "message": message, "progress": progress, "step_progress": step_progress}
    )
    downloaded: list[str] = []
    _make_fake_hf_hub(monkeypatch, downloaded=downloaded)

    model_path, model_name, mmproj_path, mmproj_name = ns["download_session_files"](15.0)
    assert downloaded == ["Qwen3.5-9B-Q4_K_M.gguf", "mmproj-F16.gguf"]
    assert model_name == "Qwen3.5-9B-Q4_K_M.gguf"
    assert mmproj_name == "mmproj-F16.gguf"
    assert model_path.is_file() and mmproj_path is not None and mmproj_path.is_file()

    step_pcts = [e["step_progress"] for e in events if e["step_progress"] is not None]
    assert step_pcts[0] == 0
    assert 85 in step_pcts
    assert step_pcts[-1] == 100
    assert step_pcts == sorted(step_pcts)
    assert any("Qwen3.5-9B-Q4_K_M.gguf" in e["message"] and "%" in e["message"] for e in events)
    assert any("mmproj-F16.gguf" in e["message"] and "%" in e["message"] for e in events)


def test_download_session_files_auto_excludes_mmproj_and_subtracts_vram(tmp_path, monkeypatch):
    ns = _load_bootstrap({
        "repo_id": "owner/vl-auto",
        "filename": "__auto__",
        "mmproj_filename": "",
        "context_size": "AUTO",
        "parallel_requests": "AUTO",
    })
    ns["MODEL_DIR"] = tmp_path
    ns["emit"] = lambda *a, **kw: None

    fake_mod = ModuleType("huggingface_hub")

    class _FakeHfApi:
        def model_info(self, repo_id, files_metadata=True):
            return SimpleNamespace(siblings=[
                SimpleNamespace(rfilename="mmproj-F16.gguf", size=int(2.0 * GiB), lfs=None),
                SimpleNamespace(rfilename="model-Q4_K_M.gguf", size=int(9.5 * GiB), lfs=None),
                SimpleNamespace(rfilename="model-Q3_K_M.gguf", size=int(7.0 * GiB), lfs=None),
            ])

    downloaded: list[str] = []

    def _fake_download(repo_id, filename, local_dir, tqdm_class=None):
        downloaded.append(filename)
        p = Path(local_dir) / filename
        p.write_bytes(b"gguf")
        return str(p)

    fake_mod.HfApi = _FakeHfApi
    fake_mod.hf_hub_download = _fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)

    # free_vram=14.0 -> minus 2.0 GiB mmproj = 12.0 -> (12 - 2) * 0.82 = 8.2 GiB budget -> picks Q3_K_M (7.0 GiB) not Q4_K_M (9.5 GiB)
    _m_path, model_name, mm_path, mm_name = ns["download_session_files"](14.0)
    assert model_name == "model-Q3_K_M.gguf"
    assert mm_name == "mmproj-F16.gguf"
    assert mm_path is not None
    assert downloaded == ["model-Q3_K_M.gguf", "mmproj-F16.gguf"]


def test_mmproj_download_failure_or_empty_file_fails_loudly_without_fallback(tmp_path, monkeypatch, capsys):
    ns = _load_bootstrap()
    ns["MODEL_DIR"] = tmp_path
    ns["emit"] = lambda *a, **kw: None

    # 1. Download exception
    _make_fake_hf_hub(monkeypatch, fail_on="mmproj-F16.gguf")
    with pytest.raises(RuntimeError) as exc_info:
        ns["download_session_files"](15.0)
    assert "mmproj-F16.gguf" in str(exc_info.value)
    assert "text-only" in str(exc_info.value).lower()
    out = capsys.readouterr().out
    assert "LOCALCOLAB_EVENT=" in out and '"mmproj_error":true' in out and "mmproj-F16.gguf" in out

    # 2. Empty downloaded file
    _make_fake_hf_hub(monkeypatch, write_empty="mmproj-F16.gguf")
    with pytest.raises(RuntimeError) as exc_empty:
        ns["download_session_files"](15.0)
    assert "mmproj-F16.gguf" in str(exc_empty.value)
    assert "empty" in str(exc_empty.value).lower()


def test_server_args_include_mmproj_only_for_vision_and_preserve_across_retries(tmp_path, monkeypatch):
    ns = _load_bootstrap()
    tuning = ns["select_server_tuning"]("Tesla T4", 15.0)
    mm_path = tmp_path / "mmproj-F16.gguf"

    cmd_vis = ns["build_llama_server_command"](
        Path("/usr/bin/llama-server"), tmp_path / "m.gguf", 65536, 1, "m", tuning, mmproj_path=mm_path,
    )
    assert "--mmproj" in cmd_vis
    assert cmd_vis[cmd_vis.index("--mmproj") + 1] == str(mm_path)

    cmd_txt = ns["build_llama_server_command"](
        Path("/usr/bin/llama-server"), tmp_path / "m.gguf", 65536, 1, "m", tuning,
    )
    assert "--mmproj" not in cmd_txt

    # Verify --mmproj survives both FA fallback and OOM step-down retries
    server_log = tmp_path / "llama-server.log"
    ns["SERVER_LOG"] = server_log
    ns["emit"] = lambda *a, **kw: None
    seen_cmds: list[list[str]] = []

    class _FakeProc:
        def __init__(self, pid: int, code: int | None):
            self.pid = pid
            self._code = code

        def poll(self):
            return self._code

    def _fake_popen(cmd, stdout=None, **kwargs):
        seen_cmds.append(list(cmd))
        if len(seen_cmds) == 1:
            stdout.write(b"error: flash-attn is not supported\n")
        elif len(seen_cmds) == 2:
            stdout.write(b"cudaMalloc failed: out of memory\n")
        stdout.flush()
        stdout.close()
        return _FakeProc(100 + len(seen_cmds), 1 if len(seen_cmds) <= 2 else None)

    class _FakeResp:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): return False

    monkeypatch.setattr(ns["subprocess"], "Popen", _fake_popen)
    monkeypatch.setattr(ns["urllib"].request, "urlopen", lambda *a, **kw: _FakeResp())
    monkeypatch.setattr(ns["time"], "sleep", lambda _s: None)

    proc, _ctx, _par, retries = ns["start_llama_server"](
        Path("/usr/bin/llama-server"), tmp_path / "m.gguf", 65536, 1,
        tuning=dict(tuning), poll_interval=0.0, max_polls=2,
        mmproj_path=mm_path, mmproj_filename="mmproj-F16.gguf",
    )
    assert proc.pid == 103
    assert retries == 1
    assert len(seen_cmds) == 3
    for cmd in seen_cmds:
        assert "--mmproj" in cmd and cmd[cmd.index("--mmproj") + 1] == str(mm_path)


def test_server_mmproj_load_failure_fails_immediately_with_filename(tmp_path, monkeypatch, capsys):
    ns = _load_bootstrap()
    server_log = tmp_path / "llama-server.log"
    ns["SERVER_LOG"] = server_log
    ns["emit"] = lambda *a, **kw: None
    mm_path = tmp_path / "mmproj-F16.gguf"
    attempts = {"n": 0}

    class _FailProc:
        pid = 55
        def poll(self): return 1

    def _fake_popen(cmd, stdout=None, **kwargs):
        attempts["n"] += 1
        stdout.write(b"clip_model_load: failed to load model from mmproj-F16.gguf\n")
        stdout.flush()
        stdout.close()
        return _FailProc()

    monkeypatch.setattr(ns["subprocess"], "Popen", _fake_popen)
    monkeypatch.setattr(ns["time"], "sleep", lambda _s: None)

    with pytest.raises(RuntimeError) as exc_info:
        ns["start_llama_server"](
            Path("/usr/bin/llama-server"), tmp_path / "m.gguf", 65536, 1,
            poll_interval=0.0, max_polls=2,
            mmproj_path=mm_path, mmproj_filename="mmproj-F16.gguf",
        )
    assert attempts["n"] == 1
    assert "mmproj-F16.gguf" in str(exc_info.value)
    assert "text-only" in str(exc_info.value).lower()
    out = capsys.readouterr().out
    assert '"mmproj_error":true' in out and "mmproj-F16.gguf" in out


def test_dynamic_context_sizing_subtracts_mmproj_vram(tmp_path):
    ns = _load_bootstrap()
    entries = [
        ("general.architecture", 8, "qwen35"),
        ("qwen35.block_count", 4, 32),
        ("qwen35.embedding_length", 4, 4096),
        ("qwen35.context_length", 4, 262144),
        ("qwen35.attention.head_count", 4, 16),
        ("qwen35.attention.head_count_kv", 4, 4),
        ("qwen35.attention.key_length", 4, 256),
        ("qwen35.attention.value_length", 4, 256),
    ]
    model = _write_gguf(tmp_path / "model.gguf", entries, total_size_bytes=int(5.68 * GiB))
    mmproj = tmp_path / "mmproj-F16.gguf"
    with mmproj.open("wb") as fh:
        fh.seek(int(1.5 * GiB) - 1)
        fh.write(b"\0")

    without_mm = ns["choose_runtime_details"](model, 15.0, 14.5)
    with_mm = ns["choose_runtime_details"](model, 15.0, 14.5, mmproj_path=mmproj)

    assert with_mm["mmproj_gb"] == pytest.approx(1.5, rel=1e-3)
    assert with_mm["budget_gb"] == pytest.approx(without_mm["budget_gb"] - 1.5, rel=1e-3)
    assert with_mm["context"] < without_mm["context"]
    assert "+ mmproj 1.50 GB" in with_mm["sizing_summary"]
    assert "mmproj" not in without_mm["sizing_summary"]

    # Recommendations parity check for vision model
    gemma = next(m for m in CURATED_MODELS if m["repo_id"] == "unsloth/gemma-3-4b-it-GGUF")
    fit_t4 = estimate_model_fit(gemma, 15.0)
    assert fit_t4 is not None
    expected_mm_gb = gemma["mmproj_size_bytes"] / GiB
    assert fit_t4["mmproj_gb"] == round(expected_mm_gb, 2)
    expected_headroom = 15.0 - (gemma["size_bytes"] / GiB) - expected_mm_gb - 0.75 - 0.75
    assert fit_t4["vram_headroom_gb"] == round(expected_headroom, 2)


def test_session_manager_embeds_mmproj_and_surfaces_mmproj_error(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_mod, "settings", SimpleNamespace(
        build_cache=tmp_path / "missing-build.tar.gz",
        jobs_dir=tmp_path / "jobs",
    ))

    class _FakeHF:
        async def inspect_repo_files(self, repo_id: str, selected_filename: str | None = None):
            return build_repo_model_info(
                repo_id,
                [
                    {"filename": "Qwen3.5-9B-Q4_K_M.gguf", "size_bytes": 5680522464},
                    {"filename": "mmproj-F16.gguf", "size_bytes": 918166080},
                ],
                selected_filename=selected_filename,
            )

    rendered_configs: list[dict] = []
    stop_calls: list[str] = []

    class _FakeCLI:
        def __init__(self, fail_mmproj: bool):
            self.fail_mmproj = fail_mmproj

        async def run(self, *args, **kwargs):
            on_line = kwargs.get("on_line")
            if args[0] == "new":
                return CommandResult(0, "created")
            if args[0] == "stop":
                stop_calls.append(args[2])
                return CommandResult(0, "stopped")
            if args[0] == "exec":
                script_path = Path(args[args.index("-f") + 1])
                ns: dict = {}
                exec(compile(script_path.read_text("utf-8"), str(script_path), "exec"), ns)
                rendered_configs.append(ns["CONFIG"])
                if self.fail_mmproj:
                    if on_line:
                        await on_line(
                            'LOCALCOLAB_EVENT={"phase":"error","message":"Vision projector download failed for mmproj-F16.gguf: 404.",'
                            '"error_detail":"Vision projector download failed for mmproj-F16.gguf: 404.","mmproj_error":true,"mmproj_filename":"mmproj-F16.gguf"}'
                        )
                    return CommandResult(1, "failed")
                if on_line:
                    await on_line(
                        'LOCALCOLAB_RESULT={"gpu_name":"Tesla T4","vram_total_gb":15.0,"vram_free_gb":14.0,'
                        '"filename":"Qwen3.5-9B-Q4_K_M.gguf","vision":true,"mmproj_filename":"mmproj-F16.gguf",'
                        '"mmproj_size_bytes":918166080,"gpu_arch":"sm75","build_source":"pinned-release"}'
                    )
                return CommandResult(0, "ok")
            return CommandResult(0, "ok")

    class _FakeTunnel:
        is_running = True
        async def start(self, name, *, force=False): return None
        async def stop(self): return None
        async def probe(self): return True

    # 1. Success path: embeds mmproj_filename/size in bootstrap script & persists vision state
    store_ok = StateStore(tmp_path / "state-ok.json")
    store_ok.update("auth", {"authenticated": True})
    store_ok.update("settings", {"gpu_selection": "T4"})
    mgr_ok = sm.SessionManager(_FakeCLI(fail_mmproj=False), object(), _FakeTunnel(), store_ok, EventBus(), hf=_FakeHF())

    async def run_ok():
        await mgr_ok._start_workflow("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf")
        if mgr_ok._monitor_task:
            mgr_ok._monitor_task.cancel()
            try:
                await mgr_ok._monitor_task
            except asyncio.CancelledError:
                pass

    asyncio.run(run_ok())
    assert mgr_ok.last_error is None
    assert rendered_configs[0]["mmproj_filename"] == "mmproj-F16.gguf"
    assert rendered_configs[0]["mmproj_size_bytes"] == 918166080
    assert store_ok.get("session", "vision") is True
    assert store_ok.get("session", "mmproj_filename") == "mmproj-F16.gguf"
    assert store_ok.get("session", "status") == "running"

    # 2. Failure path: rolls back Colab runtime and preserves exact mmproj error naming the file
    store_err = StateStore(tmp_path / "state-err.json")
    store_err.update("auth", {"authenticated": True})
    store_err.update("settings", {"gpu_selection": "T4"})
    mgr_err = sm.SessionManager(_FakeCLI(fail_mmproj=True), object(), _FakeTunnel(), store_err, EventBus(), hf=_FakeHF())
    asyncio.run(mgr_err._start_workflow("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf"))
    assert store_err.get("session", "status") == "error"
    assert "mmproj-F16.gguf" in (store_err.get("session", "error") or "")
    assert "mmproj-F16.gguf" in (mgr_err.last_error or "")
    assert len(stop_calls) == 1
