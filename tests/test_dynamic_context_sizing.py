from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path

import pytest

from app.core.events import EventBus
from app.core.state import StateStore
from app.services.session_manager import SessionManager

GiB = 1024 ** 3
TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "backend" / "app" / "agent" / "bootstrap_template.py"


def _load_bootstrap(config: dict | None = None) -> dict:
    cfg = config or {"repo_id": "Qwen/Qwen3.5-9B-GGUF", "context_size": "AUTO", "parallel_requests": "AUTO"}
    template = TEMPLATE_PATH.read_text("utf-8")
    rendered = template.replace("__CONFIG_JSON__", repr(json.dumps(cfg)))
    ns: dict = {}
    exec(compile(rendered, str(TEMPLATE_PATH), "exec"), ns)
    return ns


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_synthetic_gguf(
    path: Path,
    kv_entries: list[tuple[str, int, object]],
    *,
    version: int = 3,
    total_size_bytes: int | None = None,
) -> Path:
    """Write a valid GGUF v2/v3 header with optional sparse padding to simulate file size.

    Value types: 4=UINT32, 5=INT32, 6=FLOAT32, 8=STRING, 9=ARRAY (tuple: (elem_type, list)).
    """
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<I", version))
    buf.extend(struct.pack("<Q", 0))  # tensor_count
    buf.extend(struct.pack("<Q", len(kv_entries)))

    for key, vtype, value in kv_entries:
        buf.extend(_pack_gguf_str(key))
        buf.extend(struct.pack("<I", vtype))
        if vtype == 4:
            buf.extend(struct.pack("<I", int(value)))
        elif vtype == 5:
            buf.extend(struct.pack("<i", int(value)))
        elif vtype == 6:
            buf.extend(struct.pack("<f", float(value)))
        elif vtype == 8:
            buf.extend(_pack_gguf_str(str(value)))
        elif vtype == 9:
            elem_type, items = value
            buf.extend(struct.pack("<I", elem_type))
            buf.extend(struct.pack("<Q", len(items)))
            if elem_type == 8:
                for item in items:
                    buf.extend(_pack_gguf_str(str(item)))
            elif elem_type == 4:
                for item in items:
                    buf.extend(struct.pack("<I", int(item)))
            elif elem_type == 6:
                for item in items:
                    buf.extend(struct.pack("<f", float(item)))
            else:
                raise ValueError(f"Unsupported test array elem_type: {elem_type}")
        else:
            raise ValueError(f"Unsupported test vtype: {vtype}")

    with path.open("wb") as fh:
        fh.write(buf)
        if total_size_bytes is not None and total_size_bytes > len(buf):
            fh.seek(total_size_bytes - 1)
            fh.write(b"\0")
    return path


def _qwen35_9b_standard_entries(context_length: int = 262144) -> list[tuple[str, int, object]]:
    return [
        ("general.architecture", 8, "qwen35"),
        ("tokenizer.ggml.tokens", 9, (8, ["<pad>", "hello", "world"] * 50)),
        ("qwen35.block_count", 4, 32),
        ("qwen35.embedding_length", 4, 4096),
        ("qwen35.context_length", 4, context_length),
        ("qwen35.attention.head_count", 4, 16),
        ("qwen35.attention.head_count_kv", 4, 4),
        ("qwen35.attention.key_length", 4, 256),
        ("qwen35.attention.value_length", 4, 256),
    ]


def test_read_gguf_metadata_standard_and_skips_tokenizer_array(tmp_path):
    ns = _load_bootstrap()
    model = _write_synthetic_gguf(tmp_path / "std.gguf", _qwen35_9b_standard_entries(131072))
    meta = ns["read_gguf_metadata"](model)
    assert meta is not None
    assert meta["arch"] == "qwen35"
    assert meta["layers"] == 32
    assert meta["embedding_dim"] == 4096
    assert meta["head_count"] == 16
    assert meta["kv_heads"] == 4
    assert meta["k_head_dim"] == 256
    assert meta["v_head_dim"] == 256
    assert meta["context_length"] == 131072
    assert meta["full_attention_interval"] is None

    kv_bpt, is_hybrid = ns["kv_bytes_per_token_from_metadata"](meta)
    # Default KV cache is q8_0 (1.0625 B/elem): 32 * 4 * 512 * 1.0625 = 69632 B/tok (68.0 KB/tok)
    assert kv_bpt == 69632.0
    assert is_hybrid is False
    kv_f16, _ = ns["kv_bytes_per_token_from_metadata"](meta, kv_cache_type="f16")
    # f16 (2.0 B/elem): 32 layers * 4 kv_heads * (256 + 256) * 2 bytes = 131072 B/tok (128 KB/tok)
    assert kv_f16 == 131072.0


def test_read_gguf_metadata_hybrid_interval_and_head_array(tmp_path):
    ns = _load_bootstrap()
    entries = _qwen35_9b_standard_entries(262144) + [("qwen35.full_attention_interval", 4, 4)]
    model_interval = _write_synthetic_gguf(tmp_path / "hybrid_interval.gguf", entries)
    meta_i = ns["read_gguf_metadata"](model_interval)
    assert meta_i is not None
    assert meta_i["full_attention_interval"] == 4
    kv_i, hybrid_i = ns["kv_bytes_per_token_from_metadata"](meta_i)
    # Default q8_0: 32 // 4 = 8 full-attention layers * 4 kv_heads * 512 * 1.0625 = 17408 B/tok (17 KB/tok)
    assert kv_i == 17408.0
    assert hybrid_i is True
    kv_i_f16, _ = ns["kv_bytes_per_token_from_metadata"](meta_i, kv_cache_type="f16")
    assert kv_i_f16 == 32768.0

    per_layer_kv = [0, 0, 0, 4] * 8  # 32 layers, 8 full-attention layers
    array_entries = [
        ("general.architecture", 8, "qwen35"),
        ("qwen35.block_count", 4, 32),
        ("qwen35.embedding_length", 4, 4096),
        ("qwen35.context_length", 4, 262144),
        ("qwen35.attention.head_count", 4, 16),
        ("qwen35.attention.head_count_kv", 9, (4, per_layer_kv)),
        ("qwen35.attention.key_length", 4, 256),
        ("qwen35.attention.value_length", 4, 256),
    ]
    model_arr = _write_synthetic_gguf(tmp_path / "hybrid_arr.gguf", array_entries)
    meta_a = ns["read_gguf_metadata"](model_arr)
    assert meta_a is not None
    assert isinstance(meta_a["kv_heads"], list)
    kv_a, hybrid_a = ns["kv_bytes_per_token_from_metadata"](meta_a)
    assert kv_a == 17408.0
    assert hybrid_a is True


def test_read_gguf_metadata_corrupt_and_non_gguf_returns_none(tmp_path):
    ns = _load_bootstrap()
    bad_magic = tmp_path / "bad.gguf"
    bad_magic.write_bytes(b"NOPE" + b"\x00" * 64)
    assert ns["read_gguf_metadata"](bad_magic) is None

    truncated = tmp_path / "trunc.gguf"
    truncated.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 5))
    assert ns["read_gguf_metadata"](truncated) is None

    assert ns["read_gguf_metadata"](tmp_path / "missing.gguf") is None


def test_qwen35_9b_on_t4_exceeds_38103_tokens(tmp_path):
    ns = _load_bootstrap()
    size_bytes = int(5.68 * GiB)

    # Conservative standard formula (no hybrid key), default q8_0 KV: 68 KB/token
    std_model = _write_synthetic_gguf(
        tmp_path / "qwen35-9b-std.gguf",
        _qwen35_9b_standard_entries(262144),
        total_size_bytes=size_bytes,
    )
    std = ns["choose_runtime_details"](std_model, 15.0, 14.5)
    # Budget = 15.0 - 5.68 - 0.75 - 0.75 = 7.82 GiB -> ~120587 raw tokens -> base 98304 + 4096 headroom = 102400
    assert std["sizing_source"] == "gguf_metadata"
    assert std["kv_cache_type"] == "q8_0"
    assert std["kv_bytes_per_token"] == 69632.0
    assert std["base_context"] == 98304
    assert std["context_headroom"] == 4096
    assert std["context"] == 102400
    assert std["parallel"] == 1
    assert std["per_slot_context"] == 102400
    assert std["per_slot_context"] > 38103
    assert std["native_context_capped"] is False
    assert "Context 102400 x 1 slot" in std["sizing_summary"]
    assert "model 5.68 GB" in std["sizing_summary"]
    assert "KV q8_0 ~68.0 KB/token" in std["sizing_summary"]
    assert "VRAM 15.0 GB" in std["sizing_summary"]

    # Explicit f16 KV stays conservative: 128 KB/token -> base 49152 + 4096 headroom = 53248 x 1 slot
    std_f16 = ns["choose_runtime_details"](std_model, 15.0, 14.5, kv_cache_type="f16")
    assert std_f16["kv_bytes_per_token"] == 131072.0
    assert std_f16["base_context"] == 49152
    assert std_f16["context_headroom"] == 4096
    assert std_f16["context"] == 53248
    assert std_f16["parallel"] == 1

    # Hybrid metadata (full_attention_interval=4), default q8_0 KV: 17 KB/token
    hyb_model = _write_synthetic_gguf(
        tmp_path / "qwen35-9b-hyb.gguf",
        _qwen35_9b_standard_entries(262144) + [("qwen35.full_attention_interval", 4, 4)],
        total_size_bytes=size_bytes,
    )
    hyb = ns["choose_runtime_details"](hyb_model, 15.0, 14.5)
    # Budget = 7.82 GiB / 17 KB = ~482348 raw tokens -> capped at native 262144 -> Agent preset caps at 2 slots x 131072
    assert hyb["sizing_source"] == "gguf_metadata"
    assert hyb["kv_cache_type"] == "q8_0"
    assert hyb["kv_bytes_per_token"] == 17408.0
    assert hyb["context"] == 262144
    assert hyb["parallel"] == 2
    assert hyb["per_slot_context"] == 131072
    assert hyb["per_slot_context"] > 38103
    assert hyb["native_context_capped"] is True
    assert "model native context limit" in hyb["sizing_summary"]
    assert "Context 131072 x 2 slots" in hyb["sizing_summary"]


def test_sizing_math_small_large_l4_native_cap_and_rounding(tmp_path):
    ns = _load_bootstrap()

    # Small 3B model (2.0 GB, ~36 KB/tok) on T4 (15 GB) -> huge context capped at native 131072
    small_entries = [
        ("general.architecture", 8, "llama"),
        ("llama.block_count", 4, 28),
        ("llama.embedding_length", 4, 3072),
        ("llama.context_length", 4, 131072),
        ("llama.attention.head_count", 4, 24),
        ("llama.attention.head_count_kv", 4, 4),
        ("llama.attention.key_length", 4, 128),
        ("llama.attention.value_length", 4, 128),
    ]
    small_model = _write_synthetic_gguf(tmp_path / "small-3b.gguf", small_entries, total_size_bytes=int(2.0 * GiB))
    small = ns["choose_runtime_details"](small_model, 15.0, 14.5)
    assert small["context"] == 131072
    assert small["parallel"] == 1
    assert small["per_slot_context"] == 131072
    assert small["native_context_capped"] is True
    assert "model native context limit" in small["sizing_summary"]

    # Native context cap strictly respected (e.g. 32768)
    capped_entries = list(small_entries)
    capped_entries[3] = ("llama.context_length", 4, 32768)
    capped_model = _write_synthetic_gguf(tmp_path / "capped.gguf", capped_entries, total_size_bytes=int(2.0 * GiB))
    capped = ns["choose_runtime_details"](capped_model, 24.0, 23.0)
    assert capped["context"] == 32768
    assert capped["parallel"] == 1
    assert capped["native_context_capped"] is True
    assert "model native context limit" in capped["sizing_summary"]

    # Large 14B model (9.0 GB, ~192 KB/tok) on T4 vs L4
    large_entries = [
        ("general.architecture", 8, "qwen2"),
        ("qwen2.block_count", 4, 48),
        ("qwen2.embedding_length", 4, 5120),
        ("qwen2.context_length", 4, 131072),
        ("qwen2.attention.head_count", 4, 40),
        ("qwen2.attention.head_count_kv", 4, 8),
        ("qwen2.attention.key_length", 4, 128),
        ("qwen2.attention.value_length", 4, 128),
    ]
    large_model = _write_synthetic_gguf(tmp_path / "large-14b.gguf", large_entries, total_size_bytes=int(9.0 * GiB))
    t4_large = ns["choose_runtime_details"](large_model, 15.0, 14.5)
    l4_large = ns["choose_runtime_details"](large_model, 24.0, 23.0)
    assert l4_large["context"] > t4_large["context"]
    assert t4_large["parallel"] == 1
    assert t4_large["base_context"] in ns["ALL_CONTEXT_STEPS"]
    assert t4_large["context"] == 36864
    assert l4_large["base_context"] in ns["CONTEXT_STEPS"]
    assert l4_large["context"] == 131072
    assert l4_large["parallel"] == 1
    assert l4_large["native_context_capped"] is True

    # Rounding steps check
    assert ns["round_down_context"](40000) == 32768
    assert ns["round_down_context"](50000) == 49152
    assert ns["round_down_context"](90000) == 65536
    assert ns["round_down_context"](120000) == 98304
    assert ns["round_down_context"](190000) == 131072
    assert ns["round_down_context"](250000) == 196608
    assert ns["round_down_context"](300000) == 262144
    assert ns["round_down_context"](300000, native_context=98304) == 98304

    # Parallel comfort floor (65536/slot for Chat/uncapped; 131072/slot for Agent)
    assert ns["select_auto_parallel"](32768) == 1
    assert ns["select_auto_parallel"](49152) == 1
    assert ns["select_auto_parallel"](65536) == 1
    assert ns["select_auto_parallel"](98304) == 1
    assert ns["select_auto_parallel"](131072) == 2
    assert ns["select_auto_parallel"](196608) == 2
    assert ns["select_auto_parallel"](262144) == 4
    assert ns["select_auto_parallel"](131072, usage_preset="agent") == 1
    assert ns["select_auto_parallel"](196608, usage_preset="agent") == 1
    assert ns["select_auto_parallel"](262144, usage_preset="agent") == 2


def test_missing_metadata_fallback_estimate(tmp_path):
    ns = _load_bootstrap()
    blob = tmp_path / "opaque.gguf"
    with blob.open("wb") as fh:
        fh.seek(int(5.68 * GiB) - 1)
        fh.write(b"\0")
    details = ns["choose_runtime_details"](blob, 15.0, 14.5)
    assert details["sizing_source"] == "fallback_estimate"
    assert details["kv_cache_type"] == "q8_0"
    assert details["kv_bytes_per_token"] == 69632.0
    assert "est." in details["sizing_summary"]


def test_oom_step_down_retry_succeeds_and_non_oom_fails_fast(tmp_path, monkeypatch):
    ns = _load_bootstrap()
    server_log = tmp_path / "llama-server.log"
    ns["SERVER_LOG"] = server_log
    events: list[dict] = []
    ns["emit"] = lambda phase, message, progress=None, step_progress=None: events.append(
        {"phase": phase, "message": message, "progress": progress}
    )

    seen_cmds: list[list[str]] = []

    class _FakeProc:
        def __init__(self, pid: int, exit_code: int | None):
            self.pid = pid
            self._exit_code = exit_code

        def poll(self):
            return self._exit_code

    def _fake_popen(cmd, stdout=None, **kwargs):
        seen_cmds.append(list(cmd))
        attempt_idx = len(seen_cmds)
        if attempt_idx <= 2:
            stdout.write(b"ggml_cuda_compute_forward: cudaMalloc failed: out of memory\n")
            stdout.flush()
            stdout.close()
            return _FakeProc(100 + attempt_idx, 1)
        stdout.close()
        return _FakeProc(200, None)

    class _FakeResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(ns["subprocess"], "Popen", _fake_popen)
    monkeypatch.setattr(ns["urllib"].request, "urlopen", lambda *a, **kw: _FakeResp())
    monkeypatch.setattr(ns["time"], "sleep", lambda _s: None)

    proc, final_ctx, final_par, retries = ns["start_llama_server"](
        Path("/usr/bin/llama-server"),
        tmp_path / "model.gguf",
        131072,
        2,
        auto_parallel=True,
        max_oom_retries=4,
        poll_interval=0.0,
        max_polls=2,
    )
    assert proc.pid == 200
    assert retries == 2
    assert final_ctx == 65536
    assert final_par == 1
    assert len(seen_cmds) == 3
    assert any("hit OOM at context 131072" in e["message"] for e in events)
    assert any("hit OOM at context 98304" in e["message"] for e in events)

    # Non-OOM exit must fail immediately without retrying
    seen_cmds.clear()
    server_log.write_bytes(b"")

    def _non_oom_popen(cmd, stdout=None, **kwargs):
        seen_cmds.append(list(cmd))
        stdout.write(b"invalid model magic bytes\n")
        stdout.flush()
        stdout.close()
        return _FakeProc(300, 1)

    monkeypatch.setattr(ns["subprocess"], "Popen", _non_oom_popen)
    with pytest.raises(RuntimeError, match="invalid model magic bytes"):
        ns["start_llama_server"](
            Path("/usr/bin/llama-server"),
            tmp_path / "model.gguf",
            65536,
            1,
            poll_interval=0.0,
            max_polls=2,
        )
    assert len(seen_cmds) == 1

    # Bounded retries: exhausts max_oom_retries and raises
    seen_cmds.clear()
    server_log.write_bytes(b"")

    def _always_oom_popen(cmd, stdout=None, **kwargs):
        seen_cmds.append(list(cmd))
        stdout.write(b"CUDA error: out of memory\n")
        stdout.flush()
        stdout.close()
        return _FakeProc(400, 1)

    monkeypatch.setattr(ns["subprocess"], "Popen", _always_oom_popen)
    with pytest.raises(RuntimeError, match="out of memory"):
        ns["start_llama_server"](
            Path("/usr/bin/llama-server"),
            tmp_path / "model.gguf",
            65536,
            1,
            max_oom_retries=2,
            poll_interval=0.0,
            max_polls=2,
        )
    assert len(seen_cmds) == 3


def test_session_manager_persists_sizing_fields_and_ui_has_detail_context(tmp_path):
    class _FakeTunnel:
        async def stop(self):
            return None

    store = StateStore(tmp_path / "state.json")
    events = EventBus()
    manager = SessionManager(object(), object(), _FakeTunnel(), store, events)

    payload = {
        "gpu_name": "Tesla T4",
        "filename": "Qwen3.5-9B-Q4_K_M.gguf",
        "vram_total_gb": 15.0,
        "vram_free_gb": 8.0,
        "context": 49152,
        "parallel": 1,
        "per_slot_context": 49152,
        "sizing_summary": "Context 49152 x 1 slot (model 5.68 GB, KV ~128.0 KB/token, VRAM 15.0 GB)",
    }
    asyncio.run(manager._cli_line("LOCALCOLAB_RESULT=" + json.dumps(payload)))

    session = store.get("session", default={})
    assert session["context"] == 49152
    assert session["parallel"] == 1
    assert session["per_slot_context"] == 49152
    assert session["sizing_summary"] == payload["sizing_summary"]

    asyncio.run(manager.stop())
    after = store.get("session", default={})
    assert after["context"] is None
    assert after["parallel"] is None
    assert after["per_slot_context"] is None
    assert after["sizing_summary"] is None

    repo_root = Path(__file__).resolve().parents[1]
    html = (repo_root / "frontend" / "index.html").read_text("utf-8")
    js = (repo_root / "frontend" / "app.js").read_text("utf-8")
    assert 'id="detail-context"' in html
    assert "s.sizing_summary" in js


def test_owner_l4_qwen27b_vision_agent_uses_single_132k_slot_not_65k_split(tmp_path):
    """Reproduce owner's 2026-12-27 L4 session: 15.83 GB hybrid 64L model + 0.86 GB mmproj on 22.49 GB L4."""
    ns = _load_bootstrap({
        "repo_id": "DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF",
        "context_size": "AUTO",
        "parallel_requests": "AUTO",
        "usage_preset": "agent",
    })
    entries = [
        ("general.architecture", 8, "qwen35"),
        ("qwen35.block_count", 4, 64),
        ("qwen35.embedding_length", 4, 5120),
        ("qwen35.context_length", 4, 262144),
        ("qwen35.attention.head_count", 4, 24),
        ("qwen35.attention.head_count_kv", 4, 4),
        ("qwen35.attention.key_length", 4, 256),
        ("qwen35.attention.value_length", 4, 256),
        ("qwen35.full_attention_interval", 4, 4),
    ]
    model = _write_synthetic_gguf(
        tmp_path / "qwen38-27b-q4km.gguf",
        entries,
        total_size_bytes=int(15.83 * GiB),
    )
    mmproj_bytes = 927606976

    # Agent preset: 1 slot x 132096 (131072 base + 1024 headroom), comfortably fits 65612 tokens
    agent = ns["choose_runtime_details"](model, 22.49, 22.0, mmproj_size_bytes=mmproj_bytes)
    assert agent["kv_bytes_per_token"] == 34816.0
    assert agent["base_context"] == 131072
    assert agent["context_headroom"] == 1024
    assert agent["context"] == 132096
    assert agent["parallel"] == 1
    assert agent["per_slot_context"] == 132096
    assert agent["per_slot_context"] > 65612
    assert agent["native_context_capped"] is False
    assert "Context 132096 x 1 slot" in agent["sizing_summary"]
    assert "model native context limit" not in agent["sizing_summary"]

    # Chat preset AUTO on the same model/GPU remains unchanged (2 x 65536)
    chat = ns["choose_runtime_details"](
        model,
        22.49,
        22.0,
        config={"usage_preset": "chat", "context_size": "AUTO", "parallel_requests": "AUTO"},
        mmproj_size_bytes=mmproj_bytes,
    )
    assert chat["context"] == 131072
    assert chat["context_headroom"] == 0
    assert chat["parallel"] == 2
    assert chat["per_slot_context"] == 65536
    assert "Context 65536 x 2 slots" in chat["sizing_summary"]

    # Manual overrides under Agent preset are strictly honored
    manual = ns["choose_runtime_details"](
        model,
        22.49,
        22.0,
        config={"usage_preset": "agent", "context_size": "64k", "parallel_requests": "2"},
        mmproj_size_bytes=mmproj_bytes,
    )
    assert manual["context"] == 65536
    assert manual["context_headroom"] == 0
    assert manual["parallel"] == 2
    assert manual["per_slot_context"] == 32768
    assert manual["manual_context"] is True
    assert manual["manual_parallel"] is True
    assert manual["native_context_capped"] is False


def test_agent_headroom_and_native_context_limit_notice(tmp_path):
    ns = _load_bootstrap({
        "repo_id": "owner/model",
        "context_size": "AUTO",
        "parallel_requests": "AUTO",
        "usage_preset": "agent",
    })
    # Budget ~70k raw tokens, native=262144 -> Agent gets 69632 (65536 + 4096), fitting 65612 tokens
    assert ns["apply_context_headroom"](65536, 70000, native_context=262144) == 69632
    assert ns["apply_context_headroom"](65536, 70000, native_context=262144) > 65612

    # Tight budget (~65.8k raw tokens, <1024 spare) stays at 65536 (never exceeds VRAM budget)
    assert ns["apply_context_headroom"](65536, 65800, native_context=262144) == 65536

    # Native-capped 65536 model with generous VRAM budget stays at 65536 x 1 and labels native cap
    capped_entries = [
        ("general.architecture", 8, "llama"),
        ("llama.block_count", 4, 28),
        ("llama.embedding_length", 4, 3072),
        ("llama.context_length", 4, 65536),
        ("llama.attention.head_count", 4, 24),
        ("llama.attention.head_count_kv", 4, 4),
        ("llama.attention.key_length", 4, 128),
        ("llama.attention.value_length", 4, 128),
    ]
    capped_model = _write_synthetic_gguf(tmp_path / "native-64k.gguf", capped_entries, total_size_bytes=int(2.0 * GiB))
    capped = ns["choose_runtime_details"](capped_model, 15.0, 14.5)
    assert capped["context"] == 65536
    assert capped["context_headroom"] == 0
    assert capped["parallel"] == 1
    assert capped["native_context_capped"] is True
    assert "model native context limit" in capped["sizing_summary"]

    # SessionManager persists native_context / native_context_capped and resets on stop
    class _FakeTunnel:
        async def stop(self):
            return None

    store = StateStore(tmp_path / "state.json")
    events = EventBus()
    manager = SessionManager(object(), object(), _FakeTunnel(), store, events)
    payload = {
        "gpu_name": "Tesla T4",
        "filename": "native-64k.gguf",
        "vram_total_gb": 15.0,
        "vram_free_gb": 10.0,
        "context": 65536,
        "parallel": 1,
        "per_slot_context": 65536,
        "native_context": 65536,
        "native_context_capped": True,
        "sizing_summary": capped["sizing_summary"],
    }
    asyncio.run(manager._cli_line("LOCALCOLAB_RESULT=" + json.dumps(payload)))
    session = store.get("session", default={})
    assert session["native_context"] == 65536
    assert session["native_context_capped"] is True

    asyncio.run(manager.stop())
    after = store.get("session", default={})
    assert after["native_context"] is None
    assert after["native_context_capped"] is False
