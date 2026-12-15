"""Unit tests for `localcolab.agent.serving`."""

from __future__ import annotations

import ast
import json
import os
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from localcolab.agent.serving import (
    LlamaServerManager,
    build_llama_server_argv,
    compute_next_oom_config,
    detect_oom_in_logs,
    probe_tool_calling,
)
from localcolab.errors import InvalidInputError, OomExhaustedError, ServerStartupError
from localcolab.protocol import (
    KvCacheType,
    LlamaServerConfig,
    LlamaServerState,
)


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_config(
    *,
    binary_path: str = "/tmp/llama-server",
    model_path: str = "/tmp/model.gguf",
    mmproj_path: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8081,
    alias: str = "test-model",
    context_length: int = 8192,
    parallel_slots: int = 4,
    gpu_layers: int = 999,
    cache_type_k: KvCacheType = KvCacheType.F16,
    cache_type_v: KvCacheType = KvCacheType.F16,
    flash_attn: bool = True,
    batch_size: int = 2048,
    ubatch_size: int = 512,
    enable_jinja: bool = True,
    chat_template: str | None = None,
    metrics_enabled: bool = True,
) -> LlamaServerConfig:
    return LlamaServerConfig(
        binary_path=binary_path,
        model_path=model_path,
        mmproj_path=mmproj_path,
        host=host,
        port=port,
        alias=alias,
        context_length=context_length,
        total_ctx_size=context_length * parallel_slots,
        parallel_slots=parallel_slots,
        gpu_layers=gpu_layers,
        cache_type_k=cache_type_k,
        cache_type_v=cache_type_v,
        flash_attn=flash_attn,
        batch_size=batch_size,
        ubatch_size=ubatch_size,
        enable_jinja=enable_jinja,
        chat_template=chat_template,
        metrics_enabled=metrics_enabled,
    )


def _write_fake_llama_server(
    tmp_path: Path,
    *,
    mode: str,
    record_file: Path,
    counter_file: Path | None = None,
) -> tuple[Path, Path]:
    """Create an executable Python script mimicking `llama-server` and a dummy GGUF file."""
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"GGUF-fake")

    script_path = tmp_path / "fake-llama-server.py"
    counter_path_repr = repr(str(counter_file)) if counter_file is not None else "None"
    script_body = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import json
        import signal
        import sys
        import time
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from pathlib import Path

        MODE = {mode!r}
        RECORD_FILE = Path({str(record_file)!r})
        COUNTER_FILE = {counter_path_repr}

        def _parse_arg(flag: str, default: str = "") -> str:
            if flag in sys.argv:
                idx = sys.argv.index(flag)
                if idx + 1 < len(sys.argv):
                    return sys.argv[idx + 1]
            return default

        def _next_attempt() -> int:
            if COUNTER_FILE is None:
                return 1
            p = Path(COUNTER_FILE)
            count = int(p.read_text()) if p.exists() else 0
            count += 1
            p.write_text(str(count))
            return count

        with RECORD_FILE.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(sys.argv[1:]) + "\\n")

        attempt = _next_attempt()

        if MODE == "always_oom":
            print(
                "ggml_backend_cuda_buffer_type_alloc_buffer: failed to allocate 4096 MiB",
                flush=True,
            )
            print("CUDA error: out of memory", flush=True)
            sys.exit(1)

        if MODE == "non_oom_fail":
            print("error: invalid GGUF file magic header", flush=True)
            sys.exit(2)

        if MODE == "oom_until_q8_single":
            parallel = int(_parse_arg("--parallel", "1"))
            cache_k = _parse_arg("--cache-type-k", "f16")
            if parallel > 1 or cache_k == "f16":
                print("cudaMalloc failed: insufficient VRAM for KV cache", flush=True)
                sys.exit(1)

        if MODE == "hang_forever":
            print("starting slow initialization...", flush=True)
            while True:
                time.sleep(0.2)

        if MODE == "ignore_sigterm":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)

        host = _parse_arg("--host", "127.0.0.1")
        port = int(_parse_arg("--port", "8081"))
        state = {{"health_calls": 0}}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                if self.path == "/health":
                    state["health_calls"] += 1
                    if MODE == "delayed_ready" and state["health_calls"] < 2:
                        err_payload = {{"error": {{"message": "Loading model"}}}}
                        body = json.dumps(err_payload).encode("utf-8")
                        self.send_response(503)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    body = json.dumps({{"status": "ok"}}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                has_tools = bool(req.get("tools"))

                if MODE == "chat_500" or (MODE == "tool_unsupported" and has_tools):
                    err_body = {{"error": {{"message": "tools are not supported"}}}}
                    body = json.dumps(err_body).encode("utf-8")
                    status_code = 400 if has_tools and MODE == "tool_unsupported" else 500
                    self.send_response(status_code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                message = {{"role": "assistant", "content": "OK"}}
                if has_tools:
                    message = {{
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {{
                                "id": "call_1",
                                "type": "function",
                                "function": {{"name": "echo", "arguments": '{{"text": "ping"}}'}},
                            }}
                        ],
                    }}
                resp_payload = {{
                    "id": "cmpl-1",
                    "choices": [{{"index": 0, "message": message}}],
                }}
                body = json.dumps(resp_payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer((host, port), Handler)
        print(f"llama-server listening on {{host}}:{{port}} (attempt={{attempt}})", flush=True)
        try:
            server.serve_forever()
        finally:
            server.server_close()
        """
    )
    script_path.write_text(script_body, encoding="utf-8")
    os.chmod(script_path, 0o755)
    return script_path, model_file


def _is_pid_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_serving_module_respects_agent_bundle_import_boundary() -> None:
    serving_path = (
        Path(__file__).resolve().parents[2] / "src" / "localcolab" / "agent" / "serving.py"
    )
    tree = ast.parse(serving_path.read_text(encoding="utf-8"))
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_modules.append(node.module)

    for mod in imported_modules:
        if mod.startswith("localcolab"):
            assert mod in {
                "localcolab",
                "localcolab.errors",
                "localcolab.models",
                "localcolab.protocol",
            } or mod.startswith("localcolab.agent."), f"Disallowed bundle import: {mod}"


def test_build_llama_server_argv_flags_and_loopback_enforcement() -> None:
    cfg = _make_config(
        binary_path="/opt/llama/llama-server",
        model_path="/models/qwen.gguf",
        mmproj_path="/models/mmproj.gguf",
        host="127.0.0.1",
        port=8091,
        alias="qwen-7b",
        context_length=4096,
        parallel_slots=2,
        gpu_layers=99,
        cache_type_k=KvCacheType.Q8_0,
        cache_type_v=KvCacheType.Q4_0,
        flash_attn=True,
        batch_size=1024,
        ubatch_size=256,
        enable_jinja=True,
        chat_template="chatml",
        metrics_enabled=True,
    )
    argv = build_llama_server_argv(cfg)
    assert argv == [
        "/opt/llama/llama-server",
        "--model",
        "/models/qwen.gguf",
        "--host",
        "127.0.0.1",
        "--port",
        "8091",
        "--alias",
        "qwen-7b",
        "--ctx-size",
        "8192",
        "--parallel",
        "2",
        "--n-gpu-layers",
        "99",
        "--batch-size",
        "1024",
        "--ubatch-size",
        "256",
        "--cache-type-k",
        "q8_0",
        "--cache-type-v",
        "q4_0",
        "--flash-attn",
        "on",
        "--mmproj",
        "/models/mmproj.gguf",
        "--jinja",
        "--chat-template",
        "chatml",
        "--metrics",
        "--slots",
    ]

    ipv6_cfg = _make_config(
        host="::1",
        flash_attn=False,
        enable_jinja=False,
        metrics_enabled=False,
    )
    ipv6_argv = build_llama_server_argv(ipv6_cfg)
    assert "--host" in ipv6_argv
    assert ipv6_argv[ipv6_argv.index("--host") + 1] == "::1"
    assert ipv6_argv[ipv6_argv.index("--flash-attn") + 1] == "off"
    assert "--jinja" not in ipv6_argv
    assert "--metrics" not in ipv6_argv
    assert "--slots" not in ipv6_argv
    assert "--mmproj" not in ipv6_argv
    assert "--chat-template" not in ipv6_argv

    for bad_host in ("192.168.1.5", "10.0.0.1", "example.com", "localhost"):
        with pytest.raises(InvalidInputError):
            build_llama_server_argv(_make_config(host=bad_host))


@pytest.mark.parametrize(
    ("log_line", "expected"),
    [
        ("cudaMalloc failed: out of memory", True),
        ("CUDA Error: Out Of Memory when allocating tensor", True),
        ("ggml_backend_cuda_buffer_type_alloc_buffer: error", True),
        ("Failed to allocate KV cache buffer", True),
        ("Insufficient VRAM on device 0", True),
        ("Not enough memory to load model weights", True),
        ("llama-server listening on 127.0.0.1:8081", False),
        ("error: failed to open GGUF file", False),
        ("", False),
    ],
)
def test_detect_oom_in_logs(log_line: str, expected: bool) -> None:
    assert detect_oom_in_logs(log_line) is expected


def test_compute_next_oom_config_strict_order() -> None:
    cfg = _make_config(
        context_length=8192,
        parallel_slots=4,
        cache_type_k=KvCacheType.F16,
        cache_type_v=KvCacheType.F16,
        flash_attn=False,
        batch_size=2048,
        ubatch_size=512,
    )

    actions: list[str] = []
    configs: list[LlamaServerConfig] = []
    attempt = 1
    current = cfg
    while True:
        nxt = compute_next_oom_config(current, attempt=attempt)
        if nxt is None:
            break
        current, step = nxt
        assert step.attempt == attempt
        actions.append(step.action)
        configs.append(current)
        attempt += 1

    # 1) Parallelism reduces FIRST (4 -> 2 -> 1), keeping context_length untouched at 8192.
    assert actions[0] == "reduce_parallel_slots"
    assert configs[0].parallel_slots == 2
    assert configs[0].total_ctx_size == 16384
    assert configs[0].context_length == 8192
    assert configs[0].cache_type_k == KvCacheType.F16

    assert actions[1] == "reduce_parallel_slots"
    assert configs[1].parallel_slots == 1
    assert configs[1].total_ctx_size == 8192
    assert configs[1].context_length == 8192
    assert configs[1].cache_type_k == KvCacheType.F16

    # 2) KV-cache quantization (f16 -> q8_0 -> q4_0) with flash_attn=True next.
    assert actions[2] == "quantize_kv_cache"
    assert configs[2].cache_type_k == KvCacheType.Q8_0
    assert configs[2].cache_type_v == KvCacheType.Q8_0
    assert configs[2].flash_attn is True
    assert configs[2].context_length == 8192

    assert actions[3] == "quantize_kv_cache"
    assert configs[3].cache_type_k == KvCacheType.Q4_0
    assert configs[3].cache_type_v == KvCacheType.Q4_0
    assert configs[3].flash_attn is True
    assert configs[3].context_length == 8192

    # 3) Batch reduction (2048/512 -> 1024/256 -> 512/256) before context reduction.
    assert actions[4] == "reduce_batch_size"
    assert configs[4].batch_size == 1024
    assert configs[4].ubatch_size == 256
    assert configs[4].context_length == 8192

    assert actions[5] == "reduce_batch_size"
    assert configs[5].batch_size == 512
    assert configs[5].ubatch_size == 256
    assert configs[5].context_length == 8192

    # 4) Context length reduces LAST (8192 -> 4096 -> 2048).
    assert actions[6] == "reduce_context_length"
    assert configs[6].context_length == 4096
    assert configs[6].total_ctx_size == 4096

    assert actions[7] == "reduce_context_length"
    assert configs[7].context_length == 2048
    assert configs[7].total_ctx_size == 2048

    assert len(actions) == 8
    assert compute_next_oom_config(current, attempt=9) is None
    assert compute_next_oom_config(cfg, attempt=6, max_attempts=5) is None


def test_manager_happy_path_flags_probe_and_stop(tmp_path: Path) -> None:
    record_file = tmp_path / "launches.jsonl"
    script_path, model_file = _write_fake_llama_server(
        tmp_path,
        mode="delayed_ready",
        record_file=record_file,
    )
    port = _pick_free_port()
    cfg = _make_config(
        binary_path=str(script_path),
        model_path=str(model_file),
        mmproj_path=str(model_file),
        port=port,
        alias="happy-model",
        enable_jinja=True,
        chat_template="chatml",
        metrics_enabled=True,
    )

    manager = LlamaServerManager(log_dir=tmp_path)
    try:
        status = manager.start_server(
            cfg,
            readiness_timeout=10.0,
            poll_interval=0.05,
            verify_tool_calling=True,
        )
        assert status.state == LlamaServerState.READY
        assert status.pid is not None
        pid = status.pid
        assert _is_pid_running(pid)
        assert status.port == port
        assert status.oom_detected is False
        assert status.recovery_steps == []
        assert status.tool_calling is not None
        assert status.tool_calling.attempted is True
        assert status.tool_calling.supported is True
        assert status.tool_calling.warning is None
        assert status.log_path == str(tmp_path / "llama-server.log")
        assert any("listening on 127.0.0.1" in line for line in status.recent_logs)

        launches = [
            json.loads(line) for line in record_file.read_text(encoding="utf-8").splitlines()
        ]
        assert len(launches) == 1
        argv = launches[0]
        assert "--jinja" in argv
        assert "--metrics" in argv
        assert "--slots" in argv
        assert "--mmproj" in argv
        assert "--chat-template" in argv

        live_status = manager.get_status()
        assert live_status.state == LlamaServerState.READY
        assert live_status.pid == pid
    finally:
        stopped = manager.stop_server(timeout=3.0)

    assert stopped.state == LlamaServerState.STOPPED
    assert stopped.pid is None
    time.sleep(0.05)
    assert not _is_pid_running(pid)


def test_manager_oom_recovery_reduces_parallel_before_kv(tmp_path: Path) -> None:
    record_file = tmp_path / "launches.jsonl"
    counter_file = tmp_path / "counter.txt"
    script_path, model_file = _write_fake_llama_server(
        tmp_path,
        mode="oom_until_q8_single",
        record_file=record_file,
        counter_file=counter_file,
    )
    port = _pick_free_port()
    cfg = _make_config(
        binary_path=str(script_path),
        model_path=str(model_file),
        port=port,
        context_length=4096,
        parallel_slots=4,
        cache_type_k=KvCacheType.F16,
        cache_type_v=KvCacheType.F16,
    )

    manager = LlamaServerManager(log_dir=tmp_path)
    try:
        status = manager.start_server(
            cfg,
            max_oom_attempts=5,
            readiness_timeout=10.0,
            poll_interval=0.05,
            verify_tool_calling=True,
        )
        assert status.state == LlamaServerState.READY
        assert status.oom_detected is True
        assert status.active_config is not None
        assert status.active_config.parallel_slots == 1
        assert status.active_config.cache_type_k == KvCacheType.Q8_0
        assert status.active_config.cache_type_v == KvCacheType.Q8_0
        assert status.active_config.context_length == 4096
        assert [s.action for s in status.recovery_steps] == [
            "reduce_parallel_slots",
            "reduce_parallel_slots",
            "quantize_kv_cache",
        ]
    finally:
        manager.stop_server(timeout=3.0)


def test_manager_oom_exhausted_raises_bounded_error(tmp_path: Path) -> None:
    record_file = tmp_path / "launches.jsonl"
    script_path, model_file = _write_fake_llama_server(
        tmp_path,
        mode="always_oom",
        record_file=record_file,
    )
    cfg = _make_config(
        binary_path=str(script_path),
        model_path=str(model_file),
        port=_pick_free_port(),
        parallel_slots=4,
    )

    manager = LlamaServerManager(log_dir=tmp_path)
    with pytest.raises(OomExhaustedError) as exc_info:
        manager.start_server(
            cfg,
            max_oom_attempts=3,
            readiness_timeout=5.0,
            poll_interval=0.05,
        )

    assert exc_info.value.recovery_attempted is not None
    assert "reduce_parallel_slots" in exc_info.value.recovery_attempted
    launches = record_file.read_text(encoding="utf-8").splitlines()
    # 1 initial launch + 3 recovery retries = 4 total attempts.
    assert len(launches) == 4
    status = manager.get_status()
    assert status.state == LlamaServerState.OOM
    assert status.oom_detected is True
    assert len(status.recovery_steps) == 3


def test_manager_non_oom_failure_does_not_retry(tmp_path: Path) -> None:
    record_file = tmp_path / "launches.jsonl"
    script_path, model_file = _write_fake_llama_server(
        tmp_path,
        mode="non_oom_fail",
        record_file=record_file,
    )
    cfg = _make_config(
        binary_path=str(script_path),
        model_path=str(model_file),
        port=_pick_free_port(),
    )

    manager = LlamaServerManager(log_dir=tmp_path)
    with pytest.raises(ServerStartupError):
        manager.start_server(
            cfg,
            max_oom_attempts=5,
            readiness_timeout=5.0,
            poll_interval=0.05,
        )

    launches = record_file.read_text(encoding="utf-8").splitlines()
    assert len(launches) == 1
    assert manager.get_status().state == LlamaServerState.FAILED


def test_manager_tool_calling_failure_warns_without_blocking_when_chat_works(
    tmp_path: Path,
) -> None:
    record_file = tmp_path / "launches.jsonl"
    script_path, model_file = _write_fake_llama_server(
        tmp_path,
        mode="tool_unsupported",
        record_file=record_file,
    )
    port = _pick_free_port()
    cfg = _make_config(
        binary_path=str(script_path),
        model_path=str(model_file),
        port=port,
    )

    manager = LlamaServerManager(log_dir=tmp_path)
    try:
        status = manager.start_server(
            cfg,
            readiness_timeout=10.0,
            poll_interval=0.05,
            verify_tool_calling=True,
        )
        assert status.state == LlamaServerState.READY
        assert status.tool_calling is not None
        assert status.tool_calling.attempted is True
        assert status.tool_calling.supported is False
        assert status.tool_calling.warning is not None
        assert "basic chat" in status.tool_calling.warning.lower()

        direct_probe = probe_tool_calling("127.0.0.1", port, model_alias="test-model")
        assert direct_probe.attempted is True
        assert direct_probe.supported is False
        assert direct_probe.warning is not None
    finally:
        manager.stop_server(timeout=3.0)


def test_manager_basic_chat_failure_blocks_startup(tmp_path: Path) -> None:
    record_file = tmp_path / "launches.jsonl"
    script_path, model_file = _write_fake_llama_server(
        tmp_path,
        mode="chat_500",
        record_file=record_file,
    )
    cfg = _make_config(
        binary_path=str(script_path),
        model_path=str(model_file),
        port=_pick_free_port(),
    )

    manager = LlamaServerManager(log_dir=tmp_path)
    with pytest.raises(ServerStartupError):
        manager.start_server(
            cfg,
            readiness_timeout=10.0,
            poll_interval=0.05,
            verify_tool_calling=True,
        )

    assert manager.get_status().state == LlamaServerState.FAILED
    assert manager.get_status().pid is None


def test_manager_readiness_timeout_stops_process_and_raises(tmp_path: Path) -> None:
    record_file = tmp_path / "launches.jsonl"
    script_path, model_file = _write_fake_llama_server(
        tmp_path,
        mode="hang_forever",
        record_file=record_file,
    )
    cfg = _make_config(
        binary_path=str(script_path),
        model_path=str(model_file),
        port=_pick_free_port(),
    )

    manager = LlamaServerManager(log_dir=tmp_path)
    with pytest.raises(ServerStartupError, match="did not become ready"):
        manager.start_server(
            cfg,
            readiness_timeout=0.35,
            poll_interval=0.05,
            verify_tool_calling=False,
        )

    assert manager.get_status().state == LlamaServerState.FAILED
    assert manager.get_status().pid is None


def test_manager_stop_server_escalates_to_sigkill_for_exact_pid(tmp_path: Path) -> None:
    record_file = tmp_path / "launches.jsonl"
    script_path, model_file = _write_fake_llama_server(
        tmp_path,
        mode="ignore_sigterm",
        record_file=record_file,
    )
    cfg = _make_config(
        binary_path=str(script_path),
        model_path=str(model_file),
        port=_pick_free_port(),
    )

    # Also keep an unrelated sleep process running to prove stop_server only touches its own PID.
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"])
    manager = LlamaServerManager(log_dir=tmp_path)
    try:
        status = manager.start_server(
            cfg,
            readiness_timeout=10.0,
            poll_interval=0.05,
            verify_tool_calling=False,
        )
        assert status.pid is not None
        llama_pid = status.pid
        assert _is_pid_running(llama_pid)

        stopped = manager.stop_server(timeout=0.3)
        assert stopped.state == LlamaServerState.STOPPED
        assert stopped.pid is None
        time.sleep(0.05)
        assert not _is_pid_running(llama_pid)
        assert unrelated.poll() is None
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=3.0)


def test_manager_validates_missing_binary_and_model(tmp_path: Path) -> None:
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"GGUF")
    binary_file = tmp_path / "llama-server"
    binary_file.write_text("#!/bin/sh\n", encoding="utf-8")

    manager = LlamaServerManager(log_dir=tmp_path)
    with pytest.raises(ServerStartupError, match="binary not found"):
        manager.start_server(
            _make_config(
                binary_path=str(tmp_path / "missing-bin"),
                model_path=str(model_file),
            )
        )

    with pytest.raises(ServerStartupError, match="model file not found"):
        manager.start_server(
            _make_config(
                binary_path=str(binary_file),
                model_path=str(tmp_path / "missing.gguf"),
            )
        )
