"""Batch 1 security regression tests for Agent environment secret hygiene (LC-M28)."""

from __future__ import annotations

import http.client
import json
import os
import signal
import socket
import ssl
import sys
import textwrap
import threading
from pathlib import Path
from typing import Any

import pytest

from localcolab.agent import main as agent_main_mod
from localcolab.agent.runtime_info import AgentSubprocessRunner
from localcolab.agent.serving import LlamaServerManager
from localcolab.protocol import (
    CONTROL_SECRET_HEADER,
    ControlAction,
    ControlRequest,
    KvCacheType,
    LlamaServerConfig,
)


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_env_dump_llama_server(tmp_path: Path, env_dump_file: Path) -> tuple[Path, Path]:
    """Create an executable fake `llama-server` that records its inherited environment."""
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"GGUF-fake")

    script_path = tmp_path / "fake-llama-server.py"
    script_body = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import json
        import os
        import signal
        import sys
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from pathlib import Path

        ENV_DUMP_FILE = Path({str(env_dump_file)!r})

        def _parse_arg(flag: str, default: str = "") -> str:
            if flag in sys.argv:
                idx = sys.argv.index(flag)
                if idx + 1 < len(sys.argv):
                    return sys.argv[idx + 1]
            return default

        ENV_DUMP_FILE.write_text(json.dumps(dict(os.environ)), encoding="utf-8")

        port = int(_parse_arg("--port", "8081"))
        host = _parse_arg("--host", "127.0.0.1")

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/health":
                    body = b'{{"status":"ok"}}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:
                return

        server = ThreadingHTTPServer((host, port), Handler)

        def _stop(_signum: int, _frame: object) -> None:
            raise SystemExit(0)

        signal.signal(signal.SIGTERM, _stop)
        signal.signal(signal.SIGINT, _stop)
        try:
            server.serve_forever()
        finally:
            server.server_close()
        """
    )
    script_path.write_text(script_body, encoding="utf-8")
    script_path.chmod(0o755)
    return script_path, model_file


def _post_control(
    *,
    port: int,
    cert_path: Path,
    secret: str,
    action: ControlAction,
    request_id: str,
) -> dict[str, Any]:
    ctx = ssl.create_default_context(cafile=str(cert_path))
    conn = http.client.HTTPSConnection("127.0.0.1", port, context=ctx, timeout=5.0)
    try:
        req = ControlRequest(request_id=request_id, action=action)
        body = req.model_dump_json().encode("utf-8")
        conn.request(
            "POST",
            "/v1/control",
            body=body,
            headers={
                CONTROL_SECRET_HEADER: secret,
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
            },
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        assert resp.status == 200, f"Unexpected status {resp.status}: {raw}"
        return json.loads(raw)
    finally:
        conn.close()


def test_agent_main_pops_control_secret_from_child_environ(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LC-M28: agent.main() must pop LOCALCOLAB_CONTROL_SECRET before spawning children."""
    dummy_secret = "TEST_SECRET_DO_NOT_USE_12345"
    monkeypatch.setenv(agent_main_mod.CONTROL_SECRET_ENV, dummy_secret)

    llama_env_dump = tmp_path / "llama_env.json"
    fake_llama, model_file = _write_env_dump_llama_server(tmp_path, llama_env_dump)

    captured: dict[str, Any] = {}
    orig_server_cls = agent_main_mod.AgentHttpsServer

    class _InspectingAgentHttpsServer(orig_server_cls):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.cert_path = Path(kwargs["cert_path"])
            super().__init__(*args, **kwargs)

        def start(self) -> None:
            super().start()
            captured["port"] = self.port
            captured["env_present_at_start"] = agent_main_mod.CONTROL_SECRET_ENV in os.environ

            def _exercise_and_shutdown() -> None:
                try:
                    # 1. Verify AgentSubprocessRunner child does not inherit secret.
                    sub_res = AgentSubprocessRunner().run(
                        [
                            sys.executable,
                            "-c",
                            "import json, os; print(json.dumps(dict(os.environ)))",
                        ]
                    )
                    captured["subprocess_returncode"] = sub_res.returncode
                    captured["subprocess_env"] = json.loads(sub_res.stdout)

                    # 2. Verify LlamaServerManager child does not inherit secret.
                    llama_port = _pick_free_port()
                    mgr = LlamaServerManager(log_path=tmp_path / "llama.log")
                    cfg = LlamaServerConfig(
                        binary_path=str(fake_llama),
                        model_path=str(model_file),
                        host="127.0.0.1",
                        port=llama_port,
                        alias="test-model",
                        context_length=4096,
                        total_ctx_size=4096,
                        parallel_slots=1,
                        gpu_layers=0,
                        cache_type_k=KvCacheType.F16,
                        cache_type_v=KvCacheType.F16,
                        flash_attn=False,
                        batch_size=512,
                        ubatch_size=128,
                        enable_jinja=True,
                        metrics_enabled=False,
                    )
                    try:
                        mgr.start_server(
                            cfg,
                            max_oom_attempts=1,
                            readiness_timeout=10.0,
                            poll_interval=0.05,
                            verify_tool_calling=False,
                        )
                        captured["llama_env"] = json.loads(
                            llama_env_dump.read_text(encoding="utf-8")
                        )
                    finally:
                        mgr.stop_server()

                    # 3. Verify Agent server still authenticates with the popped secret.
                    captured["health_resp"] = _post_control(
                        port=self.port,
                        cert_path=self.cert_path,
                        secret=dummy_secret,
                        action=ControlAction.HEALTH,
                        request_id="req-health",
                    )
                except BaseException as exc:  # pragma: no cover - surfaced by assertions
                    captured["worker_error"] = exc
                finally:
                    try:
                        captured["shutdown_resp"] = _post_control(
                            port=self.port,
                            cert_path=self.cert_path,
                            secret=dummy_secret,
                            action=ControlAction.SHUTDOWN,
                            request_id="req-shutdown",
                        )
                    except BaseException as exc:  # pragma: no cover
                        captured["shutdown_error"] = exc
                        os.kill(os.getpid(), signal.SIGTERM)

            worker = threading.Thread(target=_exercise_and_shutdown, daemon=True)
            worker.start()
            captured["worker"] = worker

    monkeypatch.setattr(agent_main_mod, "AgentHttpsServer", _InspectingAgentHttpsServer)

    safety_timer = threading.Timer(10.0, os.kill, args=(os.getpid(), signal.SIGTERM))
    safety_timer.daemon = True
    safety_timer.start()
    try:
        rc = agent_main_mod.main(["--serve-loopback", "--port", "0", "--work-dir", str(tmp_path)])
    finally:
        safety_timer.cancel()

    if "worker" in captured:
        captured["worker"].join(timeout=5.0)

    assert rc == 0
    assert "worker_error" not in captured, f"Worker failed: {captured.get('worker_error')!r}"
    assert "shutdown_error" not in captured, f"Shutdown failed: {captured.get('shutdown_error')!r}"

    assert captured["env_present_at_start"] is False
    assert agent_main_mod.CONTROL_SECRET_ENV not in os.environ

    assert captured["subprocess_returncode"] == 0
    sub_env = captured["subprocess_env"]
    assert agent_main_mod.CONTROL_SECRET_ENV not in sub_env
    assert dummy_secret not in json.dumps(sub_env)

    llama_env = captured["llama_env"]
    assert agent_main_mod.CONTROL_SECRET_ENV not in llama_env
    assert dummy_secret not in json.dumps(llama_env)

    assert captured["health_resp"]["ok"] is True
    assert captured["shutdown_resp"]["ok"] is True
