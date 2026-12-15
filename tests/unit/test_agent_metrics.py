"""Unit tests for in-Colab Agent GPU/VRAM metrics, slot probing, and redacted logs."""

from __future__ import annotations

import json
import subprocess
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from localcolab.agent.main import build_control_handler
from localcolab.agent.metrics import (
    collect_agent_metrics,
    collect_gpu_vram,
    probe_llama_server_slots,
    read_remote_logs,
)
from localcolab.agent.serving import LlamaServerManager
from localcolab.agent.transfer_server import (
    AgentHttpsServer,
    generate_ephemeral_loopback_cert,
)
from localcolab.models import CommandResult
from localcolab.protocol import (
    LlamaServerConfig,
    LlamaServerState,
    LlamaServerStatus,
    MetricQuality,
    generate_control_secret,
)
from localcolab.ssh_forward import AgentHttpsClient


class _FakeRunner:
    def __init__(self, outcome: CommandResult | Exception) -> None:
        self._outcome = outcome

    def run(
        self,
        args: Sequence[str],
        *,
        input_text: str | None = None,
        timeout: float | None = None,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        _ = (args, input_text, timeout, env)
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


@contextmanager
def _mock_llama_http(
    *,
    health_status: int = 200,
    slots_status: int = 200,
    slots_body: Any = None,
) -> Iterator[int]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def do_GET(self) -> None:
            if self.path == "/health":
                self.send_response(health_status)
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')
                return
            if self.path == "/slots":
                self.send_response(slots_status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                if isinstance(slots_body, (bytes, bytearray)):
                    self.wfile.write(slots_body)
                else:
                    self.wfile.write(json.dumps(slots_body).encode("utf-8"))
                return
            self.send_response(HTTPStatus.NOT_FOUND)
            self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield int(server.server_address[1])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_collect_gpu_vram_measured_and_unavailable_cases() -> None:
    good_runner = _FakeRunner(
        CommandResult(
            args=("nvidia-smi",),
            returncode=0,
            stdout="Tesla T4, 15360, 4120, 11240\n",
            stderr="",
        )
    )
    name, total, used, free, quality = collect_gpu_vram(runner=good_runner)
    assert (name, total, used, free, quality) == (
        "Tesla T4",
        15360,
        4120,
        11240,
        MetricQuality.MEASURED,
    )

    for bad_outcome in (
        FileNotFoundError("nvidia-smi missing"),
        subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=10.0),
        CommandResult(args=("nvidia-smi",), returncode=1, stdout="", stderr="NVIDIA-SMI failed"),
        CommandResult(args=("nvidia-smi",), returncode=0, stdout="", stderr=""),
        CommandResult(args=("nvidia-smi",), returncode=0, stdout="Tesla T4, 15360\n", stderr=""),
        CommandResult(
            args=("nvidia-smi",),
            returncode=0,
            stdout="Tesla T4, [N/A], 100, 200\n",
            stderr="",
        ),
    ):
        res = collect_gpu_vram(runner=_FakeRunner(bad_outcome))
        assert res == (None, None, None, None, MetricQuality.UNAVAILABLE)


def test_probe_llama_server_slots_cases() -> None:
    with _mock_llama_http(
        health_status=200,
        slots_status=200,
        slots_body=[
            {"id": 0, "is_processing": True},
            {"id": 1, "is_processing": False},
            {"id": 2, "state": 0},
            {"id": 3, "state": 2},
        ],
    ) as port:
        assert probe_llama_server_slots("127.0.0.1", port) == (True, 2, 2)

    with _mock_llama_http(health_status=503, slots_status=200, slots_body=[]) as port:
        assert probe_llama_server_slots("127.0.0.1", port) == (False, None, None)

    with _mock_llama_http(health_status=200, slots_status=404, slots_body=b"not found") as port:
        assert probe_llama_server_slots("127.0.0.1", port) == (True, None, None)

    # Non-loopback host is refused
    assert probe_llama_server_slots("0.0.0.0", 8081) == (False, None, None)


def test_collect_agent_metrics_combines_vram_and_server_status(tmp_path: Path) -> None:
    manager = LlamaServerManager(log_dir=tmp_path)
    runner = _FakeRunner(
        CommandResult(
            args=("nvidia-smi",),
            returncode=0,
            stdout="Tesla T4, 15360, 2048, 13312\n",
            stderr="",
        )
    )

    stopped_metrics = collect_agent_metrics(manager, runner=runner)
    assert stopped_metrics.vram_quality == MetricQuality.MEASURED
    assert stopped_metrics.vram_used_mib == 2048
    assert stopped_metrics.llama_server_state == "stopped"
    assert stopped_metrics.llama_server_healthy is False
    assert stopped_metrics.llama_slots_active is None

    with _mock_llama_http(
        health_status=200,
        slots_status=200,
        slots_body=[{"id": 0, "is_processing": True}, {"id": 1, "is_processing": False}],
    ) as port:
        cfg = LlamaServerConfig(
            binary_path="/bin/llama-server",
            model_path="/models/m.gguf",
            port=port,
            alias="org/model",
            context_length=4096,
            total_ctx_size=8192,
            parallel_slots=2,
        )
        manager.get_status = lambda: LlamaServerStatus(  # type: ignore[method-assign]
            state=LlamaServerState.READY,
            pid=4321,
            host="127.0.0.1",
            port=port,
            active_config=cfg,
        )
        ready_metrics = collect_agent_metrics(manager, runner=runner)
        assert ready_metrics.llama_server_state == "ready"
        assert ready_metrics.llama_server_pid == 4321
        assert ready_metrics.llama_server_healthy is True
        assert ready_metrics.llama_slots_active == 1
        assert ready_metrics.llama_slots_idle == 1


def test_read_remote_logs_redacts_secrets_and_respects_sources(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    server_log = work_dir / "llama-server.log"

    (work_dir / "agent.stdout.log").write_text(
        "2026-12-13T04:00:00Z Agent ready\n"
        "X-LocalColab-Control-Secret: super_secret_ctrl_val\n"
        "Authorization: Bearer top_bearer_token_val\n",
        encoding="utf-8",
    )
    (work_dir / "agent.stderr.log").write_text(
        "warn hf_AbCdEfGhIjKlMnOpQr api_key=my_secret_api_key_value\n",
        encoding="utf-8",
    )
    server_log.write_text(
        "2026-12-13T04:01:00Z llama-server listening token=lc_sk_abcdefghijkl1234\n"
        "slot 0 prompt done\n",
        encoding="utf-8",
    )

    entries = read_remote_logs(work_dir, server_log, max_lines=50)
    assert len(entries) == 6
    assert [e.source for e in entries[:4]] == ["agent", "agent", "agent", "agent"]
    assert [e.source for e in entries[4:]] == ["llama-server", "llama-server"]
    assert entries[0].timestamp == "2026-12-13T04:00:00Z"
    assert entries[0].message == "Agent ready"

    joined = "\n".join(e.message for e in entries)
    for leaked in (
        "super_secret_ctrl_val",
        "top_bearer_token_val",
        "hf_AbCdEfGhIjKlMnOpQr",
        "my_secret_api_key_value",
        "lc_sk_abcdefghijkl1234",
    ):
        assert leaked not in joined
    assert "[REDACTED]" in joined

    capped = read_remote_logs(work_dir, server_log, max_lines=3)
    assert len(capped) == 3


def test_agent_handler_collect_metrics_and_get_logs_round_trip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work_dir = tmp_path / "agent_work"
    work_dir.mkdir(parents=True)
    builds_dir = work_dir / "builds"
    (work_dir / "agent.stdout.log").write_text("2026-12-13T04:05:00Z booted\n", encoding="utf-8")
    (work_dir / "llama-server.log").write_text("listening on 127.0.0.1:8081\n", encoding="utf-8")

    monkeypatch.setattr(
        "localcolab.agent.metrics.collect_gpu_vram",
        lambda runner=None: ("Tesla T4", 15360, 1024, 14336, MetricQuality.MEASURED),
    )

    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(work_dir / "certs")
    secret = generate_control_secret()
    shutdown_event = threading.Event()
    handler = build_control_handler(
        work_dir=work_dir,
        builds_dir=builds_dir,
        shutdown_event=shutdown_event,
        allow_non_colab_for_tests=True,
    )

    with AgentHttpsServer(
        control_secret=secret,
        builds_dir=builds_dir,
        cert_path=cert_path,
        key_path=key_path,
        control_handler=handler,
        host="127.0.0.1",
        port=0,
    ) as server:
        client = AgentHttpsClient(
            port=server.port,
            control_secret=secret,
            server_cert_pem=cert_pem,
        )
        metrics = client.collect_metrics()
        assert metrics.gpu_name == "Tesla T4"
        assert metrics.vram_used_mib == 1024
        assert metrics.vram_quality == MetricQuality.MEASURED

        logs = client.get_logs(max_lines=20)
        assert len(logs) == 2
        assert logs[0].source == "agent"
        assert logs[1].source == "llama-server"
