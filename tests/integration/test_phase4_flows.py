"""End-to-end Phase 4 integration tests.

All tests wire the real combined stack (`cli.app` via `CliRunner` with
`gateway_enabled=True`, `ServeOrchestrator.run_phase4`, `LocalApiGateway`,
`verify_gateway_readiness`, `InferenceTunnel` / `SshLoopbackForwarder`,
`SessionLifecycle`, `ColabCliAdapter`, `BuildCacheStore`, `AgentDeployer`,
`AgentHttpsServer`, `AgentHttpsClient`, `DownloadJobManager`, and
`LlamaServerManager`) using only local `127.0.0.1` servers and isolated
`tmp_path` directories. Zero live Colab CLI calls and zero external network
calls are made.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import io
import json
import os
import platform
import shutil
import signal
import socket
import stat
import subprocess
import sys
import textwrap
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import localcolab.cli as cli_module
from localcolab.agent.build_llama import package_llama_build
from localcolab.agent.main import build_control_handler
from localcolab.agent.transfer_server import (
    AgentHttpsServer,
    generate_ephemeral_loopback_cert,
)
from localcolab.agent_bundle import AgentDeployer
from localcolab.cache import BuildCacheStore
from localcolab.cli import CliRuntime, app
from localcolab.colab_cli import ColabCliAdapter
from localcolab.config import LocalColabConfig
from localcolab.gateway import LocalApiGateway
from localcolab.huggingface import HfHttpClient, UrllibHfHttpClient
from localcolab.lifecycle import SessionLifecycle
from localcolab.logging import SecretRegistry, configure_logging
from localcolab.models import (
    AuthMode,
    ColabSessionInfo,
    CommandResult,
    SessionRecord,
    SessionStatus,
)
from localcolab.protocol import (
    PINNED_LLAMA_CPP_COMMIT,
    BuildProfile,
    GatewayConfig,
    generate_api_key,
    generate_control_secret,
)
from localcolab.serve_orchestrator import (
    ActiveGatewaySession,
    AgentSessionHandle,
    ServeOrchestrator,
)
from localcolab.ssh_forward import AgentHttpsClient, InferenceTunnel, open_inference_tunnel
from localcolab.state import SessionStore

cli_runner = CliRunner()


# ---------------------------------------------------------------------------
# Fake Hugging Face Hub on 127.0.0.1
# ---------------------------------------------------------------------------


@dataclass
class FakeHfRepoFile:
    """Single file served by the local fake Hugging Face Hub."""

    path: str
    content: bytes
    reported_size: int | None = None
    sha256: str | None = None
    include_lfs: bool = True

    def resolved_sha256(self) -> str:
        if self.sha256 is not None:
            return self.sha256
        return hashlib.sha256(self.content).hexdigest()

    def resolved_size(self) -> int:
        if self.reported_size is not None:
            return self.reported_size
        return len(self.content)


@dataclass
class FakeHfHub:
    """In-process fake Hugging Face Hub bound strictly to `127.0.0.1`."""

    server: ThreadingHTTPServer
    base_url: str
    repos: dict[str, dict[str, Any]] = field(default_factory=dict)
    required_token: str | None = None
    requests: list[tuple[str, str, str | None]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add_repo(
        self,
        repo_id: str,
        *,
        revision: str = "main",
        files: Sequence[FakeHfRepoFile],
        config_json: dict[str, Any] | None = None,
        tokenizer_config_json: dict[str, Any] | None = None,
        private: bool = False,
        gated: bool = False,
        commit_sha: str = "a" * 40,
    ) -> None:
        self.repos[repo_id] = {
            "revision": revision,
            "files": {f.path: f for f in files},
            "config_json": config_json,
            "tokenizer_config_json": tokenizer_config_json,
            "private": private,
            "gated": gated,
            "commit_sha": commit_sha,
        }


@contextlib.contextmanager
def _running_fake_hf_hub(
    monkeypatch: pytest.MonkeyPatch,
    *,
    required_token: str | None = None,
) -> Iterator[FakeHfHub]:
    hub = FakeHfHub(
        server=None,  # type: ignore[arg-type]
        base_url="",
        required_token=required_token,
    )

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            auth_header = self.headers.get("Authorization")
            with hub.lock:
                hub.requests.append(("GET", path, auth_header))
                expected_token = hub.required_token

            if expected_token is not None and auth_header != f"Bearer {expected_token}":
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Invalid or missing token"})
                return

            if path.startswith("/api/models/"):
                rest = path[len("/api/models/") :]
                if "/tree/" in rest:
                    repo_id, rev_enc = rest.split("/tree/", 1)
                    rev = urllib.parse.unquote(rev_enc)
                    repo = hub.repos.get(repo_id)
                    if repo is None or repo["revision"] != rev:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                        return
                    entries: list[dict[str, Any]] = []
                    for f in repo["files"].values():
                        item: dict[str, Any] = {
                            "type": "file",
                            "path": f.path,
                            "size": f.resolved_size(),
                        }
                        if f.include_lfs:
                            item["lfs"] = {
                                "size": f.resolved_size(),
                                "oid": f.resolved_sha256(),
                            }
                        entries.append(item)
                    if repo["config_json"] is not None:
                        entries.append({"type": "file", "path": "config.json", "size": 256})
                    if repo["tokenizer_config_json"] is not None:
                        entries.append(
                            {"type": "file", "path": "tokenizer_config.json", "size": 256}
                        )
                    self._send_json(HTTPStatus.OK, entries)
                    return

                repo = hub.repos.get(rest)
                if repo is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "id": rest,
                        "sha": repo["commit_sha"],
                        "private": repo["private"],
                        "gated": repo["gated"],
                    },
                )
                return

            if "/resolve/" in path:
                repo_part, after_resolve = path.lstrip("/").split("/resolve/", 1)
                rev_enc, file_enc = after_resolve.split("/", 1)
                rev = urllib.parse.unquote(rev_enc)
                file_path = urllib.parse.unquote(file_enc)
                repo = hub.repos.get(repo_part)
                if repo is None or repo["revision"] != rev:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                    return

                if file_path == "config.json" and repo["config_json"] is not None:
                    self._send_json(HTTPStatus.OK, repo["config_json"])
                    return
                if (
                    file_path == "tokenizer_config.json"
                    and repo["tokenizer_config_json"] is not None
                ):
                    self._send_json(HTTPStatus.OK, repo["tokenizer_config_json"])
                    return

                file_entry: FakeHfRepoFile | None = repo["files"].get(file_path)
                if file_entry is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                    return

                data = file_entry.content
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown route"})

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    hub.server = httpd
    host, port = httpd.server_address[:2]
    hub.base_url = f"http://{host}:{port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    orig_urlopen = urllib.request.urlopen

    def _local_only_urlopen(url: Any, *args: Any, **kwargs: Any) -> Any:
        raw_url = url.full_url if isinstance(url, urllib.request.Request) else str(url)
        split = urllib.parse.urlsplit(raw_url)
        if split.hostname in {"huggingface.co", "www.huggingface.co", "hf.co"}:
            rewritten = f"{hub.base_url}{split.path}"
            if split.query:
                rewritten = f"{rewritten}?{split.query}"
            if isinstance(url, urllib.request.Request):
                headers = dict(url.header_items())
                req = urllib.request.Request(
                    rewritten,
                    data=url.data,
                    headers=headers,
                    method=url.get_method(),
                )
                return orig_urlopen(req, *args, **kwargs)
            return orig_urlopen(rewritten, *args, **kwargs)
        if split.hostname in {"127.0.0.1", "::1", "localhost"}:
            return orig_urlopen(url, *args, **kwargs)
        raise AssertionError(f"Blocked unexpected external network call to {raw_url!r}")

    monkeypatch.setattr(urllib.request, "urlopen", _local_only_urlopen)

    try:
        yield hub
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5.0)


class LocalHfHttpClient(HfHttpClient):
    """`HfHttpClient` routing `https://huggingface.co` calls to the local fake Hub."""

    def __init__(self, hub: FakeHfHub) -> None:
        self._hub = hub
        self._inner = UrllibHfHttpClient(timeout=10.0)

    def get_json(self, url: str, *, token: str | None = None) -> tuple[int, Any, dict[str, str]]:
        split = urllib.parse.urlsplit(url)
        assert split.hostname in {"huggingface.co", "www.huggingface.co", "hf.co", "127.0.0.1"}, (
            f"Unexpected HF API host: {url!r}"
        )
        local_url = f"{self._hub.base_url}{split.path}"
        if split.query:
            local_url = f"{local_url}?{split.query}"
        return self._inner.get_json(local_url, token=token)


# ---------------------------------------------------------------------------
# Fake runtime tools & OpenAI-compatible fake `llama-server`
# ---------------------------------------------------------------------------


def _install_fake_runtime_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    initial_gpu: str = "T4",
) -> Path:
    """Install fake `nvidia-smi`, `nvcc`, and `ldd` scripts on `PATH`."""
    bin_dir = tmp_path / "fake_runtime_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    gpu_state_file = tmp_path / "active_gpu_tier.txt"
    gpu_state_file.write_text(initial_gpu, encoding="utf-8")

    nvidia_smi = bin_dir / "nvidia-smi"
    nvidia_smi.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import sys
            from pathlib import Path

            tier = Path({str(gpu_state_file)!r}).read_text(encoding="utf-8").strip()
            if "--query-gpu=" in " ".join(sys.argv):
                if tier == "L4":
                    print("NVIDIA L4, 8.9, 23034, 22500, 550.54.15")
                else:
                    print("Tesla T4, 7.5, 15360, 15000, 550.54.15")
            else:
                print("CUDA Version: 12.4")
            """
        ),
        encoding="utf-8",
    )
    nvidia_smi.chmod(0o755)

    nvcc = bin_dir / "nvcc"
    nvcc.write_text(
        "#!/bin/sh\necho 'Cuda compilation tools, release 12.4, V12.4.131'\n",
        encoding="utf-8",
    )
    nvcc.chmod(0o755)

    ldd_bin = bin_dir / "ldd"
    ldd_bin.write_text(
        textwrap.dedent(
            """\
            #!/bin/sh
            if [ "$1" = "--version" ]; then
              echo "ldd (Ubuntu GLIBC 2.35-0ubuntu3) 2.35"
              exit 0
            fi
            echo "	linux-vdso.so.1 (0x00007fff)"
            echo "	libc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f03)"
            """
        ),
        encoding="utf-8",
    )
    ldd_bin.chmod(0o755)

    current_path = os.environ.get("PATH", "")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{current_path}")
    return gpu_state_file


def _build_fake_llama_server_bytes(
    *,
    mode: str,
    argv_log_path: Path,
    headers_log_path: Path | None = None,
    stream_gate_path: Path | None = None,
) -> bytes:
    """Create a standalone Python `llama-server` executable for Phase 4 flows.

    Supported modes:
    - `happy`: `/health`, `/v1/models`, non-streaming, incremental SSE streaming, tool calling.
    - `tool_unsupported`: HTTP 400 when `tools` is present; 200 for basic chat & streaming.
    - `chat_fail`: HTTP 200 on tool probe (so Agent startup reaches Phase 4 readiness),
      then HTTP 500 on basic non-tool `/v1/chat/completions`.
    - `models_fail`: HTTP 500 on `GET /v1/models`.
    - `drop_mid_stream`: passes normal readiness, and when message contains
      `DROP_MID_STREAM`, sends one chunked SSE frame and drops the connection mid-stream.
    - `oom_on_parallel_4`: exits with CUDA OOM when `--parallel >= 4`, succeeds on 2.
    """
    hdr_log_str = str(headers_log_path) if headers_log_path is not None else ""
    gate_str = str(stream_gate_path) if stream_gate_path is not None else ""
    script = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import json
        import signal
        import socket
        import sys
        import time
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from pathlib import Path

        MODE = {mode!r}
        ARGV_LOG = Path({str(argv_log_path)!r})
        HEADERS_LOG = Path({hdr_log_str!r}) if {hdr_log_str!r} else None
        STREAM_GATE = Path({gate_str!r}) if {gate_str!r} else None

        if "--version" in sys.argv:
            print("version: v1.1.1 ({PINNED_LLAMA_CPP_COMMIT[:8]})", flush=True)
            sys.exit(0)

        with ARGV_LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(sys.argv[1:]) + "\\n")

        def _parse_arg(flag: str, default: str = "") -> str:
            if flag in sys.argv:
                idx = sys.argv.index(flag)
                if idx + 1 < len(sys.argv):
                    return sys.argv[idx + 1]
            return default

        if MODE == "oom_on_parallel_4":
            parallel = int(_parse_arg("--parallel", "1"))
            if parallel >= 4:
                print("cudaMalloc failed: out of memory", flush=True)
                sys.exit(1)

        host = _parse_arg("--host", "127.0.0.1")
        port = int(_parse_arg("--port", "8081"))
        alias = _parse_arg("--alias", "test-org/model")

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return

            def _record_headers(self) -> None:
                if HEADERS_LOG is None:
                    return
                entry = {{
                    "method": self.command,
                    "path": self.path,
                    "headers": {{k.lower(): v for k, v in self.headers.items()}},
                }}
                with HEADERS_LOG.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry) + "\\n")

            def _send_json(self, status: int, payload: dict) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                self._record_headers()
                if self.path == "/health":
                    self._send_json(200, {{"status": "ok"}})
                    return
                if self.path == "/v1/models":
                    if MODE == "models_fail":
                        self._send_json(
                            500,
                            {{"error": {{"message": "models endpoint failed"}}}},
                        )
                        return
                    self._send_json(
                        200,
                        {{
                            "object": "list",
                            "data": [{{"id": alias, "object": "model"}}],
                        }},
                    )
                    return
                self._send_json(404, {{"error": "not_found"}})

            def do_POST(self) -> None:  # noqa: N802
                self._record_headers()
                if self.path != "/v1/chat/completions":
                    self._send_json(404, {{"error": "not_found"}})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                has_tools = bool(req.get("tools"))
                messages = req.get("messages") or []
                prompt_text = " ".join(
                    str(m.get("content", "")) for m in messages if isinstance(m, dict)
                )

                if req.get("stream") is True:
                    if MODE == "drop_mid_stream" and "DROP_MID_STREAM" in prompt_text:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Transfer-Encoding", "chunked")
                        self.end_headers()
                        first = (
                            b'data: {{"id":"cmpl-drop","choices":[{{"index":0,'
                            b'"delta":{{"content":"partial"}}}}]}}\\n\\n'
                        )
                        self.wfile.write(
                            f"{{len(first):x}}\\r\\n".encode("ascii") + first + b"\\r\\n"
                        )
                        self.wfile.flush()
                        self.close_connection = True
                        return

                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    c1 = (
                        b'data: {{"id":"cmpl-stream","choices":[{{"index":0,'
                        b'"delta":{{"content":"Hello"}}}}]}}\\n\\n'
                    )
                    self.wfile.write(c1)
                    self.wfile.flush()

                    if STREAM_GATE is not None and "HOLD_STREAM" in prompt_text:
                        deadline = time.monotonic() + 5.0
                        while not STREAM_GATE.exists() and time.monotonic() < deadline:
                            time.sleep(0.01)

                    c2 = (
                        b'data: {{"id":"cmpl-stream","choices":[{{"index":0,'
                        b'"delta":{{"content":" world"}}}}],'
                        b'"usage":{{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}}}\\n\\n'
                    )
                    self.wfile.write(c2)
                    self.wfile.write(b"data: [DONE]\\n\\n")
                    self.wfile.flush()
                    return

                if MODE == "tool_unsupported" and has_tools:
                    self._send_json(
                        400,
                        {{"error": {{"message": "tools are not supported by template"}}}},
                    )
                    return

                if MODE == "chat_fail" and not has_tools:
                    self._send_json(
                        500,
                        {{"error": {{"message": "simulated basic chat failure"}}}},
                    )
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
                self._send_json(
                    200,
                    {{
                        "id": "cmpl-phase4",
                        "choices": [{{"index": 0, "message": message}}],
                        "usage": {{"prompt_tokens": 6, "completion_tokens": 2, "total_tokens": 8}},
                        "timings": {{"predicted_per_second": 42.5}},
                    }},
                )

        class ReusableThreadingHTTPServer(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        server = ReusableThreadingHTTPServer((host, port), Handler)

        def _stop(_signum: int, _frame: object) -> None:
            raise SystemExit(0)

        signal.signal(signal.SIGTERM, _stop)
        signal.signal(signal.SIGINT, _stop)

        try:
            server.serve_forever()
        except SystemExit:
            pass
        finally:
            server.server_close()
        """
    )
    return script.encode("utf-8")


def _store_cached_fake_build(
    cache_store: BuildCacheStore,
    tmp_path: Path,
    *,
    build_id: str,
    script_bytes: bytes,
    gpu_name: str = "Tesla T4",
    compute_cap: str = "7.5",
    cuda_arch: str = "75",
) -> None:
    bin_dir = tmp_path / f"pkg_{build_id}" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    binary = bin_dir / "llama-server"
    binary.write_bytes(script_bytes)
    binary.chmod(0o755)
    libc_name, libc_ver = platform.libc_ver()
    glibc_version = libc_ver if libc_name.lower() == "glibc" and libc_ver else None
    profile = BuildProfile(
        gpu_name=gpu_name,
        gpu_compute_capability=compute_cap,
        cuda_arch=cuda_arch,
        cuda_version="12.4",
        driver_version="550.54.15",
        glibc_version=glibc_version,
    )
    archive_path, meta = package_llama_build(
        bin_dir,
        tmp_path / f"pkg_{build_id}" / f"{build_id}.tar.gz",
        build_id=build_id,
        profile=profile,
        smoke_test_passed=True,
        created_at=datetime.now(UTC),
    )
    cache_store.store_build(archive_path, meta)


# ---------------------------------------------------------------------------
# Fake Colab CLI runner, real Agent server, and real subprocess inference tunnel
# ---------------------------------------------------------------------------


class FakePhase4ColabRunner:
    """Mock `CommandRunner` powering real `ColabCliAdapter` across Phase 4 flows."""

    def __init__(
        self,
        remote_root: Path,
        *,
        gpu_state_file: Path | None = None,
    ) -> None:
        self.remote_root = remote_root
        self.gpu_state_file = gpu_state_file
        self.commands: list[tuple[str, ...]] = []
        self.sessions: dict[str, dict[str, str]] = {}
        self.new_calls: list[str | None] = []
        self.stop_calls: list[str] = []
        self._alloc_count = 0

    def _extract_subcommand(self, cmd: list[str]) -> tuple[str, list[str]]:
        idx = 1
        while idx < len(cmd) and cmd[idx].startswith("-"):
            if cmd[idx] in {"--auth", "--config", "-c", "--client-oauth-config"}:
                idx += 2
            else:
                idx += 1
        if idx >= len(cmd):
            return "", []
        return cmd[idx], cmd[idx + 1 :]

    def _format_session_line(self, name: str, meta: dict[str, str], *, with_status: bool) -> str:
        line = (
            f"[{name}] {meta['endpoint']} | "
            f"Hardware: {meta['hardware']} | "
            f"Shape: {meta['shape']} | "
            f"Variant: {meta['variant']}"
        )
        if with_status:
            line += f" | Status: {meta['status']}"
        return line

    def run(
        self,
        args: Sequence[str],
        *,
        input_text: str | None = None,
        timeout: float | None = None,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        _ = (timeout, env)
        cmd_tuple = tuple(args)
        self.commands.append(cmd_tuple)
        subcmd, rest = self._extract_subcommand(list(args))

        if subcmd == "version":
            return CommandResult(
                args=cmd_tuple,
                returncode=0,
                stdout="Version: 0.8.1\n",
                stderr="",
            )

        if subcmd == "sessions":
            if not self.sessions:
                return CommandResult(
                    args=cmd_tuple,
                    returncode=0,
                    stdout="[colab] No active sessions found on server.\n",
                    stderr="",
                )
            lines = [
                self._format_session_line(name, meta, with_status=False)
                for name, meta in self.sessions.items()
            ]
            return CommandResult(
                args=cmd_tuple,
                returncode=0,
                stdout="\n".join(lines) + "\n",
                stderr="",
            )

        if subcmd == "new":
            name = rest[rest.index("-s") + 1]
            requested_gpu = rest[rest.index("--gpu") + 1] if "--gpu" in rest else "T4"
            self.new_calls.append(requested_gpu)
            self._alloc_count += 1
            actual_gpu = requested_gpu.upper()
            if self.gpu_state_file is not None:
                self.gpu_state_file.write_text(actual_gpu, encoding="utf-8")
            self.sessions[name] = {
                "endpoint": f"m-s-phase4-{self._alloc_count}",
                "hardware": actual_gpu,
                "shape": "standard",
                "variant": "GPU",
                "status": "IDLE",
            }
            return CommandResult(
                args=cmd_tuple,
                returncode=0,
                stdout=f"[colab] Session '{name}' READY.\n",
                stderr="",
            )

        if subcmd == "status":
            name = rest[rest.index("-s") + 1]
            meta = self.sessions.get(name)
            if meta is None:
                return CommandResult(
                    args=cmd_tuple,
                    returncode=1,
                    stdout="",
                    stderr=f"Session '{name}' not found.\n",
                )
            return CommandResult(
                args=cmd_tuple,
                returncode=0,
                stdout=self._format_session_line(name, meta, with_status=True) + "\n",
                stderr="",
            )

        if subcmd == "stop":
            name = rest[rest.index("-s") + 1]
            self.stop_calls.append(name)
            self.sessions.pop(name, None)
            return CommandResult(
                args=cmd_tuple,
                returncode=0,
                stdout=f"[colab] Stopped session '{name}'.\n",
                stderr="",
            )

        if subcmd == "upload":
            local_path = Path(rest[-2])
            remote_path = rest[-1]
            dest = self.remote_root / remote_path.lstrip("/")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_path, dest)
            return CommandResult(args=cmd_tuple, returncode=0, stdout="", stderr="")

        if subcmd == "exec":
            assert input_text is not None
            rewritten = input_text.replace("/content/", str(self.remote_root / "content") + "/")
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    exec(rewritten, {})  # noqa: S102
            except Exception as exc:
                return CommandResult(
                    args=cmd_tuple,
                    returncode=1,
                    stdout=buf.getvalue(),
                    stderr=str(exc),
                )
            return CommandResult(
                args=cmd_tuple,
                returncode=0,
                stdout=buf.getvalue(),
                stderr="",
            )

        raise AssertionError(f"Unexpected colab subcommand: {cmd_tuple}")


def _write_local_tcp_proxy_script(path: Path) -> Path:
    """Write a minimal loopback TCP proxy script simulating `ssh -N -L`."""
    path.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import signal
            import socket
            import sys
            import threading

            local_port = int(sys.argv[1])
            remote_port = int(sys.argv[2])

            stop = threading.Event()
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", local_port))
            srv.listen(64)
            srv.settimeout(0.2)

            def _on_sig(_signum: int, _frame: object) -> None:
                stop.set()

            signal.signal(signal.SIGTERM, _on_sig)
            signal.signal(signal.SIGINT, _on_sig)

            def _pump(src: socket.socket, dst: socket.socket) -> None:
                try:
                    while True:
                        data = src.recv(4096)
                        if not data:
                            try:
                                dst.shutdown(socket.SHUT_WR)
                            except OSError:
                                pass
                            break
                        dst.sendall(data)
                except OSError:
                    try:
                        dst.close()
                    except OSError:
                        pass

            def _handle(client: socket.socket) -> None:
                try:
                    upstream = socket.create_connection(("127.0.0.1", remote_port), timeout=5.0)
                    upstream.settimeout(None)
                except OSError:
                    client.close()
                    return
                t1 = threading.Thread(target=_pump, args=(client, upstream), daemon=True)
                t2 = threading.Thread(target=_pump, args=(upstream, client), daemon=True)
                t1.start()
                t2.start()
                t1.join()
                t2.join()
                for sock in (client, upstream):
                    try:
                        sock.close()
                    except OSError:
                        pass

            try:
                while not stop.is_set():
                    try:
                        conn, _ = srv.accept()
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                    threading.Thread(target=_handle, args=(conn,), daemon=True).start()
            finally:
                srv.close()
            """
        ),
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def _make_tunnel_popen_factory(proxy_script: Path) -> Callable[..., subprocess.Popen[bytes]]:
    """Create a `popen_factory` for `SshLoopbackForwarder` using a real local TCP proxy process."""

    def _factory(argv: Sequence[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        idx = list(argv).index("-L")
        forward_spec = argv[idx + 1]
        parts = forward_spec.split(":")
        local_port = int(parts[1])
        remote_port = int(parts[3])
        return subprocess.Popen(
            [sys.executable, str(proxy_script), str(local_port), str(remote_port)],
            stdin=kwargs.get("stdin", subprocess.DEVNULL),
            stdout=kwargs.get("stdout", subprocess.DEVNULL),
            stderr=kwargs.get("stderr", subprocess.PIPE),
            shell=False,
            start_new_session=bool(kwargs.get("start_new_session", True)),
        )

    return _factory


@contextlib.contextmanager
def _running_phase4_agent(
    tmp_path: Path,
) -> Iterator[tuple[AgentHttpsServer, AgentHttpsClient, Path]]:
    work_dir = tmp_path / "colab_agent_work"
    builds_dir = work_dir / "builds"
    cert_dir = work_dir / "certs"
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(cert_dir)
    secret = generate_control_secret()
    shutdown_event = threading.Event()

    handler = build_control_handler(
        work_dir=work_dir,
        builds_dir=builds_dir,
        shutdown_event=shutdown_event,
        allow_non_colab_for_tests=True,
    )
    server = AgentHttpsServer(
        control_secret=secret,
        builds_dir=builds_dir,
        cert_path=cert_path,
        key_path=key_path,
        control_handler=handler,
        host="127.0.0.1",
        port=0,
    )
    with server:
        client = AgentHttpsClient(
            port=server.port,
            control_secret=secret,
            server_cert_pem=cert_pem,
            host="127.0.0.1",
        )
        try:
            yield server, client, work_dir
        finally:
            with contextlib.suppress(Exception):
                client.stop_server()
            with contextlib.suppress(Exception):
                client.shutdown()


@contextlib.contextmanager
def _phase4_cli_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    hub: FakeHfHub,
    fake_runner: FakePhase4ColabRunner,
    agent_client: AgentHttpsClient,
    logger_name: str,
    wait_for_shutdown: Callable[[ActiveGatewaySession, threading.Event], None] | None = None,
    opened_tunnels: list[InferenceTunnel] | None = None,
    agent_events: list[str] | None = None,
) -> Iterator[dict[str, Path]]:
    config_dir = tmp_path / "xdg_config"
    state_dir = tmp_path / "xdg_state"
    cache_dir = tmp_path / "xdg_cache"
    log_dir = tmp_path / "xdg_logs"
    fake_colab_bin = tmp_path / "bin" / "colab"
    fake_colab_bin.parent.mkdir(parents=True, exist_ok=True)
    fake_colab_bin.write_text("#!/bin/sh\nexit 99\n", encoding="utf-8")
    fake_colab_bin.chmod(0o755)

    proxy_script = _write_local_tcp_proxy_script(tmp_path / "local_ssh_proxy.py")
    popen_factory = _make_tunnel_popen_factory(proxy_script)

    monkeypatch.setenv("LOCALCOLAB_CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("LOCALCOLAB_STATE_DIR", str(state_dir))
    monkeypatch.setenv("LOCALCOLAB_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("LOCALCOLAB_LOG_DIR", str(log_dir))
    monkeypatch.setenv("LOCALCOLAB_COLAB_CLI_PATH", str(fake_colab_bin))

    hf_client = LocalHfHttpClient(hub)
    created_loggers: list[Any] = []
    tracked_tunnels: list[InferenceTunnel] = []

    def _build_runtime(
        auth_mode: AuthMode = AuthMode.OAUTH2,
        colab_config: Path | None = None,
        verbose: bool = False,
    ) -> CliRuntime:
        config = LocalColabConfig.from_env(
            auth_mode=auth_mode,
            colab_config_path=colab_config,
        )
        registry = SecretRegistry()
        logger = configure_logging(
            config.log_dir,
            verbose=verbose,
            registry=registry,
            logger_name=logger_name,
        )
        created_loggers.append(logger)
        store = SessionStore(config.state_dir)
        adapter = ColabCliAdapter(
            binary_path=config.colab_cli_path,
            auth_mode=config.auth_mode,
            colab_config_path=config.colab_config_path,
            min_version=config.min_colab_cli_version,
            runner=fake_runner,
        )
        lifecycle = SessionLifecycle(store=store, adapter=adapter, logger=logger)
        cache_store = BuildCacheStore(config.cache_dir, logger=logger)

        def _agent_factory(record: SessionRecord, info: ColabSessionInfo) -> AgentSessionHandle:
            _ = (record, info)
            if agent_events is not None:
                agent_events.append("agent_open")

            def _close_agent() -> None:
                if agent_events is not None:
                    agent_events.append("agent_close")

            return AgentSessionHandle(
                deployer=AgentDeployer(),
                client=agent_client,
                close=_close_agent,
            )

        def _tunnel_factory(
            record: SessionRecord,
            info: ColabSessionInfo,
            remote_port: int,
        ) -> InferenceTunnel:
            _ = info
            if agent_events is not None:
                agent_events.append("inference_tunnel_open")
            tunnel = open_inference_tunnel(
                adapter,
                record.colab_session_name,
                remote_port=remote_port,
                local_host="127.0.0.1",
                popen_factory=popen_factory,
            )
            tracked_tunnels.append(tunnel)
            if opened_tunnels is not None:
                opened_tunnels.append(tunnel)
            return tunnel

        orchestrator = ServeOrchestrator(
            store=store,
            adapter=adapter,
            lifecycle=lifecycle,
            cache_store=cache_store,
            registry=registry,
            logger=logger,
            staging_dir=config.cache_dir / "staging",
            hf_client=hf_client,
            agent_session_factory=_agent_factory,
            inference_tunnel_factory=_tunnel_factory,
        )
        return CliRuntime(
            config=config,
            registry=registry,
            logger=logger,
            store=store,
            adapter=adapter,
            lifecycle=lifecycle,
            cache_store=cache_store,
            serve_orchestrator=orchestrator,
            gateway_enabled=True,
            wait_for_shutdown=wait_for_shutdown,
            verbose=verbose,
        )

    monkeypatch.setattr(cli_module, "build_runtime", _build_runtime)
    try:
        yield {
            "config_dir": config_dir,
            "state_dir": state_dir,
            "cache_dir": cache_dir,
            "log_dir": log_dir,
            "proxy_script": proxy_script,
        }
    finally:
        for tunnel in tracked_tunnels:
            with contextlib.suppress(Exception):
                tunnel.stop()
        for lg in created_loggers:
            for h in list(lg.handlers):
                lg.removeHandler(h)
                h.close()


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _small_llama_config_json(*, context_length: int = 8192) -> dict[str, Any]:
    return {
        "architectures": ["LlamaForCausalLM"],
        "max_position_embeddings": context_length,
        "num_hidden_layers": 16,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 64,
        "hidden_size": 1024,
    }


def _tool_tokenizer_json() -> dict[str, Any]:
    return {
        "chat_template": "{% if tools %}{{ tools }}{% endif %}{{ messages }}",
    }


def _http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
    timeout: float = 5.0,
) -> tuple[int, dict[str, str], bytes]:
    raw_body = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = dict(headers or {})
    if raw_body is not None:
        req_headers.setdefault("Content-Type", "application/json")
        req_headers.setdefault("Content-Length", str(len(raw_body)))
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method, path, body=raw_body, headers=req_headers)
        resp = conn.getresponse()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, resp.read()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. Happy path end-to-end `localcolab run` (Phase 4)
# ---------------------------------------------------------------------------


def test_end_to_end_phase4_run_serves_gateway_streams_metrics_and_hides_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Happy path Phase 4 `localcolab run`: cache, readiness, live client, metrics, no key leak."""
    gpu_state_file = _install_fake_runtime_tools(tmp_path, monkeypatch, initial_gpu="T4")
    argv_log = tmp_path / "llama_server_argv.jsonl"
    stream_gate = tmp_path / "stream_gate.flag"
    script_bytes = _build_fake_llama_server_bytes(
        mode="happy",
        argv_log_path=argv_log,
        stream_gate_path=stream_gate,
    )

    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _running_phase4_agent(tmp_path) as (
            _server,
            agent_client,
            agent_work_dir,
        ),
    ):
        gguf_bytes = b"GGUF\x03\x00\x00\x00" + b"\x00" * 16 + b"\x00" * 4080
        hub.add_repo(
            "test-org/TinyLlama-GGUF",
            files=[
                FakeHfRepoFile(
                    path="TinyLlama-Q4_K_M.gguf",
                    content=gguf_bytes,
                    reported_size=len(gguf_bytes),
                )
            ],
            config_json=_small_llama_config_json(context_length=8192),
            tokenizer_config_json=_tool_tokenizer_json(),
        )
        fake_runner = FakePhase4ColabRunner(
            tmp_path / "remote_fs",
            gpu_state_file=gpu_state_file,
        )

        captured: dict[str, Any] = {}

        def _exercise_live_gateway(
            session: ActiveGatewaySession,
            stop_event: threading.Event,
        ) -> None:
            captured["session"] = session
            captured["api_key"] = session.api_key
            host = session.outcome.local_host
            port = session.outcome.local_port
            active_file = Path(captured["state_dir"]) / "active_session.json"
            assert active_file.is_file()
            assert stat.S_IMODE(active_file.stat().st_mode) == 0o600
            captured["active_json_while_running"] = active_file.read_text(encoding="utf-8")

            # 1) Wrong API key -> HTTP 401 OpenAI error
            s401, _, b401 = _http_request(
                host,
                port,
                "GET",
                "/v1/models",
                headers={"Authorization": "Bearer lc_sk_wrong_client_key_0000"},
            )
            assert s401 == HTTPStatus.UNAUTHORIZED
            err401 = json.loads(b401)
            assert err401["error"]["code"] == "invalid_api_key"

            # 2) GET /v1/models with right key -> HTTP 200 (wait 0.35s after readiness burst)
            time.sleep(0.35)
            s_models, _, b_models = _http_request(
                host,
                port,
                "GET",
                "/v1/models",
                headers={"Authorization": f"Bearer {session.api_key}"},
            )
            assert s_models == HTTPStatus.OK
            models_json = json.loads(b_models)
            assert any(m["id"] == "test-org/TinyLlama-GGUF" for m in models_json["data"])

            # 3) POST /v1/chat/completions non-streaming -> HTTP 200
            time.sleep(0.35)
            s_chat, _, b_chat = _http_request(
                host,
                port,
                "POST",
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {session.api_key}"},
                body={
                    "model": "test-org/TinyLlama-GGUF",
                    "messages": [{"role": "user", "content": "Say OK."}],
                },
            )
            assert s_chat == HTTPStatus.OK
            chat_json = json.loads(b_chat)
            assert chat_json["choices"][0]["message"]["content"] == "OK"

            # 4) Incremental unbuffered SSE streaming: chunk 1 arrives BEFORE upstream finishes.
            time.sleep(0.35)
            stream_payload = json.dumps(
                {
                    "model": "test-org/TinyLlama-GGUF",
                    "messages": [{"role": "user", "content": "HOLD_STREAM please"}],
                    "stream": True,
                }
            ).encode("utf-8")
            conn = http.client.HTTPConnection(host, port, timeout=5.0)
            try:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=stream_payload,
                    headers={
                        "Authorization": f"Bearer {session.api_key}",
                        "Content-Type": "application/json",
                        "Content-Length": str(len(stream_payload)),
                        "Accept": "text/event-stream",
                    },
                )
                resp = conn.getresponse()
                assert resp.status == HTTPStatus.OK
                assert "text/event-stream" in (resp.getheader("Content-Type") or "")

                # Read first chunk while upstream is still blocked on stream_gate!
                first_buf = b""
                deadline = time.monotonic() + 3.0
                while b"Hello" not in first_buf and time.monotonic() < deadline:
                    part = resp.read1(4096)
                    assert part, "Stream ended prematurely before gate release"
                    first_buf += part
                assert b"Hello" in first_buf
                assert not stream_gate.exists()

                # Release upstream gate so chunk 2 + usage + [DONE] arrive.
                stream_gate.write_text("go", encoding="utf-8")
                rest_buf = first_buf + resp.read()
                assert b" world" in rest_buf
                assert b"[DONE]" in rest_buf
            finally:
                conn.close()

            # 5) Gateway metrics capture requests, streaming, tokens, and latency.
            metrics = session.gateway.get_metrics()
            captured["metrics"] = metrics
            assert metrics.total_requests >= 9  # 5 readiness + 4 client requests
            assert metrics.auth_rejected_requests >= 2  # 1 readiness + 1 client
            assert metrics.completed_requests >= 7
            assert metrics.streaming_requests >= 2
            assert metrics.prompt_tokens > 0
            assert metrics.completion_tokens > 0
            assert metrics.total_tokens == metrics.prompt_tokens + metrics.completion_tokens
            assert metrics.avg_latency_ms is not None and metrics.avg_latency_ms >= 0.0
            assert metrics.last_latency_ms is not None and metrics.last_latency_ms >= 0.0

            stop_event.set()

        preferred_port = _pick_free_port()
        with _phase4_cli_env(
            tmp_path,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner,
            agent_client=agent_client,
            logger_name="localcolab.phase4.happy",
            wait_for_shutdown=_exercise_live_gateway,
        ) as dirs:
            captured["state_dir"] = dirs["state_dir"]
            cache_store = BuildCacheStore(dirs["cache_dir"])
            _store_cached_fake_build(
                cache_store,
                tmp_path,
                build_id="llama-v1.1.1-sm75-p4-happy",
                script_bytes=script_bytes,
            )

            run_res = cli_runner.invoke(
                app,
                [
                    "run",
                    "https://huggingface.co/test-org/TinyLlama-GGUF",
                    "--port",
                    str(preferred_port),
                ],
            )
            assert run_res.exit_code == 0, run_res.output

            api_key: str = captured["api_key"]
            assert api_key.startswith("lc_sk_")
            assert f"Base URL:          http://127.0.0.1:{preferred_port}/v1" in run_res.output
            assert f"API key:           {api_key}" in run_res.output
            assert "llama-v1.1.1-sm75-p4-happy (cached)" in run_res.output
            assert "[PASS] wrong_api_key_rejected:" in run_res.output
            assert "[PASS] list_models:" in run_res.output
            assert "[PASS] chat_completion:" in run_res.output
            assert "[PASS] tool_calling:" in run_res.output
            assert "[PASS] response_speed:" in run_res.output
            assert "[PASS] streaming:" in run_res.output
            assert "Response speed:" in run_res.output
            assert "tok/s" in run_res.output
            assert "Stopped LocalColab session" in run_res.output

            # Clean shutdown released Colab runtime & cleared active_session.json.
            assert len(fake_runner.stop_calls) == 1
            assert fake_runner.sessions == {}
            active_file = dirs["state_dir"] / "active_session.json"
            assert not active_file.exists()
            last_file = dirs["state_dir"] / "last_session.json"
            assert last_file.is_file()
            last_record = SessionRecord.model_validate_json(last_file.read_text(encoding="utf-8"))
            assert last_record.status == SessionStatus.STOPPED

            # Secret audit: API key and Bearer Authorization never appear in any persisted file.
            assert api_key not in captured["active_json_while_running"]
            assert "Authorization" not in captured["active_json_while_running"]

            files_to_audit: list[Path] = [
                *dirs["log_dir"].glob("*"),
                *dirs["state_dir"].glob("*.json"),
                agent_work_dir / "llama-server.log",
                argv_log,
            ]
            for file_path in files_to_audit:
                if file_path.is_file():
                    content = file_path.read_text(encoding="utf-8", errors="replace")
                    assert api_key not in content, f"API key leaked into {file_path}"
                    assert f"Bearer {api_key}" not in content, (
                        f"Auth header leaked into {file_path}"
                    )


# ---------------------------------------------------------------------------
# 2. Tool-calling failure warns without blocking readiness
# ---------------------------------------------------------------------------


def test_tool_calling_failure_warns_without_blocking_phase4_readiness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tool calling HTTP 400 warns clearly while Phase 4 readiness passes and basic chat works."""
    gpu_state_file = _install_fake_runtime_tools(tmp_path, monkeypatch, initial_gpu="T4")
    argv_log = tmp_path / "llama_server_argv.jsonl"
    script_bytes = _build_fake_llama_server_bytes(
        mode="tool_unsupported",
        argv_log_path=argv_log,
    )

    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _running_phase4_agent(tmp_path) as (
            _server,
            agent_client,
            _agent_work_dir,
        ),
    ):
        gguf_bytes = b"GGUF\x03\x00\x00\x00" + b"\x00" * 16 + b"\x01" * 4080
        hub.add_repo(
            "test-org/NoToolsPhase4-GGUF",
            files=[FakeHfRepoFile(path="NoTools-Q4_K_M.gguf", content=gguf_bytes)],
            config_json=_small_llama_config_json(context_length=8192),
        )
        fake_runner = FakePhase4ColabRunner(
            tmp_path / "remote_notools",
            gpu_state_file=gpu_state_file,
        )

        captured: dict[str, Any] = {}

        def _verify_basic_chat(
            session: ActiveGatewaySession,
            stop_event: threading.Event,
        ) -> None:
            captured["readiness"] = session.outcome.readiness
            time.sleep(0.35)
            status, _, body = _http_request(
                session.outcome.local_host,
                session.outcome.local_port,
                "POST",
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {session.api_key}"},
                body={
                    "model": "test-org/NoToolsPhase4-GGUF",
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )
            assert status == HTTPStatus.OK
            assert json.loads(body)["choices"][0]["message"]["content"] == "OK"
            stop_event.set()

        with _phase4_cli_env(
            tmp_path,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner,
            agent_client=agent_client,
            logger_name="localcolab.phase4.notools",
            wait_for_shutdown=_verify_basic_chat,
        ) as dirs:
            cache_store = BuildCacheStore(dirs["cache_dir"])
            _store_cached_fake_build(
                cache_store,
                tmp_path,
                build_id="llama-v1.1.1-sm75-p4-notools",
                script_bytes=script_bytes,
            )

            res = cli_runner.invoke(
                app,
                ["run", "test-org/NoToolsPhase4-GGUF", "--port", str(_pick_free_port())],
            )
            assert res.exit_code == 0, res.output
            readiness = captured["readiness"]
            assert readiness.ready is True
            assert readiness.tool_calling_supported is False
            assert "Tool calling:      warning (basic chat active)" in res.output
            assert "[WARN] tool_calling:" in res.output
            assert "Warning:" in res.output


# ---------------------------------------------------------------------------
# 3. Readiness failure blocks startup and rolls back Colab runtime
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fail_mode", ["chat_fail", "models_fail"])
def test_readiness_failure_blocks_startup_closes_gateway_tunnel_and_rolls_back_colab(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail_mode: str,
) -> None:
    """Blocking readiness failure yields `api_test_failure`, closes gateway, and stops Colab."""
    gpu_state_file = _install_fake_runtime_tools(tmp_path, monkeypatch, initial_gpu="T4")
    argv_log = tmp_path / "llama_server_argv.jsonl"
    script_bytes = _build_fake_llama_server_bytes(
        mode=fail_mode,
        argv_log_path=argv_log,
    )

    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _running_phase4_agent(tmp_path) as (
            _server,
            agent_client,
            _agent_work_dir,
        ),
    ):
        gguf_bytes = b"GGUF\x03\x00\x00\x00" + b"\x00" * 16 + b"\x02" * 4080
        hub.add_repo(
            "test-org/BrokenServer-GGUF",
            files=[FakeHfRepoFile(path="Broken-Q4_K_M.gguf", content=gguf_bytes)],
            config_json=_small_llama_config_json(context_length=8192),
            tokenizer_config_json=_tool_tokenizer_json(),
        )
        fake_runner = FakePhase4ColabRunner(
            tmp_path / f"remote_{fail_mode}",
            gpu_state_file=gpu_state_file,
        )
        opened_tunnels: list[InferenceTunnel] = []
        gateway_port = _pick_free_port()

        with _phase4_cli_env(
            tmp_path,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner,
            agent_client=agent_client,
            logger_name=f"localcolab.phase4.{fail_mode}",
            opened_tunnels=opened_tunnels,
        ) as dirs:
            cache_store = BuildCacheStore(dirs["cache_dir"])
            _store_cached_fake_build(
                cache_store,
                tmp_path,
                build_id=f"llama-v1.1.1-sm75-{fail_mode}",
                script_bytes=script_bytes,
            )

            res = cli_runner.invoke(
                app,
                ["run", "test-org/BrokenServer-GGUF", "--port", str(gateway_port)],
            )
            assert res.exit_code != 0
            assert "Error [api_test_failure]:" in res.output
            assert "Traceback" not in res.output

            # Inference tunnel closed and gateway port released.
            assert len(opened_tunnels) == 1
            assert not opened_tunnels[0].is_running()
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                assert probe.connect_ex(("127.0.0.1", gateway_port)) != 0

            # SessionLifecycle automatically stopped Colab runtime & cleared active_session.json.
            assert len(fake_runner.stop_calls) == 1
            assert fake_runner.sessions == {}
            assert not (dirs["state_dir"] / "active_session.json").exists()
            last_file = dirs["state_dir"] / "last_session.json"
            assert last_file.is_file()
            last_record = SessionRecord.model_validate_json(last_file.read_text(encoding="utf-8"))
            assert last_record.status == SessionStatus.FAILED


# ---------------------------------------------------------------------------
# 4. Queue / admission / concurrency policy through live `LocalApiGateway`
# ---------------------------------------------------------------------------


def test_live_gateway_enforces_parallel_limit_queue_full_rate_limit_and_streaming_slots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live `LocalApiGateway` enforces parallel=2, FIFO queue, 503 queue_full, 429 rate limit."""
    gpu_state_file = _install_fake_runtime_tools(tmp_path, monkeypatch, initial_gpu="T4")
    argv_log = tmp_path / "llama_server_argv.jsonl"
    stream_gate = tmp_path / "concurrency_gate.flag"
    script_bytes = _build_fake_llama_server_bytes(
        mode="oom_on_parallel_4",
        argv_log_path=argv_log,
        stream_gate_path=stream_gate,
    )

    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _running_phase4_agent(tmp_path) as (
            _server,
            agent_client,
            _agent_work_dir,
        ),
    ):
        gguf_bytes = b"GGUF\x03\x00\x00\x00" + b"\x00" * 16 + b"\x03" * 4080
        hub.add_repo(
            "test-org/ConcurrencyModel-GGUF",
            files=[FakeHfRepoFile(path="Conc-Q4_K_M.gguf", content=gguf_bytes)],
            config_json=_small_llama_config_json(context_length=8192),
            tokenizer_config_json=_tool_tokenizer_json(),
        )
        fake_runner = FakePhase4ColabRunner(
            tmp_path / "remote_conc",
            gpu_state_file=gpu_state_file,
        )
        opened_tunnels: list[InferenceTunnel] = []

        def _test_policies(
            session: ActiveGatewaySession,
            stop_event: threading.Event,
        ) -> None:
            # Verify OOM recovery reduced parallel_limit to 2.
            assert session.outcome.parallel_limit == 2

            # Part A: Admission rate cap via run_phase4's live gateway -> HTTP 429 + Retry-After.
            rate_statuses: list[tuple[int, dict[str, str], bytes]] = []
            for _ in range(10):
                rate_statuses.append(
                    _http_request(
                        session.outcome.local_host,
                        session.outcome.local_port,
                        "GET",
                        "/v1/models",
                        headers={"Authorization": f"Bearer {session.api_key}"},
                    )
                )
            rate_429 = [item for item in rate_statuses if item[0] == HTTPStatus.TOO_MANY_REQUESTS]
            assert rate_429, "Expected HTTP 429 rate_limit_exceeded under burst against 4 req/s cap"
            _, hdr429, body429 = rate_429[0]
            assert "retry-after" in hdr429
            assert json.loads(body429)["error"]["code"] == "rate_limit_exceeded"

            # Part B: Parallel=2 + streaming slots + max_queue_size=1 -> 503 queue_full.
            tunnel = opened_tunnels[0]
            policy_key = generate_api_key()
            policy_cfg = GatewayConfig(
                host="127.0.0.1",
                port=0,
                upstream_host=tunnel.upstream_host,
                upstream_port=tunnel.upstream_port,
                parallel_limit=2,
                max_queue_size=1,
                admission_rate_per_sec=100.0,
                admission_burst=100,
                request_timeout_seconds=10.0,
            )
            with LocalApiGateway(
                policy_cfg,
                api_key=policy_key,
                upstream_health_check=tunnel.is_running,
            ) as policy_gw:
                stream_results: list[tuple[int, bytes]] = []
                queued_results: list[tuple[int, bytes]] = []

                def _stream_worker() -> None:
                    st, _, b = _http_request(
                        "127.0.0.1",
                        policy_gw.port,
                        "POST",
                        "/v1/chat/completions",
                        headers={"Authorization": f"Bearer {policy_key}"},
                        body={
                            "model": "test-org/ConcurrencyModel-GGUF",
                            "messages": [{"role": "user", "content": "HOLD_STREAM slot"}],
                            "stream": True,
                        },
                        timeout=10.0,
                    )
                    stream_results.append((st, b))

                def _queued_worker() -> None:
                    st, _, b = _http_request(
                        "127.0.0.1",
                        policy_gw.port,
                        "POST",
                        "/v1/chat/completions",
                        headers={"Authorization": f"Bearer {policy_key}"},
                        body={
                            "model": "test-org/ConcurrencyModel-GGUF",
                            "messages": [{"role": "user", "content": "Waiting in queue"}],
                        },
                        timeout=10.0,
                    )
                    queued_results.append((st, b))

                # 2 streaming requests hold both parallel=2 slots until stream_gate is released.
                s1 = threading.Thread(target=_stream_worker)
                s2 = threading.Thread(target=_stream_worker)
                s1.start()
                s2.start()

                deadline = time.monotonic() + 3.0
                while policy_gw.get_metrics().in_flight_requests < 2:
                    assert time.monotonic() < deadline, "Streaming requests did not occupy 2 slots"
                    time.sleep(0.01)

                # 3rd request waits in FIFO queue (max_queue_size=1).
                q1 = threading.Thread(target=_queued_worker)
                q1.start()
                deadline = time.monotonic() + 3.0
                while policy_gw.get_metrics().queued_requests < 1:
                    assert time.monotonic() < deadline, "3rd request did not enter queue"
                    time.sleep(0.01)

                # While streams are still held, slots stay full -> 4th request gets 503 queue_full.
                s4, h4, b4 = _http_request(
                    "127.0.0.1",
                    policy_gw.port,
                    "GET",
                    "/v1/models",
                    headers={"Authorization": f"Bearer {policy_key}"},
                )
                assert s4 == HTTPStatus.SERVICE_UNAVAILABLE
                assert h4.get("retry-after") == "1"
                assert json.loads(b4)["error"]["code"] == "queue_full"
                assert policy_gw.get_metrics().queue_rejected_requests == 1
                assert policy_gw.get_metrics().in_flight_requests == 2

                # Release streams -> both streaming requests and queued request complete 200.
                stream_gate.write_text("release", encoding="utf-8")
                s1.join(timeout=5.0)
                s2.join(timeout=5.0)
                q1.join(timeout=5.0)
                assert len(stream_results) == 2
                assert all(st == HTTPStatus.OK for st, _ in stream_results)
                assert len(queued_results) == 1
                assert queued_results[0][0] == HTTPStatus.OK
                final_metrics = policy_gw.get_metrics()
                assert final_metrics.in_flight_requests == 0
                assert final_metrics.queued_requests == 0
                assert final_metrics.streaming_requests == 2

            stop_event.set()

        with _phase4_cli_env(
            tmp_path,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner,
            agent_client=agent_client,
            logger_name="localcolab.phase4.concurrency",
            wait_for_shutdown=_test_policies,
            opened_tunnels=opened_tunnels,
        ) as dirs:
            cache_store = BuildCacheStore(dirs["cache_dir"])
            _store_cached_fake_build(
                cache_store,
                tmp_path,
                build_id="llama-v1.1.1-sm75-p4-conc",
                script_bytes=script_bytes,
            )

            res = cli_runner.invoke(
                app,
                ["run", "test-org/ConcurrencyModel-GGUF", "--port", str(_pick_free_port())],
            )
            assert res.exit_code == 0, res.output


# ---------------------------------------------------------------------------
# 5. Upstream / SSH tunnel disconnect & mid-stream SSE disconnect
# ---------------------------------------------------------------------------


def test_tunnel_disconnect_marks_session_disconnected_and_returns_503(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dropping the inference tunnel marks `DISCONNECTED` and returns 503 without hanging."""
    gpu_state_file = _install_fake_runtime_tools(tmp_path, monkeypatch, initial_gpu="T4")
    argv_log = tmp_path / "llama_server_argv.jsonl"
    script_bytes = _build_fake_llama_server_bytes(mode="happy", argv_log_path=argv_log)

    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _running_phase4_agent(tmp_path) as (
            _server,
            agent_client,
            _agent_work_dir,
        ),
    ):
        gguf_bytes = b"GGUF\x03\x00\x00\x00" + b"\x00" * 16 + b"\x04" * 4080
        hub.add_repo(
            "test-org/DisconnectModel-GGUF",
            files=[FakeHfRepoFile(path="Disc-Q4_K_M.gguf", content=gguf_bytes)],
            config_json=_small_llama_config_json(context_length=8192),
            tokenizer_config_json=_tool_tokenizer_json(),
        )
        fake_runner = FakePhase4ColabRunner(
            tmp_path / "remote_disc",
            gpu_state_file=gpu_state_file,
        )
        opened_tunnels: list[InferenceTunnel] = []
        captured: dict[str, Any] = {}

        def _drop_tunnel_and_probe(
            session: ActiveGatewaySession,
            stop_event: threading.Event,
        ) -> None:
            assert session.check_connection() is True
            tunnel = opened_tunnels[0]
            proc = tunnel.forwarder._proc
            assert proc is not None
            proc.kill()
            proc.wait(timeout=5.0)

            assert session.check_connection() is False
            active_record = SessionRecord.model_validate_json(
                (Path(captured["state_dir"]) / "active_session.json").read_text(encoding="utf-8")
            )
            assert active_record.status == SessionStatus.DISCONNECTED
            assert active_record.last_error

            st, _, body = _http_request(
                session.outcome.local_host,
                session.outcome.local_port,
                "POST",
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {session.api_key}"},
                body={
                    "model": "test-org/DisconnectModel-GGUF",
                    "messages": [{"role": "user", "content": "Are you there?"}],
                },
                timeout=3.0,
            )
            assert st == HTTPStatus.SERVICE_UNAVAILABLE
            err = json.loads(body)
            assert err["error"]["code"] == "upstream_disconnected"
            stop_event.set()

        with _phase4_cli_env(
            tmp_path,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner,
            agent_client=agent_client,
            logger_name="localcolab.phase4.disconnect",
            wait_for_shutdown=_drop_tunnel_and_probe,
            opened_tunnels=opened_tunnels,
        ) as dirs:
            captured["state_dir"] = dirs["state_dir"]
            cache_store = BuildCacheStore(dirs["cache_dir"])
            _store_cached_fake_build(
                cache_store,
                tmp_path,
                build_id="llama-v1.1.1-sm75-p4-disc",
                script_bytes=script_bytes,
            )

            res = cli_runner.invoke(
                app,
                ["run", "test-org/DisconnectModel-GGUF", "--port", str(_pick_free_port())],
            )
            assert res.exit_code == 0, res.output


def test_mid_stream_upstream_disconnect_terminates_sse_cleanly_with_error_and_done(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-stream upstream drop sends an OpenAI error SSE event + `[DONE]` without hanging."""
    gpu_state_file = _install_fake_runtime_tools(tmp_path, monkeypatch, initial_gpu="T4")
    argv_log = tmp_path / "llama_server_argv.jsonl"
    script_bytes = _build_fake_llama_server_bytes(
        mode="drop_mid_stream",
        argv_log_path=argv_log,
    )

    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _running_phase4_agent(tmp_path) as (
            _server,
            agent_client,
            _agent_work_dir,
        ),
    ):
        gguf_bytes = b"GGUF\x03\x00\x00\x00" + b"\x00" * 16 + b"\x05" * 4080
        hub.add_repo(
            "test-org/MidStreamDrop-GGUF",
            files=[FakeHfRepoFile(path="Drop-Q4_K_M.gguf", content=gguf_bytes)],
            config_json=_small_llama_config_json(context_length=8192),
            tokenizer_config_json=_tool_tokenizer_json(),
        )
        fake_runner = FakePhase4ColabRunner(
            tmp_path / "remote_drop",
            gpu_state_file=gpu_state_file,
        )

        def _trigger_mid_stream_drop(
            session: ActiveGatewaySession,
            stop_event: threading.Event,
        ) -> None:
            time.sleep(0.35)
            st, _, raw_body = _http_request(
                session.outcome.local_host,
                session.outcome.local_port,
                "POST",
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {session.api_key}"},
                body={
                    "model": "test-org/MidStreamDrop-GGUF",
                    "messages": [{"role": "user", "content": "DROP_MID_STREAM now"}],
                    "stream": True,
                },
                timeout=3.0,
            )
            assert st == HTTPStatus.OK
            text = raw_body.decode("utf-8", errors="replace")
            assert '"partial"' in text
            assert "upstream_disconnected" in text
            assert "data: [DONE]" in text
            assert session.gateway.is_upstream_available is False

            # Subsequent request fails fast with 503 upstream_disconnected.
            st2, _, b2 = _http_request(
                session.outcome.local_host,
                session.outcome.local_port,
                "GET",
                "/v1/models",
                headers={"Authorization": f"Bearer {session.api_key}"},
                timeout=3.0,
            )
            assert st2 == HTTPStatus.SERVICE_UNAVAILABLE
            assert json.loads(b2)["error"]["code"] == "upstream_disconnected"
            stop_event.set()

        with _phase4_cli_env(
            tmp_path,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner,
            agent_client=agent_client,
            logger_name="localcolab.phase4.dropmidstream",
            wait_for_shutdown=_trigger_mid_stream_drop,
        ) as dirs:
            cache_store = BuildCacheStore(dirs["cache_dir"])
            _store_cached_fake_build(
                cache_store,
                tmp_path,
                build_id="llama-v1.1.1-sm75-p4-drop",
                script_bytes=script_bytes,
            )

            res = cli_runner.invoke(
                app,
                ["run", "test-org/MidStreamDrop-GGUF", "--port", str(_pick_free_port())],
            )
            assert res.exit_code == 0, res.output


# ---------------------------------------------------------------------------
# 6. `SIGTERM` / `SIGINT` clean shutdown
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_signal_during_run_cleanly_stops_gateway_tunnel_and_colab_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sig: signal.Signals,
) -> None:
    """`SIGTERM` / `SIGINT` during `localcolab run` stops gateway, SSH tunnel, and Colab runtime."""
    gpu_state_file = _install_fake_runtime_tools(tmp_path, monkeypatch, initial_gpu="T4")
    argv_log = tmp_path / "llama_server_argv.jsonl"
    script_bytes = _build_fake_llama_server_bytes(mode="happy", argv_log_path=argv_log)

    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)

    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _running_phase4_agent(tmp_path) as (
            _server,
            agent_client,
            _agent_work_dir,
        ),
    ):
        gguf_bytes = b"GGUF\x03\x00\x00\x00" + b"\x00" * 16 + b"\x06" * 4080
        hub.add_repo(
            "test-org/SignalModel-GGUF",
            files=[FakeHfRepoFile(path="Signal-Q4_K_M.gguf", content=gguf_bytes)],
            config_json=_small_llama_config_json(context_length=8192),
            tokenizer_config_json=_tool_tokenizer_json(),
        )
        fake_runner = FakePhase4ColabRunner(
            tmp_path / f"remote_{sig.name}",
            gpu_state_file=gpu_state_file,
        )
        opened_tunnels: list[InferenceTunnel] = []
        captured: dict[str, Any] = {}

        def _send_signal(
            session: ActiveGatewaySession,
            stop_event: threading.Event,
        ) -> None:
            captured["port"] = session.outcome.local_port
            assert opened_tunnels[0].is_running()
            os.kill(os.getpid(), sig)
            assert stop_event.is_set()

        with _phase4_cli_env(
            tmp_path,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner,
            agent_client=agent_client,
            logger_name=f"localcolab.phase4.{sig.name}",
            wait_for_shutdown=_send_signal,
            opened_tunnels=opened_tunnels,
        ) as dirs:
            cache_store = BuildCacheStore(dirs["cache_dir"])
            _store_cached_fake_build(
                cache_store,
                tmp_path,
                build_id=f"llama-v1.1.1-sm75-{sig.name}",
                script_bytes=script_bytes,
            )

            res = cli_runner.invoke(
                app,
                ["run", "test-org/SignalModel-GGUF", "--port", str(_pick_free_port())],
            )
            assert res.exit_code == 0, res.output
            assert "Stopped LocalColab session" in res.output

            # Gateway closed, SSH tunnel stopped, Colab runtime stopped, active state cleared.
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                assert probe.connect_ex(("127.0.0.1", captured["port"])) != 0
            assert len(opened_tunnels) == 1
            assert not opened_tunnels[0].is_running()
            assert len(fake_runner.stop_calls) == 1
            assert fake_runner.sessions == {}
            assert not (dirs["state_dir"] / "active_session.json").exists()
            assert signal.getsignal(signal.SIGINT) is orig_sigint
            assert signal.getsignal(signal.SIGTERM) is orig_sigterm


# ---------------------------------------------------------------------------
# 7. Separate control and inference tunnels & auth header stripping
# ---------------------------------------------------------------------------


def test_separate_control_and_inference_tunnels_and_auth_header_stripping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Control HTTPS server port != inference tunnel/server ports, and Bearer auth is stripped."""
    gpu_state_file = _install_fake_runtime_tools(tmp_path, monkeypatch, initial_gpu="T4")
    argv_log = tmp_path / "llama_server_argv.jsonl"
    headers_log = tmp_path / "llama_server_headers.jsonl"
    script_bytes = _build_fake_llama_server_bytes(
        mode="happy",
        argv_log_path=argv_log,
        headers_log_path=headers_log,
    )

    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _running_phase4_agent(tmp_path) as (
            agent_server,
            agent_client,
            _agent_work_dir,
        ),
    ):
        gguf_bytes = b"GGUF\x03\x00\x00\x00" + b"\x00" * 16 + b"\x07" * 4080
        hub.add_repo(
            "test-org/SeparationModel-GGUF",
            files=[FakeHfRepoFile(path="Sep-Q4_K_M.gguf", content=gguf_bytes)],
            config_json=_small_llama_config_json(context_length=8192),
            tokenizer_config_json=_tool_tokenizer_json(),
        )
        fake_runner = FakePhase4ColabRunner(
            tmp_path / "remote_sep",
            gpu_state_file=gpu_state_file,
        )
        opened_tunnels: list[InferenceTunnel] = []
        agent_events: list[str] = []
        captured: dict[str, Any] = {}

        def _check_separation_and_send_auth(
            session: ActiveGatewaySession,
            stop_event: threading.Event,
        ) -> None:
            captured["api_key"] = session.api_key
            captured["gateway_port"] = session.outcome.local_port
            captured["tunnel_local_port"] = opened_tunnels[0].upstream_port
            captured["llama_port"] = session.outcome.phase3.server_status.port

            # Send client requests carrying Authorization: Bearer lc_sk_...
            time.sleep(0.35)
            st, _, _ = _http_request(
                session.outcome.local_host,
                session.outcome.local_port,
                "POST",
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {session.api_key}"},
                body={
                    "model": "test-org/SeparationModel-GGUF",
                    "messages": [{"role": "user", "content": "Check header stripping"}],
                },
            )
            assert st == HTTPStatus.OK
            stop_event.set()

        with _phase4_cli_env(
            tmp_path,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner,
            agent_client=agent_client,
            logger_name="localcolab.phase4.separation",
            wait_for_shutdown=_check_separation_and_send_auth,
            opened_tunnels=opened_tunnels,
            agent_events=agent_events,
        ) as dirs:
            cache_store = BuildCacheStore(dirs["cache_dir"])
            _store_cached_fake_build(
                cache_store,
                tmp_path,
                build_id="llama-v1.1.1-sm75-p4-sep",
                script_bytes=script_bytes,
            )

            res = cli_runner.invoke(
                app,
                ["run", "test-org/SeparationModel-GGUF", "--port", str(_pick_free_port())],
            )
            assert res.exit_code == 0, res.output

            # Control server closed before inference tunnel opened, and all ports are distinct.
            assert agent_events.index("agent_close") < agent_events.index("inference_tunnel_open")
            ports = {
                agent_server.port,
                captured["llama_port"],
                captured["tunnel_local_port"],
                captured["gateway_port"],
            }
            assert len(ports) == 4, f"Expected 4 distinct loopback ports, got {ports}"

            # Authorization header and lc_sk_ key were NEVER forwarded to upstream llama-server.
            recorded_requests = [
                json.loads(line)
                for line in headers_log.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            assert recorded_requests
            for req in recorded_requests:
                hdrs = req["headers"]
                assert "authorization" not in hdrs, f"Authorization leaked to upstream: {hdrs}"
                for val in hdrs.values():
                    assert "lc_sk_" not in val
                    assert captured["api_key"] not in val
