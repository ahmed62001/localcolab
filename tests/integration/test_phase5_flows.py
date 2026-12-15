"""End-to-end Phase 5 integration tests.

All tests wire the real combined stack (`cli.app`, `ServeOrchestrator`,
`BuildCacheOrchestrator`, `LocalApiGateway`, `SessionLifecycle`,
`ColabCliAdapter`, `BuildCacheStore`, `AgentHttpsServer`, `AgentHttpsClient`,
`monitoring`, `logging`, `state`, and `install.sh`) using only local
`127.0.0.1` servers, mocked `CommandRunner` adapters, and isolated `tmp_path`
directories. Zero live Colab CLI calls and zero external network inference or
Colab calls are made.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import io
import json
import os
import shutil
import socket
import ssl
import subprocess
import sys
import textwrap
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import localcolab.build_orchestrator as build_orch_module
import localcolab.cli as cli_module
from localcolab.agent.build_llama import package_llama_build
from localcolab.agent.main import build_control_handler
from localcolab.agent.transfer_server import (
    AgentHttpsServer,
    generate_ephemeral_loopback_cert,
)
from localcolab.agent_bundle import AgentDeployer
from localcolab.cache import BuildCacheStore
from localcolab.cli import CliRuntime, _default_wait_for_shutdown, app
from localcolab.colab_cli import ColabCliAdapter
from localcolab.config import LocalColabConfig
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
from localcolab.monitoring import IdleMonitor, build_live_telemetry
from localcolab.protocol import (
    BUILD_PROFILE_VERSION,
    PINNED_LLAMA_CPP_COMMIT,
    PINNED_LLAMA_CPP_TAG,
    BuildProfile,
    IdleWarningEvent,
    PinnedBuildRelease,
    generate_control_secret,
)
from localcolab.serve_orchestrator import (
    ActiveGatewaySession,
    AgentSessionHandle,
    ServeOrchestrator,
)
from localcolab.ssh_forward import (
    AgentHttpsClient,
    InferenceTunnel,
    is_pid_alive,
    open_inference_tunnel,
)
from localcolab.state import SessionStore

REPO_ROOT = Path(__file__).resolve().parents[2]
cli_runner = CliRunner()


# ---------------------------------------------------------------------------
# Local loopback Fake HF Hub & Fake HTTPS GitHub Release Server
# ---------------------------------------------------------------------------


@dataclass
class FakeHfRepoFile:
    """Single file served by the local fake Hugging Face Hub."""

    path: str
    content: bytes
    reported_size: int | None = None
    sha256: str | None = None

    def resolved_sha256(self) -> str:
        return self.sha256 or hashlib.sha256(self.content).hexdigest()

    def resolved_size(self) -> int:
        return self.reported_size if self.reported_size is not None else len(self.content)


@dataclass
class FakeHfHub:
    """In-process fake Hugging Face Hub bound strictly to `127.0.0.1`."""

    server: ThreadingHTTPServer
    base_url: str
    repos: dict[str, dict[str, Any]] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add_repo(
        self,
        repo_id: str,
        *,
        revision: str = "main",
        files: Sequence[FakeHfRepoFile],
        config_json: dict[str, Any] | None = None,
        tokenizer_config_json: dict[str, Any] | None = None,
        commit_sha: str = "a" * 40,
    ) -> None:
        self.repos[repo_id] = {
            "revision": revision,
            "files": {f.path: f for f in files},
            "config_json": config_json,
            "tokenizer_config_json": tokenizer_config_json,
            "commit_sha": commit_sha,
        }


@contextlib.contextmanager
def _running_fake_hf_hub(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeHfHub]:
    hub = FakeHfHub(server=None, base_url="")  # type: ignore[arg-type]

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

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
                        entries.append(
                            {
                                "type": "file",
                                "path": f.path,
                                "size": f.resolved_size(),
                                "lfs": {
                                    "size": f.resolved_size(),
                                    "oid": f.resolved_sha256(),
                                },
                            }
                        )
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
                        "private": False,
                        "gated": False,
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
                req = urllib.request.Request(
                    rewritten,
                    data=url.data,
                    headers=dict(url.header_items()),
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
        local_url = f"{self._hub.base_url}{split.path}"
        if split.query:
            local_url = f"{local_url}?{split.query}"
        return self._inner.get_json(local_url, token=token)


@contextlib.contextmanager
def _https_release_server(
    tmp_path: Path,
    routes: dict[str, tuple[int, dict[str, str], bytes]],
) -> Iterator[tuple[int, ssl.SSLContext, list[str]]]:
    """Local loopback HTTPS server simulating GitHub Releases."""
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "rel_certs")
    requested_paths: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

        def do_GET(self) -> None:  # noqa: N802
            requested_paths.append(self.path)
            entry = routes.get(self.path)
            if entry is None:
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()
                return
            status, headers, body = entry
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    srv_ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    server.socket = srv_ctx.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client_ctx = ssl.create_default_context(cadata=cert_pem)
    try:
        yield int(server.server_address[1]), client_ctx, requested_paths
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# Fake runtime tools, fake `llama-server`, fake Colab runner, and CLI env
# ---------------------------------------------------------------------------


def _install_fake_runtime_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    initial_gpu: str = "T4",
    cuda_version: str = "13.0",
    glibc_version: str = "2.39",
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
            joined = " ".join(sys.argv)
            if "memory.used" in joined:
                if tier == "L4":
                    print("NVIDIA L4, 23034, 6400, 16634")
                else:
                    print("Tesla T4, 15360, 4200, 11160")
            elif "--query-gpu=" in joined:
                if tier == "L4":
                    print("NVIDIA L4, 8.9, 23034, 22500, 550.54.15")
                else:
                    print("Tesla T4, 7.5, 15360, 15000, 580.82.07")
            else:
                print("CUDA Version: {cuda_version}")
            """
        ),
        encoding="utf-8",
    )
    nvidia_smi.chmod(0o755)

    nvcc = bin_dir / "nvcc"
    nvcc.write_text(
        f"#!/bin/sh\necho 'Cuda compilation tools, release {cuda_version}, V{cuda_version}.0'\n",
        encoding="utf-8",
    )
    nvcc.chmod(0o755)

    ldd_bin = bin_dir / "ldd"
    ldd_bin.write_text(
        textwrap.dedent(
            f"""\
            #!/bin/sh
            if [ "$1" = "--version" ]; then
              echo "ldd (Ubuntu GLIBC {glibc_version}-0ubuntu1) {glibc_version}"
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


def _build_fake_llama_server_bytes(*, log_secret_line: str = "") -> bytes:
    """Build a standalone Python `llama-server` executable supporting OpenAI + `/slots`."""
    script = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import json
        import signal
        import sys
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        LOG_SECRET = {log_secret_line!r}

        if "--version" in sys.argv:
            print("version: v1.1.1 ({PINNED_LLAMA_CPP_COMMIT[:8]})", flush=True)
            sys.exit(0)

        def _parse_arg(flag: str, default: str = "") -> str:
            if flag in sys.argv:
                idx = sys.argv.index(flag)
                if idx + 1 < len(sys.argv):
                    return sys.argv[idx + 1]
            return default

        host = _parse_arg("--host", "127.0.0.1")
        port = int(_parse_arg("--port", "8081"))
        alias = _parse_arg("--alias", "test-org/model")

        if LOG_SECRET:
            print(LOG_SECRET, flush=True)

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return

            def _send_json(self, status: int, payload: object) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    self._send_json(200, {{"status": "ok"}})
                    return
                if self.path == "/slots":
                    self._send_json(
                        200,
                        [{{"id": 0, "is_processing": False}}, {{"id": 1, "is_processing": False}}],
                    )
                    return
                if self.path == "/v1/models":
                    self._send_json(
                        200,
                        {{"object": "list", "data": [{{"id": alias, "object": "model"}}]}},
                    )
                    return
                self._send_json(404, {{"error": "not_found"}})

            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/v1/chat/completions":
                    self._send_json(404, {{"error": "not_found"}})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                has_tools = bool(req.get("tools"))
                if req.get("stream") is True:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    c1 = (
                        b'data: {{"id":"cmpl-stream","choices":[{{"index":0,'
                        b'"delta":{{"content":"Hello"}}}}]}}\\n\\n'
                    )
                    c2 = (
                        b'data: {{"id":"cmpl-stream","choices":[{{"index":0,'
                        b'"delta":{{"content":" world"}}}}],'
                        b'"usage":{{"prompt_tokens":5,"completion_tokens":4,"total_tokens":9}}}}\\n\\n'
                    )
                    self.wfile.write(c1)
                    self.wfile.write(c2)
                    self.wfile.write(b"data: [DONE]\\n\\n")
                    self.wfile.flush()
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
                                "function": {{"name": "echo", "arguments": '{{"text":"ok"}}'}},
                            }}
                        ],
                    }}
                self._send_json(
                    200,
                    {{
                        "id": "cmpl-phase5",
                        "choices": [{{"index": 0, "message": message}}],
                        "usage": {{"prompt_tokens": 8, "completion_tokens": 6, "total_tokens": 14}},
                        "timings": {{"predicted_per_second": 48.0}},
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


def _package_fake_build(
    tmp_path: Path,
    *,
    build_id: str,
    script_bytes: bytes,
    gpu_name: str = "Tesla T4",
    compute_cap: str = "7.5",
    cuda_arch: str = "75",
    cuda_version: str = "13.0",
    driver_version: str = "580.82.07",
    glibc_version: str = "2.39",
) -> tuple[Path, Any]:
    bin_dir = tmp_path / f"pkg_{build_id}" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    binary = bin_dir / "llama-server"
    binary.write_bytes(script_bytes)
    binary.chmod(0o755)
    profile = BuildProfile(
        build_profile_version=BUILD_PROFILE_VERSION,
        llama_cpp_repo="https://github.com/ggml-org/llama.cpp.git",
        llama_cpp_tag=PINNED_LLAMA_CPP_TAG,
        llama_cpp_commit=PINNED_LLAMA_CPP_COMMIT,
        gpu_name=gpu_name,
        gpu_compute_capability=compute_cap,
        cuda_arch=cuda_arch,
        cuda_version=cuda_version,
        driver_version=driver_version,
        glibc_version=glibc_version,
    )
    return package_llama_build(
        bin_dir,
        tmp_path / f"pkg_{build_id}" / f"{build_id}.tar.gz",
        build_id=build_id,
        profile=profile,
        smoke_test_passed=True,
        created_at=datetime.now(UTC),
    )


class FakePhase5ColabRunner:
    """Mock `CommandRunner` powering real `ColabCliAdapter` across Phase 5 flows."""

    def __init__(
        self,
        remote_root: Path,
        *,
        gpu_state_file: Path | None = None,
        gpu_sequence: Sequence[str] = (),
        stop_leaves_active: bool = False,
    ) -> None:
        self.remote_root = remote_root
        self.gpu_state_file = gpu_state_file
        self.gpu_sequence = list(gpu_sequence)
        self.stop_leaves_active = stop_leaves_active
        self.commands: list[tuple[str, ...]] = []
        self.sessions: dict[str, dict[str, str]] = {}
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
            if self._alloc_count < len(self.gpu_sequence):
                actual_gpu = self.gpu_sequence[self._alloc_count].upper()
            elif "--gpu" in rest:
                actual_gpu = rest[rest.index("--gpu") + 1].upper()
            elif self.gpu_sequence:
                actual_gpu = self.gpu_sequence[-1].upper()
            else:
                actual_gpu = "T4"
            self._alloc_count += 1
            if self.gpu_state_file is not None:
                self.gpu_state_file.write_text(actual_gpu, encoding="utf-8")
            self.sessions[name] = {
                "endpoint": f"m-s-phase5-{self._alloc_count}",
                "hardware": actual_gpu,
                "shape": "standard",
                "variant": "GPU",
                "status": "RUNNING",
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
            if self.stop_leaves_active:
                return CommandResult(
                    args=cmd_tuple,
                    returncode=1,
                    stdout="",
                    stderr=f"Simulated stop failure for {name}\n",
                )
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
    def _factory(argv: Sequence[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        idx = list(argv).index("-L")
        parts = argv[idx + 1].split(":")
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
def _running_phase5_agent(
    tmp_path: Path,
    *,
    release_ssl_context: ssl.SSLContext | None = None,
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
        release_ssl_context=release_ssl_context,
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
def _phase5_cli_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    hub: FakeHfHub,
    fake_runner: FakePhase5ColabRunner,
    agent_client: Any,
    logger_name: str,
    wait_for_shutdown: Callable[[ActiveGatewaySession, threading.Event], None] | None = None,
    follow_max_polls: int | None = None,
    opened_tunnels: list[InferenceTunnel] | None = None,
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
            return AgentSessionHandle(
                deployer=AgentDeployer(),
                client=agent_client,
                close=lambda: None,
            )

        def _tunnel_factory(
            record: SessionRecord,
            info: ColabSessionInfo,
            remote_port: int,
        ) -> InferenceTunnel:
            _ = info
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
            remote_log_file=config.remote_log_file,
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
            follow_max_polls=follow_max_polls,
            verbose=verbose,
        )

    monkeypatch.setattr(cli_module, "build_runtime", _build_runtime)
    try:
        yield {
            "config_dir": config_dir,
            "state_dir": state_dir,
            "cache_dir": cache_dir,
            "log_dir": log_dir,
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


def _small_llama_config_json() -> dict[str, Any]:
    return {
        "architectures": ["LlamaForCausalLM"],
        "max_position_embeddings": 8192,
        "num_hidden_layers": 16,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 64,
        "hidden_size": 1024,
    }


def _tool_tokenizer_json() -> dict[str, Any]:
    return {"chat_template": "{% if tools %}{{ tools }}{% endif %}{{ messages }}"}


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
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


def _add_tinyllama_repo(hub: FakeHfHub, repo_id: str = "test-org/TinyLlama-GGUF") -> None:
    gguf_bytes = b"GGUF\x03\x00\x00\x00" + b"\x00" * 16 + b"\x00" * 4080
    hub.add_repo(
        repo_id,
        files=[
            FakeHfRepoFile(
                path="TinyLlama-Q4_K_M.gguf",
                content=gguf_bytes,
                reported_size=len(gguf_bytes),
            )
        ],
        config_json=_small_llama_config_json(),
        tokenizer_config_json=_tool_tokenizer_json(),
    )


# ---------------------------------------------------------------------------
# 1. End-to-end GitHub-release build download flow + status reporting
# ---------------------------------------------------------------------------


def test_github_release_build_download_e2e_and_status_reporting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loopback HTTPS release -> Agent SHA-256 + 7-point check -> `github_release` reported."""
    gpu_state_file = _install_fake_runtime_tools(
        tmp_path, monkeypatch, initial_gpu="T4", cuda_version="13.0", glibc_version="2.39"
    )
    build_id = "llama-v1.1.1-sm75-cuda13.0-1579b025"
    archive_path, meta = _package_fake_build(
        tmp_path,
        build_id=build_id,
        script_bytes=_build_fake_llama_server_bytes(),
    )
    archive_bytes = archive_path.read_bytes()

    with _https_release_server(
        tmp_path,
        routes={f"/{build_id}.tar.gz": (200, {"Content-Type": "application/gzip"}, archive_bytes)},
    ) as (rel_port, rel_ctx, requested_paths):
        pinned = PinnedBuildRelease(
            build_id=build_id,
            url=f"https://127.0.0.1:{rel_port}/{build_id}.tar.gz",
            archive_filename=f"{build_id}.tar.gz",
            archive_sha256=meta.archive_sha256,
            archive_size_bytes=meta.archive_size_bytes,
            binary_sha256=meta.binary_sha256,
            profile=meta.profile,
        )
        monkeypatch.setattr(build_orch_module, "PINNED_BUILD_RELEASES", (pinned,))

        with (
            _running_fake_hf_hub(monkeypatch) as hub,
            _running_phase5_agent(tmp_path, release_ssl_context=rel_ctx) as (
                _srv,
                agent_client,
                agent_work_dir,
            ),
        ):
            _add_tinyllama_repo(hub)
            fake_runner = FakePhase5ColabRunner(
                tmp_path / "remote_fs",
                gpu_state_file=gpu_state_file,
            )

            captured_status: dict[str, str] = {}

            def _check_status_while_running(
                session: ActiveGatewaySession,
                stop_event: threading.Event,
            ) -> None:
                _ = session
                status_res = cli_runner.invoke(app, ["status"])
                assert status_res.exit_code == 0, status_res.output
                captured_status["output"] = status_res.output
                stop_event.set()

            with _phase5_cli_env(
                tmp_path,
                monkeypatch,
                hub=hub,
                fake_runner=fake_runner,
                agent_client=agent_client,
                logger_name="localcolab.phase5.gh_e2e",
                wait_for_shutdown=_check_status_while_running,
            ) as dirs:
                # Local build cache stays empty — nothing uploaded from local machine.
                assert BuildCacheStore(dirs["cache_dir"]).list_builds() == []

                run_res = cli_runner.invoke(
                    app,
                    [
                        "run",
                        "https://huggingface.co/test-org/TinyLlama-GGUF",
                        "--port",
                        str(_pick_free_port()),
                    ],
                )
                assert run_res.exit_code == 0, run_res.output
                assert "Build transfer:    github_release" in run_res.output
                assert "Build transfer:    github_release" in captured_status["output"]
                assert f"/{build_id}.tar.gz" in requested_paths
                assert not (agent_work_dir / "build_work").exists()


# ---------------------------------------------------------------------------
# 2. GitHub-release failure flows (SHA-256 mismatch & HTTP 404/500, no silent fallback)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("failure_mode", ["sha_mismatch", "http_404", "http_500"])
def test_github_release_failures_do_not_silently_fallback_to_ssh_or_rebuild(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
) -> None:
    """Corrupted release or HTTP 404/500 fails clearly with ZERO silent SSH/rebuild fallback."""
    gpu_state_file = _install_fake_runtime_tools(
        tmp_path, monkeypatch, initial_gpu="T4", cuda_version="13.0", glibc_version="2.39"
    )
    build_id = "llama-v1.1.1-sm75-cuda13.0-1579b025"
    archive_path, meta = _package_fake_build(
        tmp_path,
        build_id=build_id,
        script_bytes=_build_fake_llama_server_bytes(),
    )
    good_bytes = archive_path.read_bytes()
    tampered_bytes = b"X" + good_bytes[1:]

    routes: dict[str, tuple[int, dict[str, str], bytes]] = {}
    if failure_mode == "sha_mismatch":
        routes[f"/{build_id}.tar.gz"] = (200, {}, tampered_bytes)
    elif failure_mode == "http_500":
        routes[f"/{build_id}.tar.gz"] = (500, {}, b"internal error")

    with _https_release_server(tmp_path, routes=routes) as (rel_port, rel_ctx, _):
        pinned = PinnedBuildRelease(
            build_id=build_id,
            url=f"https://127.0.0.1:{rel_port}/{build_id}.tar.gz",
            archive_filename=f"{build_id}.tar.gz",
            archive_sha256=meta.archive_sha256,
            archive_size_bytes=len(good_bytes),
            binary_sha256=meta.binary_sha256,
            profile=meta.profile,
        )
        monkeypatch.setattr(build_orch_module, "PINNED_BUILD_RELEASES", (pinned,))

        with (
            _running_fake_hf_hub(monkeypatch) as hub,
            _running_phase5_agent(tmp_path, release_ssl_context=rel_ctx) as (
                _srv,
                agent_client,
                agent_work_dir,
            ),
        ):
            _add_tinyllama_repo(hub)
            fake_runner = FakePhase5ColabRunner(
                tmp_path / "remote_fs",
                gpu_state_file=gpu_state_file,
            )

            upload_calls: list[str] = []
            orig_upload = agent_client.upload_build

            def _spy_upload(*args: Any, **kwargs: Any) -> Any:
                upload_calls.append(str(args[0]))
                return orig_upload(*args, **kwargs)

            monkeypatch.setattr(agent_client, "upload_build", _spy_upload)

            with _phase5_cli_env(
                tmp_path,
                monkeypatch,
                hub=hub,
                fake_runner=fake_runner,
                agent_client=agent_client,
                logger_name=f"localcolab.phase5.gh_fail_{failure_mode}",
            ) as dirs:
                # Pre-populate a valid local cache build to prove it is NOT silently used!
                BuildCacheStore(dirs["cache_dir"]).store_build(archive_path, meta)

                run_res = cli_runner.invoke(
                    app,
                    [
                        "run",
                        "https://huggingface.co/test-org/TinyLlama-GGUF",
                        "--build-transfer",
                        "auto",
                        "--port",
                        str(_pick_free_port()),
                    ],
                )
                assert run_res.exit_code != 0
                if failure_mode == "sha_mismatch":
                    assert "cache_corrupt" in run_res.output
                    assert "SHA-256 mismatch" in run_res.output
                else:
                    assert "build_failure" in run_res.output
                assert upload_calls == []
                assert not (agent_work_dir / "build_work").exists()
                assert fake_runner.sessions == {}


# ---------------------------------------------------------------------------
# 3. SSH loopback upload path preserved (unpinned GPU & explicit --build-transfer ssh-upload)
# ---------------------------------------------------------------------------


def test_ssh_loopback_upload_preserved_for_unpinned_and_explicit_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unpinned L4/CUDA 12.4 OR `--build-transfer ssh-upload` uses `ssh_loopback_upload`."""
    # Case A: Unpinned L4 / CUDA 12.4 with --build-transfer auto
    l4_dir = tmp_path / "case_l4"
    gpu_state_l4 = _install_fake_runtime_tools(
        l4_dir, monkeypatch, initial_gpu="L4", cuda_version="12.4", glibc_version="2.35"
    )
    l4_archive, l4_meta = _package_fake_build(
        l4_dir,
        build_id="llama-v1.1.1-sm89-cuda12.4-local",
        script_bytes=_build_fake_llama_server_bytes(),
        gpu_name="NVIDIA L4",
        compute_cap="8.9",
        cuda_arch="89",
        cuda_version="12.4",
        driver_version="550.54.15",
        glibc_version="2.35",
    )

    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _running_phase5_agent(l4_dir) as (_srv, agent_client, _work),
    ):
        _add_tinyllama_repo(hub)
        fake_runner = FakePhase5ColabRunner(l4_dir / "remote_fs", gpu_state_file=gpu_state_l4)
        status_out_a: dict[str, str] = {}

        def _wait_a(session: ActiveGatewaySession, stop_event: threading.Event) -> None:
            _ = session
            res = cli_runner.invoke(app, ["status"])
            assert res.exit_code == 0, res.output
            status_out_a["text"] = res.output
            stop_event.set()

        with _phase5_cli_env(
            l4_dir,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner,
            agent_client=agent_client,
            logger_name="localcolab.phase5.ssh_l4",
            wait_for_shutdown=_wait_a,
        ) as dirs:
            BuildCacheStore(dirs["cache_dir"]).store_build(l4_archive, l4_meta)
            run_a = cli_runner.invoke(
                app,
                [
                    "run",
                    "https://huggingface.co/test-org/TinyLlama-GGUF",
                    "--gpu",
                    "L4",
                    "--build-transfer",
                    "auto",
                    "--port",
                    str(_pick_free_port()),
                ],
            )
            assert run_a.exit_code == 0, run_a.output
            assert "Build transfer:    ssh_loopback_upload" in run_a.output
            assert "Build transfer:    ssh_loopback_upload" in status_out_a["text"]

    # Case B: Pinned T4 runtime with explicit `--build-transfer ssh-upload` skips release server
    t4_dir = tmp_path / "case_t4_explicit"
    gpu_state_t4 = _install_fake_runtime_tools(
        t4_dir, monkeypatch, initial_gpu="T4", cuda_version="13.0", glibc_version="2.39"
    )
    t4_archive, t4_meta = _package_fake_build(
        t4_dir,
        build_id="llama-v1.1.1-sm75-cuda13.0-local",
        script_bytes=_build_fake_llama_server_bytes(),
    )
    with _https_release_server(t4_dir, routes={}) as (rel_port, rel_ctx, requested_paths):
        pinned = PinnedBuildRelease(
            build_id="llama-v1.1.1-sm75-cuda13.0-1579b025",
            url=f"https://127.0.0.1:{rel_port}/should-not-be-fetched.tar.gz",
            archive_filename="should-not-be-fetched.tar.gz",
            archive_sha256=t4_meta.archive_sha256,
            archive_size_bytes=t4_meta.archive_size_bytes,
            binary_sha256=t4_meta.binary_sha256,
            profile=t4_meta.profile,
        )
        monkeypatch.setattr(build_orch_module, "PINNED_BUILD_RELEASES", (pinned,))
        with (
            _running_fake_hf_hub(monkeypatch) as hub,
            _running_phase5_agent(t4_dir, release_ssl_context=rel_ctx) as (
                _srv,
                agent_client,
                _work,
            ),
        ):
            _add_tinyllama_repo(hub)
            fake_runner = FakePhase5ColabRunner(t4_dir / "remote_fs", gpu_state_file=gpu_state_t4)
            with _phase5_cli_env(
                t4_dir,
                monkeypatch,
                hub=hub,
                fake_runner=fake_runner,
                agent_client=agent_client,
                logger_name="localcolab.phase5.ssh_explicit",
                wait_for_shutdown=lambda _s, ev: ev.set(),
            ) as dirs:
                BuildCacheStore(dirs["cache_dir"]).store_build(t4_archive, t4_meta)
                run_b = cli_runner.invoke(
                    app,
                    [
                        "run",
                        "https://huggingface.co/test-org/TinyLlama-GGUF",
                        "--build-transfer",
                        "ssh-upload",
                        "--port",
                        str(_pick_free_port()),
                    ],
                )
                assert run_b.exit_code == 0, run_b.output
                assert "Build transfer:    ssh_loopback_upload" in run_b.output
                assert requested_paths == []


# ---------------------------------------------------------------------------
# 4. Full `status` flow (live measured telemetry + unavailable fallback)
# ---------------------------------------------------------------------------


def test_full_status_shows_measured_telemetry_and_marks_unavailable_when_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live telemetry -> `status` shows measured metrics; missing -> `unavailable`."""
    gpu_state = _install_fake_runtime_tools(
        tmp_path, monkeypatch, initial_gpu="T4", cuda_version="13.0", glibc_version="2.39"
    )
    archive_path, meta = _package_fake_build(
        tmp_path,
        build_id="llama-v1.1.1-sm75-status",
        script_bytes=_build_fake_llama_server_bytes(),
    )

    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _running_phase5_agent(tmp_path) as (_srv, agent_client, _work),
    ):
        _add_tinyllama_repo(hub)
        fake_runner = FakePhase5ColabRunner(tmp_path / "remote_fs", gpu_state_file=gpu_state)
        observed: dict[str, str] = {}

        def _drive_traffic_and_check_status(
            session: ActiveGatewaySession,
            stop_event: threading.Event,
        ) -> None:
            time.sleep(0.35)
            status_code, _, _ = _http_request(
                session.outcome.local_host,
                session.outcome.local_port,
                "POST",
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {session.api_key}"},
                body={
                    "model": "test-org/TinyLlama-GGUF",
                    "messages": [{"role": "user", "content": "Measure status"}],
                },
            )
            assert status_code == 200

            agent_metrics = agent_client.collect_metrics()
            live_snap = build_live_telemetry(
                session,
                idle_monitor=session.idle_monitor or IdleMonitor(),
                agent_metrics=agent_metrics,
                warnings=session.outcome.readiness.warnings,
            )
            assert isinstance(session.store, SessionStore)
            session.store.save_telemetry(live_snap)

            res_live = cli_runner.invoke(app, ["status"])
            assert res_live.exit_code == 0, res_live.output
            observed["live"] = res_live.output

            # Remove telemetry & readiness speed/latency to test strict unavailable labeling
            session.store.clear_telemetry()
            rec = session.store.get_active()
            assert rec is not None
            session.store.update_active(
                rec.model_copy(update={"readiness_speed_tok_s": None, "readiness_latency_ms": None})
            )
            res_no_tel = cli_runner.invoke(app, ["status"])
            assert res_no_tel.exit_code == 0, res_no_tel.output
            observed["no_telemetry"] = res_no_tel.output

            stop_event.set()

        with _phase5_cli_env(
            tmp_path,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner,
            agent_client=agent_client,
            logger_name="localcolab.phase5.status",
            wait_for_shutdown=_drive_traffic_and_check_status,
        ) as dirs:
            BuildCacheStore(dirs["cache_dir"]).store_build(archive_path, meta)
            run_res = cli_runner.invoke(
                app,
                [
                    "run",
                    "https://huggingface.co/test-org/TinyLlama-GGUF",
                    "--build-transfer",
                    "ssh-upload",
                    "--port",
                    str(_pick_free_port()),
                ],
            )
            assert run_res.exit_code == 0, run_res.output

            live_out = observed["live"]
            assert "VRAM total:        15360 MiB (measured)" in live_out
            assert "VRAM used:         4200 MiB (measured)" in live_out
            assert "Running requests:  0 (measured)" in live_out
            assert "Queued requests:   0 (measured)" in live_out
            assert "(measured)" in live_out
            assert "Token counts:      prompt=" in live_out
            assert "tok/s (measured)" in live_out
            assert "avg=" in live_out and "last=" in live_out
            assert "Connection health: healthy (measured;" in live_out
            assert "Agent health:      healthy (measured)" in live_out
            assert "llama-server health: ready (measured)" in live_out
            assert "Build transfer:    ssh_loopback_upload" in live_out
            assert "Idle duration:     0s (measured)" in live_out

            no_tel_out = observed["no_telemetry"]
            assert "VRAM used:         unavailable" in no_tel_out
            assert "Running requests:  unavailable" in no_tel_out
            assert "Queued requests:   unavailable" in no_tel_out
            assert "Total requests:    unavailable" in no_tel_out
            assert "Token counts:      unavailable" in no_tel_out
            assert "Generation speed:  unavailable" in no_tel_out
            assert "Request latency:   unavailable" in no_tel_out
            assert "Connection health: unavailable" in no_tel_out
            assert "Agent health:      unavailable" in no_tel_out
            assert "llama-server health: unavailable" in no_tel_out
            assert "Idle duration:     unavailable" in no_tel_out


# ---------------------------------------------------------------------------
# 5. Multi-source redacted `logs` + `--follow` flow
# ---------------------------------------------------------------------------


def test_multisource_redacted_logs_and_follow_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`logs` merges `[cli]`, `[agent]`, `[llama-server]` in order and redacts secrets."""
    gpu_state = _install_fake_runtime_tools(
        tmp_path, monkeypatch, initial_gpu="T4", cuda_version="13.0", glibc_version="2.39"
    )
    leaked_hf = "hf_SecretPhase5HuggingFaceToken12345"
    leaked_ctrl = "ctrl_secret_phase5_token_999999"
    leaked_bearer = "lc_sk_phase5_leaked_bearer_token_abc"
    monkeypatch.setenv("PHASE5_HF_TOKEN", leaked_hf)

    archive_path, meta = _package_fake_build(
        tmp_path,
        build_id="llama-v1.1.1-sm75-logs",
        script_bytes=_build_fake_llama_server_bytes(
            log_secret_line=(
                f"2026-12-13T12:00:02Z llama-server startup Authorization: Bearer {leaked_bearer}"
            )
        ),
    )

    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _running_phase5_agent(tmp_path) as (_srv, agent_client, agent_work_dir),
    ):
        _add_tinyllama_repo(hub)
        # Seed Agent log containing a secret before server startup
        agent_work_dir.mkdir(parents=True, exist_ok=True)
        (agent_work_dir / "agent.stdout.log").write_text(
            f"2026-12-13T12:00:01Z Agent started with X-LocalColab-Control-Secret: {leaked_ctrl}\n",
            encoding="utf-8",
        )
        fake_runner = FakePhase5ColabRunner(tmp_path / "remote_fs", gpu_state_file=gpu_state)
        captured_logs: dict[str, str] = {}

        def _inspect_logs(session: ActiveGatewaySession, stop_event: threading.Event) -> None:
            log_file = Path(captured_logs["log_dir"]) / "localcolab.log"
            remote_log_file = Path(captured_logs["log_dir"]) / "remote.log"
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(
                    f"2026-12-13T12:00:00Z [cli] CLI init token={leaked_hf} key={session.api_key}\n"
                )
            with remote_log_file.open("a", encoding="utf-8") as fh:
                fh.write(
                    "2026-12-13T12:00:03Z [llama-server] served "
                    f"Authorization: Bearer {session.api_key}\n"
                )

            all_res = cli_runner.invoke(app, ["logs", "--lines", "50"])
            assert all_res.exit_code == 0, all_res.output
            captured_logs["all"] = all_res.output

            agent_res = cli_runner.invoke(app, ["logs", "--source", "agent"])
            assert agent_res.exit_code == 0, agent_res.output
            captured_logs["agent"] = agent_res.output

            srv_res = cli_runner.invoke(app, ["logs", "--source", "llama-server"])
            assert srv_res.exit_code == 0, srv_res.output
            captured_logs["llama_server"] = srv_res.output

            follow_res = cli_runner.invoke(app, ["logs", "--lines", "50", "--follow"])
            assert follow_res.exit_code == 0, follow_res.output
            captured_logs["follow"] = follow_res.output
            captured_logs["api_key"] = session.api_key
            stop_event.set()

        with _phase5_cli_env(
            tmp_path,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner,
            agent_client=agent_client,
            logger_name="localcolab.phase5.logs",
            wait_for_shutdown=_inspect_logs,
            follow_max_polls=1,
        ) as dirs:
            captured_logs["log_dir"] = str(dirs["log_dir"])
            BuildCacheStore(dirs["cache_dir"]).store_build(archive_path, meta)

            run_res = cli_runner.invoke(
                app,
                [
                    "run",
                    "https://huggingface.co/test-org/TinyLlama-GGUF",
                    "--hf-token-env",
                    "PHASE5_HF_TOKEN",
                    "--build-transfer",
                    "ssh-upload",
                    "--port",
                    str(_pick_free_port()),
                ],
            )
            assert run_res.exit_code == 0, run_res.output

            all_out = captured_logs["all"]
            assert "[cli]" in all_out
            assert "[agent]" in all_out
            assert "[llama-server]" in all_out
            # Chronological order check
            pos_cli = all_out.index("2026-12-13T12:00:00Z [cli]")
            pos_agent = all_out.index("2026-12-13T12:00:01Z [agent]")
            pos_srv = all_out.index("2026-12-13T12:00:03Z [llama-server]")
            assert pos_cli < pos_agent < pos_srv

            # Source filters
            assert "[agent]" in captured_logs["agent"]
            assert "[llama-server]" not in captured_logs["agent"]
            assert "[llama-server]" in captured_logs["llama_server"]
            assert "[agent]" not in captured_logs["llama_server"]

            # Follow output includes redacted entries
            assert "[agent]" in captured_logs["follow"]
            assert "[llama-server]" in captured_logs["follow"]

            # Zero secret leakage across all outputs
            for out in (
                captured_logs["all"],
                captured_logs["agent"],
                captured_logs["llama_server"],
                captured_logs["follow"],
            ):
                assert leaked_hf not in out
                assert leaked_ctrl not in out
                assert leaked_bearer not in out
                assert captured_logs["api_key"] not in out
                assert "[REDACTED]" in out


# ---------------------------------------------------------------------------
# 6. Quick `restart` flow (cache reuse, new API key, diff reporting, disconnected recovery note)
# ---------------------------------------------------------------------------


def test_quick_restart_reuses_cache_rotates_api_key_reports_diff_and_handles_disconnect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`restart` reuses settings & cache, re-downloads model, rotates API key, reports diffs."""
    gpu_state = _install_fake_runtime_tools(
        tmp_path, monkeypatch, initial_gpu="T4", cuda_version="12.4", glibc_version="2.35"
    )
    script_bytes = _build_fake_llama_server_bytes()
    t4_archive, t4_meta = _package_fake_build(
        tmp_path,
        build_id="llama-v1.1.1-sm75-restart",
        script_bytes=script_bytes,
        gpu_name="Tesla T4",
        compute_cap="7.5",
        cuda_arch="75",
        cuda_version="12.4",
        driver_version="550.54.15",
        glibc_version="2.35",
    )
    l4_archive, l4_meta = _package_fake_build(
        tmp_path,
        build_id="llama-v1.1.1-sm89-restart",
        script_bytes=script_bytes,
        gpu_name="NVIDIA L4",
        compute_cap="8.9",
        cuda_arch="89",
        cuda_version="12.4",
        driver_version="550.54.15",
        glibc_version="2.35",
    )

    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _running_phase5_agent(tmp_path) as (_srv, agent_client, agent_work_dir),
    ):
        _add_tinyllama_repo(hub)
        # First run allocates T4, restart allocates L4, disconnected restart allocates L4
        fake_runner = FakePhase5ColabRunner(
            tmp_path / "remote_fs",
            gpu_state_file=gpu_state,
            gpu_sequence=("T4", "L4", "L4"),
        )

        download_calls: list[str] = []
        orig_download = agent_client.download_model

        def _spy_download(*args: Any, **kwargs: Any) -> Any:
            download_calls.append(args[0].download_id)
            return orig_download(*args, **kwargs)

        monkeypatch.setattr(agent_client, "download_model", _spy_download)

        phase_keys: list[str] = []
        port = _pick_free_port()

        def _capture_and_leave_active(
            session: ActiveGatewaySession,
            stop_event: threading.Event,
        ) -> None:
            _ = stop_event
            phase_keys.append(session.api_key)
            # Allow readiness burst to replenish the 4 req/s admission bucket
            time.sleep(0.35)
            code, _, _ = _http_request(
                session.outcome.local_host,
                session.outcome.local_port,
                "GET",
                "/v1/models",
                headers={"Authorization": f"Bearer {session.api_key}"},
            )
            assert code == 200
            if len(phase_keys) >= 2:
                # Verify old key is rejected by the restarted gateway!
                time.sleep(0.35)
                old_code, _, _ = _http_request(
                    session.outcome.local_host,
                    session.outcome.local_port,
                    "GET",
                    "/v1/models",
                    headers={"Authorization": f"Bearer {phase_keys[0]}"},
                )
                assert old_code == 401
            # Return without setting stop_event so active_session.json stays persisted for restart!

        with _phase5_cli_env(
            tmp_path,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner,
            agent_client=agent_client,
            logger_name="localcolab.phase5.restart",
            wait_for_shutdown=_capture_and_leave_active,
        ) as dirs:
            cache_store = BuildCacheStore(dirs["cache_dir"])
            cache_store.store_build(t4_archive, t4_meta)
            cache_store.store_build(l4_archive, l4_meta)

            # 1. Initial run on T4
            run_res = cli_runner.invoke(
                app,
                [
                    "run",
                    "https://huggingface.co/test-org/TinyLlama-GGUF",
                    "--build-transfer",
                    "ssh-upload",
                    "--port",
                    str(port),
                ],
            )
            assert run_res.exit_code == 0, run_res.output
            active_file = dirs["state_dir"] / "active_session.json"
            rec1 = SessionRecord.model_validate_json(active_file.read_text(encoding="utf-8"))
            assert rec1.actual_gpu == "T4"

            # Simulate higher context/parallel difference recorded in previous session
            rec1_diff = rec1.model_copy(
                update={
                    "selected_quant": "Q3_K_M",
                    "selected_context": 4096,
                    "parallel_slots": 2,
                }
            )
            SessionStore(dirs["state_dir"]).update_active(rec1_diff)

            # 2. Quick restart -> L4 + rotated API key + diff reporting
            restart_res = cli_runner.invoke(app, ["restart"])
            assert restart_res.exit_code == 0, restart_res.output
            assert "Restart summary:" in restart_res.output
            assert "GPU change:        T4 -> L4" in restart_res.output
            assert "Quantization:      Q3_K_M -> Q4_K_M" in restart_res.output
            assert "Context length:    4096 -> 8192" in restart_res.output
            assert "Parallel target:   2 -> 4" in restart_res.output
            assert "reused cached build" in restart_res.output
            assert "ssh_loopback_upload" in restart_res.output
            assert len(phase_keys) == 2
            assert phase_keys[0] != phase_keys[1]
            assert len(download_calls) == 2
            assert not (agent_work_dir / "build_work").exists()

            # 3. Disconnected previous session -> restart creates fresh session without recovery
            rec2 = SessionRecord.model_validate_json(active_file.read_text(encoding="utf-8"))
            SessionStore(dirs["state_dir"]).update_active(
                rec2.model_copy(update={"status": SessionStatus.DISCONNECTED})
            )
            restart_disc = cli_runner.invoke(app, ["restart"])
            assert restart_disc.exit_code == 0, restart_disc.output
            assert "Previous session was disconnected" in restart_disc.output
            assert "did not claim recovery" in restart_disc.output or (
                "instead of claiming recovery" in restart_disc.output
            )
            assert len(phase_keys) == 3
            assert len(set(phase_keys)) == 3
            assert len(download_calls) == 3

            # Clean stop
            stop_res = cli_runner.invoke(app, ["stop"])
            assert stop_res.exit_code == 0, stop_res.output


# ---------------------------------------------------------------------------
# 7. Immediate `stop` flow + process-group cleanup + unconfirmed cleanup handling
# ---------------------------------------------------------------------------


def test_immediate_stop_terminates_process_group_and_handles_unconfirmed_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`stop` kills tracked process group (0 orphans); unconfirmed release marks cleanup_unknown."""
    # Spawn a real child process in its own session that spawns a grandchild in the same PGID.
    pid_file = tmp_path / "grandchild.pid"
    child_code = (
        "import os, subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"open({str(pid_file)!r}, 'w').write(str(p.pid)); "
        "time.sleep(60)"
    )
    child_proc = subprocess.Popen(
        [sys.executable, "-c", child_code],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 5.0
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert pid_file.exists(), "Grandchild process did not start in time"
        grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
        assert is_pid_alive(child_proc.pid)
        assert is_pid_alive(grandchild_pid)

        fake_runner = FakePhase5ColabRunner(tmp_path / "remote_fs")
        fake_runner.sessions["localcolab-stop1"] = {
            "endpoint": "m-s-stop1",
            "hardware": "T4",
            "shape": "standard",
            "variant": "GPU",
            "status": "RUNNING",
        }
        with (
            _running_fake_hf_hub(monkeypatch) as hub,
            _phase5_cli_env(
                tmp_path,
                monkeypatch,
                hub=hub,
                fake_runner=fake_runner,
                agent_client=object(),
                logger_name="localcolab.phase5.stop",
            ) as dirs,
        ):
            store = SessionStore(dirs["state_dir"])
            now = datetime.now(UTC)
            rec = SessionRecord(
                session_id="sess-stop-1",
                colab_session_name="localcolab-stop1",
                colab_endpoint="m-s-stop1",
                model_input="test-org/model",
                actual_gpu="T4",
                local_port=8080,
                status=SessionStatus.READY,
                created_at=now,
                updated_at=now,
                tunnel_pids=[child_proc.pid],
            )
            store.begin_provisioning(rec)

            stop_res = cli_runner.invoke(app, ["stop"])
            assert stop_res.exit_code == 0, stop_res.output
            assert "Local access closed: yes" in stop_res.output
            assert "Remote release:      confirmed" in stop_res.output
            assert "0 orphaned local processes" in stop_res.output
            assert "State cleared:       yes" in stop_res.output
            assert fake_runner.stop_calls == ["localcolab-stop1"]
            assert fake_runner.sessions == {}
            assert not (dirs["state_dir"] / "active_session.json").exists()

            # Wait briefly for OS reaping / exit of child & grandchild
            child_proc.wait(timeout=3.0)
            wait_gc = time.monotonic() + 3.0
            while is_pid_alive(grandchild_pid) and time.monotonic() < wait_gc:
                time.sleep(0.05)
            assert not is_pid_alive(child_proc.pid)
            assert not is_pid_alive(grandchild_pid)
    finally:
        if child_proc.poll() is None:
            child_proc.kill()
            child_proc.wait(timeout=2.0)

    # Unconfirmed remote cleanup does NOT claim release and marks cleanup_unknown
    fail_dir = tmp_path / "unconfirmed"
    fake_runner_fail = FakePhase5ColabRunner(fail_dir / "remote_fs", stop_leaves_active=True)
    fake_runner_fail.sessions["localcolab-stuck1"] = {
        "endpoint": "m-s-stuck1",
        "hardware": "T4",
        "shape": "standard",
        "variant": "GPU",
        "status": "RUNNING",
    }
    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _phase5_cli_env(
            fail_dir,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner_fail,
            agent_client=object(),
            logger_name="localcolab.phase5.stop_fail",
        ) as dirs,
    ):
        store = SessionStore(dirs["state_dir"])
        now = datetime.now(UTC)
        store.begin_provisioning(
            SessionRecord(
                session_id="sess-stuck-1",
                colab_session_name="localcolab-stuck1",
                colab_endpoint="m-s-stuck1",
                model_input="test-org/model",
                actual_gpu="T4",
                local_port=8080,
                status=SessionStatus.READY,
                created_at=now,
                updated_at=now,
            )
        )
        fail_res = cli_runner.invoke(app, ["stop"])
        assert fail_res.exit_code != 0
        assert "cleanup_failure" in fail_res.output
        assert "colab stop -s localcolab-stuck1" in fail_res.output
        assert "colab sessions" in fail_res.output
        assert "confirmed (Colab runtime released)" not in fail_res.output
        persisted = store.get_active()
        assert persisted is not None
        assert persisted.status == SessionStatus.CLEANUP_UNKNOWN


# ---------------------------------------------------------------------------
# 8. Idle warning flow (emitted & repeated without auto-stop)
# ---------------------------------------------------------------------------


def test_idle_warning_emitted_and_repeated_without_auto_stopping_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Synthetic clock advances past threshold -> warning repeats, session stays READY."""
    gpu_state = _install_fake_runtime_tools(
        tmp_path, monkeypatch, initial_gpu="T4", cuda_version="13.0", glibc_version="2.39"
    )
    archive_path, meta = _package_fake_build(
        tmp_path,
        build_id="llama-v1.1.1-sm75-idle",
        script_bytes=_build_fake_llama_server_bytes(),
    )

    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _running_phase5_agent(tmp_path) as (_srv, agent_client, _work),
    ):
        _add_tinyllama_repo(hub)
        fake_runner = FakePhase5ColabRunner(tmp_path / "remote_fs", gpu_state_file=gpu_state)
        emitted_warnings: list[IdleWarningEvent] = []
        observed: dict[str, Any] = {}

        def _exercise_idle_warnings(
            session: ActiveGatewaySession,
            stop_event: threading.Event,
        ) -> None:
            t0 = datetime.now(UTC)
            clock_box = [t0]

            class _SyntheticDatetime:
                @staticmethod
                def now(tz: Any = None) -> datetime:
                    return clock_box[0] if tz is None else clock_box[0].astimezone(tz)

            monitor = IdleMonitor(
                started_at=t0,
                warn_after_seconds=900.0,
                repeat_interval_seconds=900.0,
            )
            inner_stop = threading.Event()

            def _run_wait_loop() -> None:
                with monkeypatch.context() as mp:
                    mp.setattr("localcolab.monitoring.datetime", _SyntheticDatetime)
                    _default_wait_for_shutdown(
                        session,
                        inner_stop,
                        idle_monitor=monitor,
                        store=session.store,
                        logger=session.logger,
                        telemetry_interval=0.05,
                        on_warning=emitted_warnings.append,
                    )

            t = threading.Thread(target=_run_wait_loop, daemon=True)
            t.start()
            try:
                # Advance past initial 900s threshold -> first warning
                clock_box[0] = t0 + timedelta(seconds=905)
                deadline = time.monotonic() + 3.0
                while len(emitted_warnings) < 1 and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert len(emitted_warnings) == 1

                # Advance another 900s -> repeated warning
                clock_box[0] = t0 + timedelta(seconds=1810)
                deadline = time.monotonic() + 3.0
                while len(emitted_warnings) < 2 and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert len(emitted_warnings) >= 2
            finally:
                inner_stop.set()
                t.join(timeout=3.0)

            # Session is STILL READY and gateway STILL serves requests (never auto-stopped!)
            assert session.store is not None
            rec = session.store.get_active()
            assert rec is not None
            observed["status_while_idle"] = rec.status
            observed["stop_calls_while_idle"] = list(fake_runner.stop_calls)
            time.sleep(0.35)
            code, _, _ = _http_request(
                session.outcome.local_host,
                session.outcome.local_port,
                "GET",
                "/v1/models",
                headers={"Authorization": f"Bearer {session.api_key}"},
            )
            observed["gateway_http_while_idle"] = code
            stop_event.set()

        with _phase5_cli_env(
            tmp_path,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner,
            agent_client=agent_client,
            logger_name="localcolab.phase5.idle",
            wait_for_shutdown=_exercise_idle_warnings,
        ) as dirs:
            BuildCacheStore(dirs["cache_dir"]).store_build(archive_path, meta)
            run_res = cli_runner.invoke(
                app,
                [
                    "run",
                    "https://huggingface.co/test-org/TinyLlama-GGUF",
                    "--build-transfer",
                    "ssh-upload",
                    "--port",
                    str(_pick_free_port()),
                ],
            )
            assert run_res.exit_code == 0, run_res.output
            assert len(emitted_warnings) >= 2
            assert emitted_warnings[0].warning_count == 1
            assert emitted_warnings[1].warning_count == 2
            assert "will NOT automatically stop" in emitted_warnings[0].message
            assert observed["status_while_idle"] == SessionStatus.READY
            assert observed["stop_calls_while_idle"] == []
            assert observed["gateway_http_while_idle"] == 200


# ---------------------------------------------------------------------------
# 9. Fresh Linux installation flow (`install.sh --method uv` & `--method pipx`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["uv", "pipx"])
def test_fresh_linux_install_uv_and_pipx_isolated(tmp_path: Path, method: str) -> None:
    """`install.sh --method uv|pipx` installs isolated and passes `--version`/`--help`."""
    install_sh = REPO_ROOT / "install.sh"
    assert install_sh.is_file()

    env = os.environ.copy()
    if method == "uv":
        bin_dir = tmp_path / "uv_bin"
        env["UV_TOOL_DIR"] = str(tmp_path / "uv_tools")
        env["UV_TOOL_BIN_DIR"] = str(bin_dir)
    else:
        bin_dir = tmp_path / "pipx_bin"
        env["PIPX_HOME"] = str(tmp_path / "pipx_home")
        env["PIPX_BIN_DIR"] = str(bin_dir)

    install_proc = subprocess.run(
        [str(install_sh), "--method", method, "--from", str(REPO_ROOT)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert install_proc.returncode == 0, install_proc.stderr + "\n" + install_proc.stdout

    installed_bin = bin_dir / "localcolab"
    assert installed_bin.is_file(), f"Missing installed binary at {installed_bin}"

    ver_proc = subprocess.run(
        [str(installed_bin), "--version"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert ver_proc.returncode == 0, ver_proc.stderr
    assert "localcolab 1.0.0" in ver_proc.stdout

    help_proc = subprocess.run(
        [str(installed_bin), "--help"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "Usage:" in help_proc.stdout
    assert "MIT License" in help_proc.stdout
