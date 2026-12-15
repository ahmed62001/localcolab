"""End-to-end Phase 3 integration tests.

All tests wire the real combined stack (`cli.app`, `ServeOrchestrator`,
`SessionLifecycle`, `ColabCliAdapter`, `BuildCacheOrchestrator`, `BuildCacheStore`,
`AgentDeployer`, `AgentHttpsClient`, `AgentHttpsServer`, `build_control_handler`,
`DownloadJobManager`, `LlamaServerManager`, `huggingface`, `gpu_selection`, and
`quant_selection`) using only local `127.0.0.1` `ThreadingHTTPServer`s, mocked
`CommandRunner` outputs, and isolated `tmp_path` directories. Zero live Colab
CLI calls and zero external network calls are made.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import platform
import shutil
import stat
import sys
import textwrap
import threading
import urllib.parse
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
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
from localcolab.errors import NoSuitableQuantError, OomExhaustedError
from localcolab.huggingface import HfHttpClient, UrllibHfHttpClient
from localcolab.lifecycle import SessionLifecycle
from localcolab.logging import SecretRegistry, configure_logging
from localcolab.models import AuthMode, ColabSessionInfo, CommandResult, SessionRecord
from localcolab.protocol import (
    PINNED_LLAMA_CPP_COMMIT,
    BuildProfile,
    LlamaServerState,
    generate_control_secret,
)
from localcolab.serve_orchestrator import AgentSessionHandle, ServeOrchestrator
from localcolab.ssh_forward import AgentHttpsClient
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
# Fake runtime tools (`nvidia-smi`, `nvcc`, `ldd`) & fake `llama-server`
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
) -> bytes:
    """Create a standalone Python `llama-server` test executable supporting HTTP and OOM modes."""
    script = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import json
        import signal
        import sys
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from pathlib import Path

        MODE = {mode!r}
        ARGV_LOG = Path({str(argv_log_path)!r})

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

        if MODE == "always_oom":
            print("cudaMalloc failed: out of memory", flush=True)
            sys.exit(1)

        if MODE == "oom_on_parallel_4":
            parallel = int(_parse_arg("--parallel", "1"))
            if parallel >= 4:
                print("cudaMalloc failed: out of memory", flush=True)
                sys.exit(1)

        host = _parse_arg("--host", "127.0.0.1")
        port = int(_parse_arg("--port", "8081"))

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return

            def _send_json(self, status: int, payload: dict) -> None:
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
                self._send_json(404, {{"error": "not_found"}})

            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/v1/chat/completions":
                    self._send_json(404, {{"error": "not_found"}})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                has_tools = bool(req.get("tools"))

                if MODE == "tool_unsupported" and has_tools:
                    self._send_json(
                        400,
                        {{"error": {{"message": "tools are not supported by template"}}}},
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
                    {{"id": "cmpl-phase3", "choices": [{{"index": 0, "message": message}}]}},
                )

        class ReusableThreadingHTTPServer(ThreadingHTTPServer):
            allow_reuse_address = True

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
# Fake Colab CLI runner & integrated real Agent server
# ---------------------------------------------------------------------------


class FakePhase3ColabRunner:
    """Mock `CommandRunner` powering real `ColabCliAdapter` across Phase 3 flows."""

    def __init__(
        self,
        remote_root: Path,
        *,
        fail_gpus: set[str] | None = None,
        gpu_state_file: Path | None = None,
        unauthenticated_sessions_result: CommandResult | None = None,
    ) -> None:
        self.remote_root = remote_root
        self.fail_gpus = {g.upper() for g in (fail_gpus or set())}
        self.gpu_state_file = gpu_state_file
        self.unauthenticated_sessions_result = unauthenticated_sessions_result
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
            if self.unauthenticated_sessions_result is not None:
                return CommandResult(
                    args=cmd_tuple,
                    returncode=self.unauthenticated_sessions_result.returncode,
                    stdout=self.unauthenticated_sessions_result.stdout,
                    stderr=self.unauthenticated_sessions_result.stderr,
                )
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
            if requested_gpu.upper() in self.fail_gpus:
                return CommandResult(
                    args=cmd_tuple,
                    returncode=1,
                    stdout="",
                    stderr=f"Backend rejected accelerator '{requested_gpu}': unavailable",
                )
            self._alloc_count += 1
            actual_gpu = requested_gpu.upper()
            if self.gpu_state_file is not None:
                self.gpu_state_file.write_text(actual_gpu, encoding="utf-8")
            self.sessions[name] = {
                "endpoint": f"m-s-phase3-{self._alloc_count}",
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


@contextlib.contextmanager
def _running_phase3_agent(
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
                client.shutdown()


@contextlib.contextmanager
def _phase3_cli_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    hub: FakeHfHub,
    fake_runner: FakePhase3ColabRunner,
    agent_client: AgentHttpsClient,
    logger_name: str,
) -> Iterator[dict[str, Path]]:
    config_dir = tmp_path / "xdg_config"
    state_dir = tmp_path / "xdg_state"
    cache_dir = tmp_path / "xdg_cache"
    log_dir = tmp_path / "xdg_logs"
    fake_colab_bin = tmp_path / "bin" / "colab"
    fake_colab_bin.parent.mkdir(parents=True, exist_ok=True)
    fake_colab_bin.write_text("#!/bin/sh\nexit 99\n", encoding="utf-8")
    fake_colab_bin.chmod(0o755)

    monkeypatch.setenv("LOCALCOLAB_CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("LOCALCOLAB_STATE_DIR", str(state_dir))
    monkeypatch.setenv("LOCALCOLAB_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("LOCALCOLAB_LOG_DIR", str(log_dir))
    monkeypatch.setenv("LOCALCOLAB_COLAB_CLI_PATH", str(fake_colab_bin))

    hf_client = LocalHfHttpClient(hub)
    created_loggers: list[Any] = []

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
        for lg in created_loggers:
            for h in list(lg.handlers):
                lg.removeHandler(h)
                h.close()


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


# ---------------------------------------------------------------------------
# 1. End-to-end Phase 3 flow (`localcolab run` + `localcolab status` + cache reuse)
# ---------------------------------------------------------------------------


def test_end_to_end_phase3_run_reuses_cache_downloads_in_colab_and_persists_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end `localcolab run` reuses build cache, downloads in Colab, and serves."""
    gpu_state_file = _install_fake_runtime_tools(tmp_path, monkeypatch, initial_gpu="T4")
    argv_log = tmp_path / "llama_server_argv.jsonl"
    script_bytes = _build_fake_llama_server_bytes(mode="happy", argv_log_path=argv_log)

    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _running_phase3_agent(tmp_path) as (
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
        fake_runner = FakePhase3ColabRunner(
            tmp_path / "remote_fs",
            gpu_state_file=gpu_state_file,
        )

        with _phase3_cli_env(
            tmp_path,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner,
            agent_client=agent_client,
            logger_name="localcolab.phase3.e2e",
        ) as dirs:
            cache_store = BuildCacheStore(dirs["cache_dir"])
            _store_cached_fake_build(
                cache_store,
                tmp_path,
                build_id="llama-v1.1.1-sm75-cached",
                script_bytes=script_bytes,
            )

            run_res = cli_runner.invoke(
                app, ["run", "https://huggingface.co/test-org/TinyLlama-GGUF"]
            )
            assert run_res.exit_code == 0, run_res.output
            assert "LocalColab session ready inside Colab (Phase 3):" in run_res.output
            assert "llama-v1.1.1-sm75-cached (cached)" in run_res.output
            assert "Quantization:      Q4_K_M" in run_res.output
            assert "Context length:    8192" in run_res.output
            assert "Parallel target:   4" in run_res.output
            assert "Tool calling:      supported" in run_res.output

            # Verify model downloaded inside Colab `agent_work_dir / "models"`, never on local host.
            colab_models_dir = agent_work_dir / "models"
            downloaded_ggufs = list(colab_models_dir.rglob("*.gguf"))
            assert len(downloaded_ggufs) == 1
            assert downloaded_ggufs[0].name == "TinyLlama-Q4_K_M.gguf"
            assert downloaded_ggufs[0].read_bytes() == gguf_bytes
            assert list(dirs["cache_dir"].rglob("*.gguf")) == []
            assert list(dirs["state_dir"].rglob("*.gguf")) == []

            # Verify no rebuild was triggered on the Agent.
            assert not (agent_work_dir / "build_work").exists()

            # Verify `SessionRecord` in `active_session.json` contains non-secret metadata.
            active_file = dirs["state_dir"] / "active_session.json"
            assert active_file.is_file()
            assert stat.S_IMODE(active_file.stat().st_mode) == 0o600
            record = SessionRecord.model_validate_json(active_file.read_text(encoding="utf-8"))
            assert record.repo_id == "test-org/TinyLlama-GGUF"
            assert record.selected_quant == "Q4_K_M"
            assert record.selected_context == 8192
            assert record.parallel_slots == 4
            assert record.kv_cache_type == "f16"
            assert record.tool_calling_supported is True

            # Verify `localcolab status` displays the persisted Phase 3 metadata.
            status_res = cli_runner.invoke(app, ["status"])
            assert status_res.exit_code == 0, status_res.output
            assert "Quantization:      Q4_K_M" in status_res.output
            assert "Context length:    8192" in status_res.output
            assert "Parallel target:   4" in status_res.output

            stop_res = cli_runner.invoke(app, ["stop"])
            assert stop_res.exit_code == 0, stop_res.output
            assert not active_file.exists()


# ---------------------------------------------------------------------------
# 2. Automatic GPU fallback & explicit `--gpu` override
# ---------------------------------------------------------------------------


def test_gpu_fallback_t4_to_l4_and_explicit_gpu_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unavailable T4 falls back automatically to L4; explicit `--gpu L4` skips T4."""
    gpu_state_file = _install_fake_runtime_tools(tmp_path, monkeypatch, initial_gpu="L4")
    argv_log = tmp_path / "llama_server_argv.jsonl"
    script_bytes = _build_fake_llama_server_bytes(mode="happy", argv_log_path=argv_log)

    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _running_phase3_agent(tmp_path) as (
            _server,
            agent_client,
            _agent_work_dir,
        ),
    ):
        gguf_bytes = b"GGUF\x03\x00\x00\x00" + b"\x00" * 16 + b"\x01" * 4080
        hub.add_repo(
            "test-org/FallbackModel-GGUF",
            files=[
                FakeHfRepoFile(
                    path="Model-Q4_K_M.gguf",
                    content=gguf_bytes,
                    reported_size=len(gguf_bytes),
                )
            ],
            config_json=_small_llama_config_json(context_length=8192),
            tokenizer_config_json=_tool_tokenizer_json(),
        )

        # Part A: T4 fails -> automatic fallback to L4 succeeds.
        fake_runner_fallback = FakePhase3ColabRunner(
            tmp_path / "remote_fallback",
            fail_gpus={"T4"},
            gpu_state_file=gpu_state_file,
        )
        with _phase3_cli_env(
            tmp_path / "env_fallback",
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner_fallback,
            agent_client=agent_client,
            logger_name="localcolab.phase3.fallback",
        ) as dirs_a:
            cache_a = BuildCacheStore(dirs_a["cache_dir"])
            _store_cached_fake_build(
                cache_a,
                tmp_path / "build_a",
                build_id="llama-v1.1.1-sm89-l4",
                script_bytes=script_bytes,
                gpu_name="NVIDIA L4",
                compute_cap="8.9",
                cuda_arch="89",
            )
            res_a = cli_runner.invoke(app, ["run", "test-org/FallbackModel-GGUF"])
            assert res_a.exit_code == 0, res_a.output
            assert fake_runner_fallback.new_calls[:2] == ["T4", "L4"]
            assert "Actual GPU:        L4" in res_a.output
            assert "Fell back to GPU L4" in res_a.output
            assert cli_runner.invoke(app, ["stop"]).exit_code == 0

        # Part B: Explicit `--gpu L4` targets L4 only without trying T4.
        fake_runner_override = FakePhase3ColabRunner(
            tmp_path / "remote_override",
            fail_gpus={"T4"},
            gpu_state_file=gpu_state_file,
        )
        with _phase3_cli_env(
            tmp_path / "env_override",
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner_override,
            agent_client=agent_client,
            logger_name="localcolab.phase3.override",
        ) as dirs_b:
            cache_b = BuildCacheStore(dirs_b["cache_dir"])
            _store_cached_fake_build(
                cache_b,
                tmp_path / "build_b",
                build_id="llama-v1.1.1-sm89-l4-override",
                script_bytes=script_bytes,
                gpu_name="NVIDIA L4",
                compute_cap="8.9",
                cuda_arch="89",
            )
            res_b = cli_runner.invoke(
                app,
                ["run", "test-org/FallbackModel-GGUF", "--gpu", "L4"],
            )
            assert res_b.exit_code == 0, res_b.output
            assert fake_runner_override.new_calls == ["L4"]
            assert "Requested GPU:     L4" in res_b.output
            assert "Actual GPU:        L4" in res_b.output
            assert cli_runner.invoke(app, ["stop"]).exit_code == 0


# ---------------------------------------------------------------------------
# 3. Preflight `NoSuitableQuantError` before any Colab provisioning
# ---------------------------------------------------------------------------


def test_preflight_no_suitable_quant_fails_before_provisioning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Oversized model raises `NoSuitableQuantError` with zero Colab provision calls."""
    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _running_phase3_agent(tmp_path) as (
            _server,
            agent_client,
            _agent_work_dir,
        ),
    ):
        oversized_bytes = 200 * 1024 * 1024 * 1024  # 200 GiB > G4 (98304 MiB)
        hub.add_repo(
            "test-org/HugeModel-GGUF",
            files=[
                FakeHfRepoFile(
                    path="HugeModel-Q4_K_M.gguf",
                    content=b"GGUF\x03\x00\x00\x00" + b"\x00" * 16,
                    reported_size=oversized_bytes,
                )
            ],
            config_json=_small_llama_config_json(context_length=8192),
        )
        fake_runner = FakePhase3ColabRunner(tmp_path / "remote_huge")

        with _phase3_cli_env(
            tmp_path,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner,
            agent_client=agent_client,
            logger_name="localcolab.phase3.noquant",
        ) as dirs:
            adapter = ColabCliAdapter(
                binary_path=tmp_path / "bin" / "colab",
                runner=fake_runner,
            )
            store = SessionStore(dirs["state_dir"])
            registry = SecretRegistry()
            lifecycle = SessionLifecycle(store=store, adapter=adapter)
            orchestrator = ServeOrchestrator(
                store=store,
                adapter=adapter,
                lifecycle=lifecycle,
                cache_store=BuildCacheStore(dirs["cache_dir"]),
                registry=registry,
                hf_client=LocalHfHttpClient(hub),
                agent_session_factory=lambda _r, _i: AgentSessionHandle(
                    deployer=AgentDeployer(),
                    client=agent_client,
                ),
            )

            with pytest.raises(NoSuitableQuantError):
                orchestrator.run_phase3("test-org/HugeModel-GGUF")

            assert fake_runner.new_calls == []
            assert not (dirs["state_dir"] / "active_session.json").exists()

            cli_res = cli_runner.invoke(app, ["run", "test-org/HugeModel-GGUF"])
            assert cli_res.exit_code != 0
            assert "Error [no_suitable_quant]:" in cli_res.output
            assert fake_runner.new_calls == []
            assert not (dirs["state_dir"] / "active_session.json").exists()


# ---------------------------------------------------------------------------
# 4. Split GGUF + `mmproj` download, completeness verification, and `--mmproj`
# ---------------------------------------------------------------------------


def test_split_gguf_and_mmproj_download_verify_and_pass_mmproj_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2-part split GGUF + `mmproj` download in Colab and pass `--mmproj` to `llama-server`."""
    gpu_state_file = _install_fake_runtime_tools(tmp_path, monkeypatch, initial_gpu="T4")
    argv_log = tmp_path / "llama_server_argv.jsonl"
    script_bytes = _build_fake_llama_server_bytes(mode="happy", argv_log_path=argv_log)

    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _running_phase3_agent(tmp_path) as (
            _server,
            agent_client,
            agent_work_dir,
        ),
    ):
        part1 = b"GGUF\x03\x00\x00\x00" + b"\x00" * 16 + b"1" * 2048
        part2 = b"GGUF\x03\x00\x00\x00" + b"\x00" * 16 + b"2" * 2048
        mmproj = b"GGUF\x03\x00\x00\x00" + b"\x00" * 16 + b"M" * 1024
        hub.add_repo(
            "test-org/VisionSplit-GGUF",
            files=[
                FakeHfRepoFile(path="Vision-Q4_K_M-00001-of-00002.gguf", content=part1),
                FakeHfRepoFile(path="Vision-Q4_K_M-00002-of-00002.gguf", content=part2),
                FakeHfRepoFile(path="mmproj-vision-f16.gguf", content=mmproj),
            ],
            config_json=_small_llama_config_json(context_length=8192),
            tokenizer_config_json=_tool_tokenizer_json(),
        )
        fake_runner = FakePhase3ColabRunner(
            tmp_path / "remote_split",
            gpu_state_file=gpu_state_file,
        )

        with _phase3_cli_env(
            tmp_path,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner,
            agent_client=agent_client,
            logger_name="localcolab.phase3.split",
        ) as dirs:
            cache_store = BuildCacheStore(dirs["cache_dir"])
            _store_cached_fake_build(
                cache_store,
                tmp_path,
                build_id="llama-v1.1.1-sm75-split",
                script_bytes=script_bytes,
            )

            adapter = ColabCliAdapter(
                binary_path=tmp_path / "bin" / "colab",
                runner=fake_runner,
            )
            store = SessionStore(dirs["state_dir"])
            registry = SecretRegistry()
            lifecycle = SessionLifecycle(store=store, adapter=adapter)
            orchestrator = ServeOrchestrator(
                store=store,
                adapter=adapter,
                lifecycle=lifecycle,
                cache_store=cache_store,
                registry=registry,
                staging_dir=dirs["cache_dir"] / "staging",
                hf_client=LocalHfHttpClient(hub),
                agent_session_factory=lambda _r, _i: AgentSessionHandle(
                    deployer=AgentDeployer(),
                    client=agent_client,
                ),
            )

            outcome = orchestrator.run_phase3("test-org/VisionSplit-GGUF")
            assert outcome.build_result.reused_cache is True
            assert outcome.download_status.primary_model_path is not None
            assert outcome.download_status.mmproj_path is not None
            assert sorted(outcome.download_status.verified_files) == [
                "Vision-Q4_K_M-00001-of-00002.gguf",
                "Vision-Q4_K_M-00002-of-00002.gguf",
                "mmproj-vision-f16.gguf",
            ]

            model_dir = Path(outcome.download_status.model_dir or "")
            assert agent_work_dir / "models" in model_dir.parents
            assert (model_dir / "Vision-Q4_K_M-00001-of-00002.gguf").read_bytes() == part1
            assert (model_dir / "Vision-Q4_K_M-00002-of-00002.gguf").read_bytes() == part2
            assert (model_dir / "mmproj-vision-f16.gguf").read_bytes() == mmproj

            recorded_argv = json.loads(argv_log.read_text(encoding="utf-8").splitlines()[-1])
            assert "--mmproj" in recorded_argv
            mmproj_idx = recorded_argv.index("--mmproj")
            assert recorded_argv[mmproj_idx + 1] == outcome.download_status.mmproj_path


# ---------------------------------------------------------------------------
# 5. Tool-calling warn-without-blocking
# ---------------------------------------------------------------------------


def test_tool_calling_failure_warns_without_blocking_startup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tool-calling HTTP 400 warns clearly without blocking `READY` when basic chat works."""
    gpu_state_file = _install_fake_runtime_tools(tmp_path, monkeypatch, initial_gpu="T4")
    argv_log = tmp_path / "llama_server_argv.jsonl"
    script_bytes = _build_fake_llama_server_bytes(
        mode="tool_unsupported",
        argv_log_path=argv_log,
    )

    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _running_phase3_agent(tmp_path) as (
            _server,
            agent_client,
            _agent_work_dir,
        ),
    ):
        gguf_bytes = b"GGUF\x03\x00\x00\x00" + b"\x00" * 16 + b"\x02" * 4080
        hub.add_repo(
            "test-org/NoToolsModel-GGUF",
            files=[FakeHfRepoFile(path="NoTools-Q4_K_M.gguf", content=gguf_bytes)],
            config_json=_small_llama_config_json(context_length=8192),
        )
        fake_runner = FakePhase3ColabRunner(
            tmp_path / "remote_notools",
            gpu_state_file=gpu_state_file,
        )

        with _phase3_cli_env(
            tmp_path,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner,
            agent_client=agent_client,
            logger_name="localcolab.phase3.notools",
        ) as dirs:
            cache_store = BuildCacheStore(dirs["cache_dir"])
            _store_cached_fake_build(
                cache_store,
                tmp_path,
                build_id="llama-v1.1.1-sm75-notools",
                script_bytes=script_bytes,
            )

            res = cli_runner.invoke(app, ["run", "test-org/NoToolsModel-GGUF"])
            assert res.exit_code == 0, res.output
            assert "Tool calling:      warning (basic chat active)" in res.output
            assert "Warning:" in res.output
            assert "basic chat" in res.output.lower()

            record = SessionRecord.model_validate_json(
                (dirs["state_dir"] / "active_session.json").read_text(encoding="utf-8")
            )
            assert record.tool_calling_supported is False
            assert cli_runner.invoke(app, ["stop"]).exit_code == 0


# ---------------------------------------------------------------------------
# 6. Bounded OOM recovery & `OomExhaustedError` automatic runtime cleanup
# ---------------------------------------------------------------------------


def test_bounded_oom_recovery_reduces_parallel_before_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OOM on `--parallel 4` reduces parallel to 2 before context and becomes `READY`."""
    gpu_state_file = _install_fake_runtime_tools(tmp_path, monkeypatch, initial_gpu="T4")
    argv_log = tmp_path / "llama_server_argv.jsonl"
    script_bytes = _build_fake_llama_server_bytes(
        mode="oom_on_parallel_4",
        argv_log_path=argv_log,
    )

    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _running_phase3_agent(tmp_path) as (
            _server,
            agent_client,
            _agent_work_dir,
        ),
    ):
        gguf_bytes = b"GGUF\x03\x00\x00\x00" + b"\x00" * 16 + b"\x03" * 4080
        hub.add_repo(
            "test-org/OomRecoverModel-GGUF",
            files=[FakeHfRepoFile(path="Recover-Q4_K_M.gguf", content=gguf_bytes)],
            config_json=_small_llama_config_json(context_length=8192),
            tokenizer_config_json=_tool_tokenizer_json(),
        )
        fake_runner = FakePhase3ColabRunner(
            tmp_path / "remote_oom_recover",
            gpu_state_file=gpu_state_file,
        )

        with _phase3_cli_env(
            tmp_path,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner,
            agent_client=agent_client,
            logger_name="localcolab.phase3.oomrecover",
        ) as dirs:
            cache_store = BuildCacheStore(dirs["cache_dir"])
            _store_cached_fake_build(
                cache_store,
                tmp_path,
                build_id="llama-v1.1.1-sm75-oomrec",
                script_bytes=script_bytes,
            )

            adapter = ColabCliAdapter(
                binary_path=tmp_path / "bin" / "colab",
                runner=fake_runner,
            )
            store = SessionStore(dirs["state_dir"])
            lifecycle = SessionLifecycle(store=store, adapter=adapter)
            orchestrator = ServeOrchestrator(
                store=store,
                adapter=adapter,
                lifecycle=lifecycle,
                cache_store=cache_store,
                registry=SecretRegistry(),
                staging_dir=dirs["cache_dir"] / "staging",
                hf_client=LocalHfHttpClient(hub),
                agent_session_factory=lambda _r, _i: AgentSessionHandle(
                    deployer=AgentDeployer(),
                    client=agent_client,
                ),
            )

            outcome = orchestrator.run_phase3("test-org/OomRecoverModel-GGUF")
            srv = outcome.server_status
            assert srv.state == LlamaServerState.READY
            assert srv.active_config is not None
            assert srv.active_config.parallel_slots == 2
            assert srv.active_config.context_length == 8192
            assert len(srv.recovery_steps) == 1
            assert srv.recovery_steps[0].action == "reduce_parallel_slots"
            assert any("reduce_parallel_slots" in note for note in outcome.notes)

            attempts = [
                json.loads(line)
                for line in argv_log.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            assert len(attempts) == 2
            assert attempts[0][attempts[0].index("--parallel") + 1] == "4"
            assert attempts[1][attempts[1].index("--parallel") + 1] == "2"


def test_oom_exhausted_triggers_automatic_stop_session_and_clears_active_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Always-OOM server raises `OomExhaustedError`, stops Colab session, and clears active file."""
    gpu_state_file = _install_fake_runtime_tools(tmp_path, monkeypatch, initial_gpu="T4")
    argv_log = tmp_path / "llama_server_argv.jsonl"
    script_bytes = _build_fake_llama_server_bytes(
        mode="always_oom",
        argv_log_path=argv_log,
    )

    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _running_phase3_agent(tmp_path) as (
            _server,
            agent_client,
            _agent_work_dir,
        ),
    ):
        gguf_bytes = b"GGUF\x03\x00\x00\x00" + b"\x00" * 16 + b"\x04" * 4080
        hub.add_repo(
            "test-org/AlwaysOomModel-GGUF",
            files=[FakeHfRepoFile(path="AlwaysOom-Q4_K_M.gguf", content=gguf_bytes)],
            config_json=_small_llama_config_json(context_length=4096),
        )
        fake_runner = FakePhase3ColabRunner(
            tmp_path / "remote_always_oom",
            gpu_state_file=gpu_state_file,
        )

        with _phase3_cli_env(
            tmp_path,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner,
            agent_client=agent_client,
            logger_name="localcolab.phase3.oomexhausted",
        ) as dirs:
            cache_store = BuildCacheStore(dirs["cache_dir"])
            _store_cached_fake_build(
                cache_store,
                tmp_path,
                build_id="llama-v1.1.1-sm75-alwaysoom",
                script_bytes=script_bytes,
            )

            adapter = ColabCliAdapter(
                binary_path=tmp_path / "bin" / "colab",
                runner=fake_runner,
            )
            store = SessionStore(dirs["state_dir"])
            lifecycle = SessionLifecycle(store=store, adapter=adapter)
            orchestrator = ServeOrchestrator(
                store=store,
                adapter=adapter,
                lifecycle=lifecycle,
                cache_store=cache_store,
                registry=SecretRegistry(),
                staging_dir=dirs["cache_dir"] / "staging",
                hf_client=LocalHfHttpClient(hub),
                agent_session_factory=lambda _r, _i: AgentSessionHandle(
                    deployer=AgentDeployer(),
                    client=agent_client,
                ),
            )

            with pytest.raises(OomExhaustedError) as exc_info:
                orchestrator.run_phase3("test-org/AlwaysOomModel-GGUF")

            assert exc_info.value.runtime_may_be_active is False
            assert "Automatically stopped" in (exc_info.value.recovery_attempted or "")
            assert len(fake_runner.stop_calls) == 1
            assert fake_runner.sessions == {}
            assert not (dirs["state_dir"] / "active_session.json").exists()
            last_file = dirs["state_dir"] / "last_session.json"
            assert last_file.is_file()
            last_record = SessionRecord.model_validate_json(last_file.read_text(encoding="utf-8"))
            assert last_record.status.value == "failed"


# ---------------------------------------------------------------------------
# 7. Gated model HF token non-leakage across CLI, logs, state, and argv
# ---------------------------------------------------------------------------


def test_gated_model_hf_token_never_leaks_anywhere(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HF token authenticates Hub requests but never appears in CLI, logs, state, or argv."""
    secret_token = "hf_SecretPhase3Token987654"
    monkeypatch.setenv("TEST_PHASE3_HF_TOKEN", secret_token)

    gpu_state_file = _install_fake_runtime_tools(tmp_path, monkeypatch, initial_gpu="T4")
    argv_log = tmp_path / "llama_server_argv.jsonl"
    script_bytes = _build_fake_llama_server_bytes(mode="happy", argv_log_path=argv_log)

    with (
        _running_fake_hf_hub(monkeypatch, required_token=secret_token) as hub,
        _running_phase3_agent(tmp_path) as (_server, agent_client, agent_work_dir),
    ):
        gguf_bytes = b"GGUF\x03\x00\x00\x00" + b"\x00" * 16 + b"\x05" * 4080
        hub.add_repo(
            "gated-org/PrivateModel-GGUF",
            files=[FakeHfRepoFile(path="Private-Q4_K_M.gguf", content=gguf_bytes)],
            config_json=_small_llama_config_json(context_length=8192),
            tokenizer_config_json=_tool_tokenizer_json(),
            private=True,
            gated=True,
        )
        fake_runner = FakePhase3ColabRunner(
            tmp_path / "remote_gated",
            gpu_state_file=gpu_state_file,
        )

        with _phase3_cli_env(
            tmp_path,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner,
            agent_client=agent_client,
            logger_name="localcolab.phase3.gated",
        ) as dirs:
            cache_store = BuildCacheStore(dirs["cache_dir"])
            _store_cached_fake_build(
                cache_store,
                tmp_path,
                build_id="llama-v1.1.1-sm75-gated",
                script_bytes=script_bytes,
            )

            run_res = cli_runner.invoke(
                app,
                [
                    "run",
                    "https://huggingface.co/gated-org/PrivateModel-GGUF",
                    "--hf-token-env",
                    "TEST_PHASE3_HF_TOKEN",
                ],
            )
            assert run_res.exit_code == 0, run_res.output
            assert secret_token not in run_res.output

            # Verify HF Hub actually received Bearer auth on both metadata and GGUF download.
            auth_headers = {auth for _m, _p, auth in hub.requests}
            assert auth_headers == {f"Bearer {secret_token}"}

            # Stop session so `last_session.json` is written too.
            stop_res = cli_runner.invoke(app, ["stop"])
            assert stop_res.exit_code == 0, stop_res.output
            assert secret_token not in stop_res.output

            logs_res = cli_runner.invoke(app, ["logs"])
            assert logs_res.exit_code == 0, logs_res.output
            assert secret_token not in logs_res.output

            # Inspect every persisted log, state file, llama-server.log, and argv log.
            files_to_audit: list[Path] = [
                *dirs["log_dir"].glob("*"),
                *dirs["state_dir"].glob("*.json"),
                agent_work_dir / "llama-server.log",
                argv_log,
            ]
            for file_path in files_to_audit:
                if file_path.is_file():
                    content = file_path.read_text(encoding="utf-8", errors="replace")
                    assert secret_token not in content, f"Token leaked into {file_path}"

            assert not (dirs["state_dir"] / "active_session.json").exists()


# ---------------------------------------------------------------------------
# 8. Non-interactive unauthenticated Colab CLI fast failure
# ---------------------------------------------------------------------------


def test_unauthenticated_colab_cli_fails_fast_without_calling_colab_new(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OAuth EOFError on `colab sessions` fails fast with `auth_failure` before `colab new`."""
    with (
        _running_fake_hf_hub(monkeypatch) as hub,
        _running_phase3_agent(tmp_path) as (
            _server,
            agent_client,
            _agent_work_dir,
        ),
    ):
        gguf_bytes = b"GGUF\x03\x00\x00\x00" + b"\x00" * 16 + b"\x06" * 4080
        hub.add_repo(
            "test-org/AuthCheckModel-GGUF",
            files=[FakeHfRepoFile(path="AuthCheck-Q4_K_M.gguf", content=gguf_bytes)],
            config_json=_small_llama_config_json(context_length=8192),
        )
        fake_runner = FakePhase3ColabRunner(
            tmp_path / "remote_unauth",
            unauthenticated_sessions_result=CommandResult(
                args=("colab", "sessions"),
                returncode=1,
                stdout="Enter the authorization code: ",
                stderr="EOFError: EOF when reading a line",
            ),
        )

        with _phase3_cli_env(
            tmp_path,
            monkeypatch,
            hub=hub,
            fake_runner=fake_runner,
            agent_client=agent_client,
            logger_name="localcolab.phase3.unauth",
        ) as dirs:
            res = cli_runner.invoke(app, ["run", "test-org/AuthCheckModel-GGUF"])
            assert res.exit_code != 0
            assert "Error [auth_failure]:" in res.output
            assert "colab sessions" in res.output
            assert fake_runner.new_calls == []
            assert not any("new" in cmd for cmd in fake_runner.commands)
            assert not (dirs["state_dir"] / "active_session.json").exists()
