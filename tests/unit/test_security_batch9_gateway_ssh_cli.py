"""Batch 9 security regression tests for gateway, SSH, and CLI (LC-L1..L5, L10, L11, L15)."""

from __future__ import annotations

import json
import socket
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from localcolab.cache import BuildCacheStore
from localcolab.cli import CliRuntime, app
from localcolab.colab_cli import ColabCliAdapter, CommandResult
from localcolab.config import LocalColabConfig
from localcolab.errors import InvalidInputError
from localcolab.gateway import LocalApiGateway
from localcolab.lifecycle import SessionLifecycle
from localcolab.logging import SecretRegistry, configure_logging
from localcolab.models import (
    AuthMode,
    ColabSessionInfo,
    ProvisionOutcome,
    SessionRecord,
    SessionStatus,
)
from localcolab.protocol import GatewayConfig
from localcolab.serve_orchestrator import ServeOrchestrator
from localcolab.ssh_forward import SshLoopbackForwarder
from localcolab.state import SessionStore

_RUNNER = CliRunner()


def _send_raw_http(port: int, raw_request: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
        sock.sendall(raw_request)
        chunks: list[bytes] = []
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)


class _SimpleUpstream:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                parent.requests.append({"method": "GET", "path": self.path})
                payload = b'{"object":"list","data":[]}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                body = self.rfile.read(length) if length > 0 else b""
                parent.requests.append({"method": "POST", "path": self.path, "body": body})
                payload = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        class _Server(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self._srv = _Server(("127.0.0.1", 0), _Handler)
        self.port = int(self._srv.server_address[1])
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self) -> _SimpleUpstream:
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._thread.join(timeout=2.0)


def _gateway_config(upstream_port: int, *, max_body: int = 4096) -> GatewayConfig:
    return GatewayConfig(
        host="127.0.0.1",
        port=0,
        upstream_host="127.0.0.1",
        upstream_port=upstream_port,
        admission_rate_per_sec=100.0,
        admission_burst=100,
        max_request_body_bytes=max_body,
    )


def test_gateway_non_ascii_bearer_returns_401() -> None:
    """LC-L1: Non-ASCII Authorization Bearer returns structured 401 without TypeError."""
    api_key = "lc_sk_test_non_ascii_key"
    with _SimpleUpstream() as upstream:
        with LocalApiGateway(_gateway_config(upstream.port), api_key=api_key) as gw:
            raw_req = (
                b"GET /v1/models HTTP/1.1\r\n"
                + f"Host: 127.0.0.1:{gw.port}\r\n".encode("ascii")
                + b"Authorization: Bearer \xe9invalid\r\n"
                + b"Connection: close\r\n\r\n"
            )
            resp = _send_raw_http(gw.port, raw_req)

    assert b"401 Unauthorized" in resp
    assert b"WWW-Authenticate: Bearer" in resp
    assert b"invalid_api_key" in resp


def test_gateway_rejects_ambiguous_te_and_oversized_trailers() -> None:
    """LC-L2: Reject duplicate/non-chunked Transfer-Encoding and cap chunked trailers."""
    api_key = "lc_sk_test_te_trailers"
    with _SimpleUpstream() as upstream:
        with LocalApiGateway(_gateway_config(upstream.port, max_body=1024), api_key=api_key) as gw:
            base_hdr = (
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                + f"Host: 127.0.0.1:{gw.port}\r\n".encode("ascii")
                + f"Authorization: Bearer {api_key}\r\n".encode("ascii")
                + b"Content-Type: application/json\r\n"
            )

            dup_te = _send_raw_http(
                gw.port,
                base_hdr
                + b"Transfer-Encoding: chunked\r\n"
                + b"Transfer-Encoding: chunked\r\n"
                + b"Connection: close\r\n\r\n"
                + b"2\r\n{}\r\n0\r\n\r\n",
            )
            assert b"400 Bad Request" in dup_te
            assert b"Unsupported Transfer-Encoding" in dup_te

            bad_te = _send_raw_http(
                gw.port,
                base_hdr
                + b"Transfer-Encoding: xchunked\r\n"
                + b"Connection: close\r\n\r\n"
                + b"2\r\n{}\r\n0\r\n\r\n",
            )
            assert b"400 Bad Request" in bad_te

            combo_te = _send_raw_http(
                gw.port,
                base_hdr
                + b"Transfer-Encoding: gzip, chunked\r\n"
                + b"Connection: close\r\n\r\n"
                + b"2\r\n{}\r\n0\r\n\r\n",
            )
            assert b"400 Bad Request" in combo_te

            # 40+ trailer lines exceed cap without reaching upstream.
            many_trailers = b"".join(f"X-Pad-{i}: val\r\n".encode("ascii") for i in range(50))
            trailer_flood = _send_raw_http(
                gw.port,
                base_hdr
                + b"Transfer-Encoding: chunked\r\n"
                + b"Connection: close\r\n\r\n"
                + b'10\r\n{"prompt":"hi"}\n\r\n'
                + b"0\r\n"
                + many_trailers
                + b"\r\n",
            )
            assert b"413" in trailer_flood or b"400 Bad Request" in trailer_flood
            assert upstream.requests == []

            # Valid single exact chunked request still works.
            payload = b'{"prompt":"ok"}'
            valid = _send_raw_http(
                gw.port,
                base_hdr
                + b"Transfer-Encoding: chunked\r\n"
                + b"Connection: close\r\n\r\n"
                + f"{len(payload):x}\r\n".encode("ascii")
                + payload
                + b"\r\n0\r\n\r\n",
            )
            assert b"200 OK" in valid


def test_gateway_rejects_duplicate_authorization_and_obs_fold() -> None:
    """LC-L3: Reject duplicate Authorization headers and obs-fold CRLF headers."""
    api_key = "lc_sk_test_dup_auth"
    with _SimpleUpstream() as upstream:
        with LocalApiGateway(_gateway_config(upstream.port), api_key=api_key) as gw:
            dup_auth = _send_raw_http(
                gw.port,
                (
                    f"GET /v1/models HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{gw.port}\r\n"
                    f"Authorization: Bearer {api_key}\r\n"
                    f"Authorization: Bearer wrong_key\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode("ascii"),
            )
            assert b"401 Unauthorized" in dup_auth

            obs_fold = _send_raw_http(
                gw.port,
                (
                    f"GET /v1/models HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{gw.port}\r\n"
                    f"Authorization: Bearer {api_key}\r\n"
                    f"X-Obs-Fold: foo\r\n bar\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode("ascii"),
            )
            assert b"400 Bad Request" in obs_fold
            assert upstream.requests == []


def test_gateway_rejects_non_loopback_host_header() -> None:
    """LC-L15: Reject non-loopback or missing/duplicate Host with 421 while allowing loopback."""
    api_key = "lc_sk_test_host_check"
    with _SimpleUpstream() as upstream:
        with LocalApiGateway(_gateway_config(upstream.port), api_key=api_key) as gw:
            for bad_host in ("evil.example", "attacker.test:8080", "127.0.0.1.evil.test"):
                resp = _send_raw_http(
                    gw.port,
                    (
                        f"GET /v1/models HTTP/1.1\r\n"
                        f"Host: {bad_host}\r\n"
                        f"Authorization: Bearer {api_key}\r\n"
                        f"Connection: close\r\n\r\n"
                    ).encode("ascii"),
                )
                assert b"421" in resp, bad_host
                assert b"invalid_host" in resp

            missing_host = _send_raw_http(
                gw.port,
                (
                    f"GET /v1/models HTTP/1.0\r\n"
                    f"Authorization: Bearer {api_key}\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode("ascii"),
            )
            assert b"421" in missing_host
            assert upstream.requests == []

            for good_host in (
                f"127.0.0.1:{gw.port}",
                "127.0.0.1",
                f"localhost:{gw.port}",
                "localhost",
                f"[::1]:{gw.port}",
                "[::1]",
            ):
                ok_resp = _send_raw_http(
                    gw.port,
                    (
                        f"GET /v1/models HTTP/1.1\r\n"
                        f"Host: {good_host}\r\n"
                        f"Authorization: Bearer {api_key}\r\n"
                        f"Connection: close\r\n\r\n"
                    ).encode("ascii"),
                )
                assert b"200 OK" in ok_resp, good_host


def test_build_ssh_argv_escapes_percent_tokens_in_proxy_command(tmp_path: Path) -> None:
    """LC-L4: OpenSSH '%' tokens inside ProxyCommand inputs are escaped as '%%'."""

    class _Adapter:
        def build_ssh_proxy_command(
            self,
            session_name: str,
            *,
            identity: Path | None = None,
            force: bool = False,
        ) -> list[str]:
            _ = force
            args = ["/usr/bin/colab", "ssh", "--proxy-mode", "-s", session_name]
            if identity is not None:
                args.extend(["-i", str(identity)])
            return args

    ident = tmp_path / "key_%h_%X"
    fwd = SshLoopbackForwarder(
        _Adapter(),  # type: ignore[arg-type]
        "sess_%h_%p_%r_%X",
        local_port=18443,
        remote_port=8081,
        identity=ident,
    )
    argv = fwd.build_ssh_argv()
    proxy_opt = next(arg for arg in argv if arg.startswith("ProxyCommand="))
    assert "%%h_%%p_%%r_%%X" in proxy_opt
    assert "key_%%h_%%X" in proxy_opt
    assert "%h" not in proxy_opt.replace("%%", "")
    assert "%X" not in proxy_opt.replace("%%", "")


def test_build_ssh_argv_isolates_ssh_config_and_disables_agent_forwarding() -> None:
    """LC-L5: build_ssh_argv isolates user SSH config and disables forwarding/LocalCommand."""

    class _Adapter:
        def build_ssh_proxy_command(
            self,
            session_name: str,
            *,
            identity: Path | None = None,
            force: bool = False,
        ) -> list[str]:
            _ = (identity, force)
            return ["/usr/bin/colab", "ssh", "--proxy-mode", "-s", session_name]

    fwd = SshLoopbackForwarder(
        _Adapter(),  # type: ignore[arg-type]
        "lc-isolation",
        local_port=18444,
        remote_port=8081,
    )
    argv = fwd.build_ssh_argv()

    idx_f = argv.index("-F")
    assert argv[idx_f + 1] == "/dev/null"
    for expected_opt in (
        "ClearAllForwardings=yes",
        "GatewayPorts=no",
        "ForwardAgent=no",
        "PermitLocalCommand=no",
        "StrictHostKeyChecking=no",
        "UserKnownHostsFile=/dev/null",
    ):
        assert expected_opt in argv


def test_colab_cli_global_options_include_no_public_api(tmp_path: Path) -> None:
    """LC-L10: ColabCliAdapter._global_options() always emits --no-public-api."""
    binary = tmp_path / "colab"
    binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    binary.chmod(0o755)

    recorded: list[list[str]] = []

    class _Runner:
        def run(
            self,
            args: list[str],
            *,
            input_text: str | None = None,
            timeout: float | None = None,
            env: dict[str, str] | None = None,
        ) -> CommandResult:
            _ = (input_text, timeout, env)
            recorded.append(list(args))
            return CommandResult(tuple(args), 0, "", "")

    adapter = ColabCliAdapter(binary_path=binary, runner=_Runner())
    adapter.list_sessions()
    proxy_cmd = adapter.build_ssh_proxy_command("sess-1")

    for cmd, subcmd in ((recorded[0], "sessions"), (proxy_cmd, "ssh")):
        assert "--no-public-api" in cmd
        assert cmd.index("--no-public-api") < cmd.index(subcmd)


def test_cli_rejects_invalid_port_before_hf_lookup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """LC-L11: Reject out-of-range --port before HF lookup and honor LOCALCOLAB_DEFAULT_PORT."""
    # 1. Typer rejects --port 0 and --port 65536 before runtime/HF calls.
    hf_calls: list[str] = []

    class _SpyHfClient:
        def get_json(self, url: str, *, headers: dict[str, str] | None = None) -> Any:
            _ = headers
            hf_calls.append(url)
            raise AssertionError("HF network call must not happen on invalid port")

    for bad_port in ("0", "65536"):
        res = _RUNNER.invoke(app, ["run", "org/model", "--port", bad_port])
        assert res.exit_code != 0
        assert hf_calls == []

    # 2. Direct ServeOrchestrator calls validate port before inspect_hf_model.
    cfg = LocalColabConfig(
        config_dir=tmp_path / "cfg",
        state_dir=tmp_path / "state",
        cache_dir=tmp_path / "cache",
        log_dir=tmp_path / "logs",
    )
    registry = SecretRegistry()
    logger = configure_logging(cfg.log_dir, registry=registry)
    store = SessionStore(cfg.state_dir)
    adapter = ColabCliAdapter(runner=None)
    lifecycle = SessionLifecycle(store=store, adapter=adapter, logger=logger)
    cache_store = BuildCacheStore(cfg.cache_dir)
    orchestrator = ServeOrchestrator(
        store=store,
        adapter=adapter,
        lifecycle=lifecycle,
        cache_store=cache_store,
        registry=registry,
        logger=logger,
        hf_client=_SpyHfClient(),
    )

    for bad in (0, -1, 65536):
        with pytest.raises(InvalidInputError):
            orchestrator.run_phase3("org/model", port=bad)
        with pytest.raises(InvalidInputError):
            orchestrator.run_phase4("org/model", port=bad)
    assert hf_calls == []

    # 3. Omitting --port uses config.default_port (LOCALCOLAB_DEFAULT_PORT).
    monkeypatch.setenv("LOCALCOLAB_DEFAULT_PORT", "9191")
    monkeypatch.setenv("LOCALCOLAB_CONFIG_DIR", str(tmp_path / "cli_cfg"))
    monkeypatch.setenv("LOCALCOLAB_STATE_DIR", str(tmp_path / "cli_state"))
    monkeypatch.setenv("LOCALCOLAB_CACHE_DIR", str(tmp_path / "cli_cache"))
    monkeypatch.setenv("LOCALCOLAB_LOG_DIR", str(tmp_path / "cli_logs"))

    seen_ports: list[int] = []

    class _FakeLifecycle:
        def start_session(
            self,
            model_input: str,
            *,
            gpu: str | None = None,
            port: int = 8080,
            hf_token_env: str | None = None,
            auth_mode: AuthMode = AuthMode.OAUTH2,
        ) -> ProvisionOutcome:
            _ = (model_input, gpu, hf_token_env, auth_mode)
            seen_ports.append(port)
            now = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)
            rec = SessionRecord(
                session_id="sess-port",
                colab_session_name="lc-port",
                colab_endpoint="m-s-1",
                model_input="org/model",
                requested_gpu="T4",
                actual_gpu="T4",
                machine_shape="standard",
                local_port=port,
                auth_mode=AuthMode.OAUTH2,
                status=SessionStatus.PROVISIONED,
                managed_by_localcolab=True,
                created_at=now,
                updated_at=now,
            )
            info = ColabSessionInfo(
                name="lc-port",
                endpoint="m-s-1",
                hardware="T4",
                shape="STANDARD",
                variant="GPU",
            )
            return ProvisionOutcome(record=rec, colab_info=info)

    env_cfg = LocalColabConfig.from_env()
    assert env_cfg.default_port == 9191
    fake_runtime = CliRuntime(
        config=env_cfg,
        registry=registry,
        logger=logger,
        store=store,
        adapter=adapter,
        lifecycle=_FakeLifecycle(),  # type: ignore[arg-type]
        cache_store=cache_store,
    )
    monkeypatch.setattr("localcolab.cli.build_runtime", lambda *_a, **_kw: fake_runtime)

    ok = _RUNNER.invoke(app, ["run", "org/model"])
    assert ok.exit_code == 0, ok.output
    assert seen_ports == [9191]
