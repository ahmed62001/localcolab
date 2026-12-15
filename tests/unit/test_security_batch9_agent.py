"""Batch 9 security regression tests for Agent HTTPS, control payloads, serving, and bundle."""

from __future__ import annotations

import http.client
import json
import os
import shutil
import socket
import ssl
import tempfile
import threading
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from localcolab import __version__
from localcolab.agent.main import (
    _build_server_config_from_payload,
    _StartServerPayload,
    _validate_verified_binary_path,
    build_control_handler,
)
from localcolab.agent.serving import LlamaServerManager
from localcolab.agent.transfer_server import (
    AgentHttpsServer,
    generate_ephemeral_loopback_cert,
)
from localcolab.agent_bundle import verify_agent_manifest_match
from localcolab.errors import AgentMismatchError, ErrorCategory, InvalidInputError
from localcolab.protocol import (
    ARCHIVE_SHA256_HEADER,
    CONTROL_SECRET_HEADER,
    PROTOCOL_VERSION,
    AgentArtifactManifest,
    ControlAction,
    ControlRequest,
    LlamaServerConfig,
    RuntimeEnvironmentInfo,
    generate_control_secret,
)
from localcolab.ssh_forward import AgentHttpsClient


def _make_ssl_context(cert_pem: str, tmp_path: Path) -> ssl.SSLContext:
    ca_file = tmp_path / "ca.pem"
    ca_file.write_text(cert_pem, encoding="utf-8")
    return ssl.create_default_context(cafile=str(ca_file))


def test_transfer_server_non_ascii_headers_return_401_400_without_orphans(tmp_path: Path) -> None:
    """LC-L18: Non-ASCII secret/sha256 headers return clean 401/400 and leave zero .tmp files."""
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "certs")
    builds_dir = tmp_path / "builds"
    secret = generate_control_secret()
    ssl_ctx = _make_ssl_context(cert_pem, tmp_path)

    with AgentHttpsServer(
        control_secret=secret,
        builds_dir=builds_dir,
        cert_path=cert_path,
        key_path=key_path,
        host="127.0.0.1",
        port=0,
    ) as server:
        # 1) Non-ASCII control secret -> 401 without TypeError crash
        conn = http.client.HTTPSConnection("127.0.0.1", server.port, context=ssl_ctx, timeout=5.0)
        try:
            conn.putrequest("GET", "/v1/health")
            conn.putheader(CONTROL_SECRET_HEADER, "\xff\xfe-bad-secret")
            conn.endheaders()
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 401
            assert body["error"] == "unauthorized"
        finally:
            conn.close()

        # 2) Authenticated PUT with non-ASCII SHA256 -> 400 and zero orphaned .tmp files
        conn2 = http.client.HTTPSConnection("127.0.0.1", server.port, context=ssl_ctx, timeout=5.0)
        try:
            payload = b"test-archive-bytes"
            conn2.putrequest("PUT", "/v1/builds/test-build-1")
            conn2.putheader(CONTROL_SECRET_HEADER, secret)
            conn2.putheader(ARCHIVE_SHA256_HEADER, "\xff\xfe-bad-sha256")
            conn2.putheader("Content-Length", str(len(payload)))
            conn2.endheaders(payload)
            resp2 = conn2.getresponse()
            body2 = json.loads(resp2.read().decode("utf-8"))
            assert resp2.status == 400
            assert body2["error"] == "invalid_sha256"
        finally:
            conn2.close()

        assert list(builds_dir.glob("*.tmp")) == []
        assert list(builds_dir.glob(".*.tmp")) == []


def test_agent_control_handler_strict_payloads_binary_path_and_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LC-L19: Strict payload validation, verified binary_path confinement, and error redaction."""
    work_dir = tmp_path / "work"
    builds_dir = work_dir / "builds"
    builds_dir.mkdir(parents=True, exist_ok=True)
    handler = build_control_handler(
        work_dir=work_dir,
        builds_dir=builds_dir,
        shutdown_event=threading.Event(),
    )

    invalid_cases: list[tuple[ControlAction, dict[str, Any]]] = [
        (ControlAction.HEALTH, {"extra_field": "x"}),
        (ControlAction.BUILD_STATUS, {"build_id": "b1", "tail_lines": True}),
        (ControlAction.BUILD_STATUS, {"build_id": "b1", "unexpected": 1}),
        (ControlAction.BUILD_LOG, {"build_id": "b1", "offset": True}),
        (ControlAction.BUILD_LOG, {"build_id": "b1", "limit": False}),
        (ControlAction.GET_LOGS, {"max_lines": True}),
        (ControlAction.START_SERVER, {"build_id": "b1", "max_oom_attempts": True}),
        (ControlAction.START_SERVER, {"build_id": "b1", "port": True}),
        (
            ControlAction.START_SERVER,
            {
                "config": LlamaServerConfig(
                    binary_path="/usr/bin/python3",
                    model_path="/tmp/model.gguf",
                    alias="test-model",
                    context_length=2048,
                    total_ctx_size=2048,
                    parallel_slots=1,
                ).model_dump(mode="json")
            },
        ),
    ]

    for idx, (action, payload) in enumerate(invalid_cases):
        resp = handler(ControlRequest(request_id=f"invalid-{idx}", action=action, payload=payload))
        assert resp.ok is False, f"Expected failure for {action}: {payload}"
        assert resp.error_category == ErrorCategory.INVALID_INPUT.value

    # Verified binary under work_dir/verify/<build_id>/bin/llama-server is accepted.
    verified_bin = work_dir / "verify" / "build-ok" / "bin" / "llama-server"
    verified_bin.parent.mkdir(parents=True, exist_ok=True)
    verified_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    assert _validate_verified_binary_path(str(verified_bin), work_dir=work_dir) == (
        verified_bin.resolve()
    )

    symlink_bin = work_dir / "verify" / "build-ok" / "bin" / "symlink-llama"
    symlink_bin.symlink_to("/bin/sh")
    with pytest.raises(InvalidInputError):
        _validate_verified_binary_path(str(symlink_bin), work_dir=work_dir)

    parsed_ok = _StartServerPayload.model_validate(
        {
            "config": LlamaServerConfig(
                binary_path=str(verified_bin),
                model_path="/tmp/model.gguf",
                alias="test-model",
                context_length=2048,
                total_ctx_size=2048,
                parallel_slots=1,
            ).model_dump(mode="json")
        }
    )
    resolved_cfg = _build_server_config_from_payload(
        parsed_ok,
        work_dir=work_dir,
        builds_dir=builds_dir,
    )
    assert resolved_cfg.binary_path == str(verified_bin.resolve())

    # Unexpected exception in handler must redact secrets via _redact_inline.
    def _boom() -> RuntimeEnvironmentInfo:
        raise RuntimeError(
            "failed with Authorization: Bearer super_secret_token and hf_AbCdEfGhIjKlMnOpQr"
        )

    monkeypatch.setattr("localcolab.agent.runtime_info.inspect_runtime", _boom)
    err_resp = handler(
        ControlRequest(request_id="err-redact-1", action=ControlAction.INSPECT_RUNTIME)
    )
    assert err_resp.ok is False
    assert err_resp.error_category == ErrorCategory.INTERNAL_ERROR.value
    assert err_resp.error_message is not None
    assert "super_secret_token" not in err_resp.error_message
    assert "hf_AbCdEfGhIjKlMnOpQr" not in err_resp.error_message
    assert "[REDACTED]" in err_resp.error_message


def test_llama_server_manager_fallback_log_uses_mkdtemp_and_rejects_symlinks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LC-L20: Fallback temp log uses private mkdtemp dir and rejects symlinks."""
    orig_is_dir = Path.is_dir
    monkeypatch.setattr(
        Path,
        "is_dir",
        lambda self: False if self == Path("/content") else orig_is_dir(self),
    )

    mgr = LlamaServerManager()
    try:
        assert mgr.log_path.parent.name.startswith("localcolab-agent-")
        assert mgr.log_path.parent != Path(tempfile.gettempdir()) / "localcolab-agent"
        assert (mgr.log_path.parent.stat().st_mode & 0o777) == 0o700
    finally:
        shutil.rmtree(mgr.log_path.parent, ignore_errors=True)

    # Pre-planted symlinked log file is rejected both on init and during start_server.
    victim = tmp_path / "victim.txt"
    victim.write_text("KEEP", encoding="utf-8")

    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    symlink_log = log_dir / "llama-server.log"
    symlink_log.symlink_to(victim)

    with pytest.raises(InvalidInputError):
        LlamaServerManager(log_dir=log_dir)

    clean_dir = tmp_path / "clean_logs"
    clean_dir.mkdir()
    mgr2 = LlamaServerManager(log_dir=clean_dir)
    (clean_dir / "llama-server.log").symlink_to(victim)

    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_model = tmp_path / "model.gguf"
    fake_model.write_bytes(b"GGUF")

    cfg = LlamaServerConfig(
        binary_path=str(fake_bin),
        model_path=str(fake_model),
        alias="test",
        context_length=2048,
        total_ctx_size=2048,
        parallel_slots=1,
    )
    with pytest.raises(InvalidInputError):
        mgr2.start_server(cfg, readiness_timeout=0.5)
    assert victim.read_text(encoding="utf-8") == "KEEP"


def _ipv6_loopback_available() -> bool:
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as sock:
            sock.bind(("::1", 0))
            return True
    except OSError:
        return False


def test_agent_manifest_requires_hex_sha256_and_https_supports_ipv6(tmp_path: Path) -> None:
    """LC-L21: AgentArtifactManifest requires 64-hex sha256; server handles ::1 and stop()."""
    for bad_sha in ("", "abc", "g" * 64, ("a" * 64) + "\n"):
        with pytest.raises(ValidationError):
            AgentArtifactManifest(
                agent_version=__version__,
                protocol_version=PROTOCOL_VERSION,
                filename="agent.pyz",
                sha256=bad_sha,
                size_bytes=10,
            )

    forged = AgentArtifactManifest.model_construct(
        agent_version=__version__,
        protocol_version=PROTOCOL_VERSION,
        filename="agent.pyz",
        sha256="",
        size_bytes=10,
        files=[],
    )
    with pytest.raises(AgentMismatchError):
        verify_agent_manifest_match(
            forged,
            observed_version=__version__,
            observed_protocol=PROTOCOL_VERSION,
            observed_sha256="",
        )

    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "certs")
    with pytest.raises(InvalidInputError):
        AgentHttpsServer(
            control_secret="   ",
            builds_dir=tmp_path / "builds",
            cert_path=cert_path,
            key_path=key_path,
        )

    # stop() without start() must return cleanly without deadlocking.
    unstarted = AgentHttpsServer(
        control_secret=generate_control_secret(),
        builds_dir=tmp_path / "builds_unstarted",
        cert_path=cert_path,
        key_path=key_path,
        host="127.0.0.1",
        port=0,
    )
    unstarted.stop()

    if _ipv6_loopback_available():
        secret = generate_control_secret()
        with AgentHttpsServer(
            control_secret=secret,
            builds_dir=tmp_path / "builds_v6",
            cert_path=cert_path,
            key_path=key_path,
            host="::1",
            port=0,
        ) as server_v6:
            client_v6 = AgentHttpsClient(
                host="::1",
                port=server_v6.port,
                control_secret=secret,
                server_cert_pem=cert_pem,
            )
            health = client_v6.health()
            assert health["status"] == "ok"


def test_control_handler_replay_behavior_documented(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LC-I3: Replayed request_id on control handler is rejected without re-executing."""
    work_dir = tmp_path / "work"
    builds_dir = work_dir / "builds"
    builds_dir.mkdir(parents=True, exist_ok=True)

    calls = 0

    def _fake_inspect() -> RuntimeEnvironmentInfo:
        nonlocal calls
        calls += 1
        return RuntimeEnvironmentInfo(
            gpu_name="Tesla T4",
            gpu_compute_capability="7.5",
            cuda_arch="75",
            vram_total_mib=15360,
            vram_free_mib=15000,
            driver_version="580.82.07",
            cuda_version="13.0",
        )

    monkeypatch.setattr("localcolab.agent.runtime_info.inspect_runtime", _fake_inspect)
    handler = build_control_handler(
        work_dir=work_dir,
        builds_dir=builds_dir,
        shutdown_event=threading.Event(),
    )

    first = handler(ControlRequest(request_id="req-dup-1", action=ControlAction.INSPECT_RUNTIME))
    assert first.ok is True
    assert calls == 1

    replay = handler(ControlRequest(request_id="req-dup-1", action=ControlAction.INSPECT_RUNTIME))
    assert replay.ok is False
    assert replay.error_category == ErrorCategory.INVALID_INPUT.value
    assert calls == 1

    # Cache is bounded to 1024 entries: after 1025 distinct IDs, oldest entry is evicted.
    for i in range(1025):
        resp = handler(ControlRequest(request_id=f"req-fill-{i}", action=ControlAction.HEALTH))
        assert resp.ok is True

    # Ensure no unhandled error and still works for new request IDs.
    fresh = handler(ControlRequest(request_id="req-fresh-end", action=ControlAction.HEALTH))
    assert fresh.ok is True
    assert os.getpid() > 0
