"""Batch 1 security regression tests for LC-C1 and LC-M26."""

from __future__ import annotations

import json
import subprocess
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from localcolab.cli import CliRuntime, app
from localcolab.colab_cli import ColabCliAdapter, CommandTimeoutError, SubprocessRunner
from localcolab.config import LocalColabConfig
from localcolab.errors import ColabProvisioningError
from localcolab.lifecycle import SessionLifecycle
from localcolab.logging import REDACTED, SecretRegistry, configure_logging
from localcolab.models import ColabSessionInfo, SessionRecord, SessionStatus
from localcolab.protocol import AgentArtifactManifest
from localcolab.serve_orchestrator import (
    _build_remote_agent_launch_script,
    _open_live_agent_session,
)
from localcolab.state import SessionStore


def _make_record(
    *,
    session_id: str = "sess-sec-001",
    last_error: str | None = None,
) -> SessionRecord:
    now = datetime.now(UTC)
    return SessionRecord(
        session_id=session_id,
        colab_session_name="localcolab-sec-1",
        colab_endpoint="m-s-sec",
        model_input="org/model",
        requested_gpu="T4",
        actual_gpu="Tesla T4",
        machine_shape="n1-standard-2",
        local_port=8080,
        status=SessionStatus.PROVISIONING,
        created_at=now,
        updated_at=now,
        last_error=last_error,
    )


def test_exec_code_never_places_control_secret_in_argv_or_timeout_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dummy_secret = "TEST_SECRET_DO_NOT_USE_12345"
    binary = tmp_path / "colab"
    binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    binary.chmod(0o755)

    captured_calls: list[dict[str, Any]] = []

    def fake_subprocess_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_calls.append({"cmd": list(cmd), "kwargs": dict(kwargs)})
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=json.dumps(
                {"status": "ready", "host": "127.0.0.1", "port": 18443, "cert_pem": "CERT"}
            ),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_subprocess_run)
    monkeypatch.setattr(
        "localcolab.serve_orchestrator.generate_control_secret",
        lambda: dummy_secret,
    )
    monkeypatch.setattr(
        "localcolab.serve_orchestrator.AgentDeployer.deploy_and_verify",
        lambda self, adapter, session_name: AgentArtifactManifest(
            agent_version="0.1.0",
            filename="localcolab-agent-0.1.0.pyz",
            sha256="a" * 64,
            size_bytes=123,
        ),
    )
    monkeypatch.setattr("localcolab.serve_orchestrator._allocate_loopback_port", lambda: 18443)

    class _FakeForwarder:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _ = (args, kwargs)

        def start(self) -> None:
            return None

        def stop(self) -> None:
            return None

    class _FakeAgentClient:
        def __init__(self, *, port: int, control_secret: str, server_cert_pem: str) -> None:
            _ = (port, server_cert_pem)
            assert control_secret == dummy_secret

        def health(self) -> dict[str, str]:
            return {"status": "ok"}

    monkeypatch.setattr("localcolab.serve_orchestrator.SshLoopbackForwarder", _FakeForwarder)
    monkeypatch.setattr(
        "localcolab.serve_orchestrator._wait_for_loopback_tcp",
        lambda port, timeout=15.0: None,
    )
    monkeypatch.setattr("localcolab.serve_orchestrator.AgentHttpsClient", _FakeAgentClient)

    registry = SecretRegistry()
    adapter = ColabCliAdapter(binary_path=binary, registry=registry)
    handle = _open_live_agent_session(adapter, _make_record(), registry)
    handle.close()

    assert len(captured_calls) == 1
    cmd = captured_calls[0]["cmd"]
    stdin_script = captured_calls[0]["kwargs"].get("input", "")
    assert "--env" not in cmd
    assert not any("LOCALCOLAB_CONTROL_SECRET" in arg for arg in cmd)
    assert not any(dummy_secret in arg for arg in cmd)
    assert "LOCALCOLAB_CONTROL_SECRET" in stdin_script
    assert dummy_secret in stdin_script
    assert "child_env" in stdin_script

    # Also verify _build_remote_agent_launch_script sets secret on child_env only.
    built_script = _build_remote_agent_launch_script(
        "/content/.localcolab/agent/agent.pyz",
        "/content/.localcolab/agent",
        control_secret=dummy_secret,
    )
    assert "child_env['LOCALCOLAB_CONTROL_SECRET']" in built_script
    assert "env=child_env" in built_script

    # Verify SubprocessRunner & CommandTimeoutError redact --env values and registered secrets.
    def fake_timeout_run(cmd_args: list[str], **kwargs: Any) -> Any:
        _ = kwargs
        raise subprocess.TimeoutExpired(
            cmd=cmd_args,
            timeout=15.0,
            output=f"stdout leaked {dummy_secret}".encode(),
            stderr=f"stderr leaked {dummy_secret}".encode(),
        )

    monkeypatch.setattr(subprocess, "run", fake_timeout_run)
    runner = SubprocessRunner(registry=registry)
    with pytest.raises(CommandTimeoutError) as timeout_exc_info:
        runner.run(
            [
                str(binary),
                "exec",
                "-s",
                "s1",
                "--env",
                f"OTHER_VAR={dummy_secret}",
                "--env=INLINE_VAR=plain_env_val_123",
            ],
            timeout=15.0,
        )
    timeout_err = timeout_exc_info.value
    assert dummy_secret not in str(timeout_err)
    assert "plain_env_val_123" not in str(timeout_err)
    assert f"OTHER_VAR={REDACTED}" in str(timeout_err)
    assert f"--env=INLINE_VAR={REDACTED}" in str(timeout_err)
    assert dummy_secret not in timeout_err.stdout
    assert dummy_secret not in timeout_err.stderr
    assert REDACTED in timeout_err.stdout
    assert REDACTED in timeout_err.stderr

    # Verify ColabCliAdapter.exec_code also wraps timeouts without leaking secrets.
    with pytest.raises(ColabProvisioningError) as prov_exc_info:
        adapter.exec_code("s1", code="print(1)", timeout=10.0, env={"CUSTOM_ENV": "raw_env_secret"})
    prov_err = prov_exc_info.value
    assert "raw_env_secret" not in (prov_err.cause or "")
    assert dummy_secret not in (prov_err.cause or "")
    assert "raw_env_secret" not in prov_err.format_user_message()
    assert dummy_secret not in prov_err.format_user_message()


def test_verbose_errors_and_begin_provisioning_redact_registered_secrets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dummy_secret = "TEST_SECRET_DO_NOT_USE_12345"
    dummy_bearer = "TEST_BEARER_DO_NOT_USE_99"
    dummy_hf = "hf_DummySecretToken12345"

    registry = SecretRegistry()
    registry.register(dummy_secret)

    config = LocalColabConfig(
        state_dir=tmp_path / "state",
        log_dir=tmp_path / "logs",
        cache_dir=tmp_path / "cache",
    )
    logger = configure_logging(
        config.log_dir,
        verbose=True,
        registry=registry,
        logger_name="test.sec.b1",
    )
    store = SessionStore(config.state_dir)

    class _DummyAdapter:
        pass

    class _FailingLifecycle(SessionLifecycle):
        def __init__(self) -> None:
            super().__init__(store=store, adapter=_DummyAdapter(), logger=logger)  # type: ignore[arg-type]
            self.exc_to_raise: Exception | None = None

        def get_status(self) -> tuple[SessionRecord | None, ColabSessionInfo | None]:
            assert self.exc_to_raise is not None
            raise self.exc_to_raise

    lifecycle = _FailingLifecycle()
    runtime = CliRuntime(
        config=config,
        registry=registry,
        logger=logger,
        store=store,
        adapter=_DummyAdapter(),  # type: ignore[arg-type]
        lifecycle=lifecycle,
        verbose=True,
    )
    monkeypatch.setattr("localcolab.cli.build_runtime", lambda **kwargs: runtime)

    try:
        # Build a multi-hop __cause__ / __context__ exception chain carrying secrets.
        try:
            raise RuntimeError(
                f"root cause {dummy_secret} Authorization: Bearer {dummy_bearer} {dummy_hf}"
            )
        except RuntimeError as root_err:
            timeout_err = CommandTimeoutError(
                f"Command timed out: colab exec --env K={dummy_secret}",
                stdout=f"out {dummy_secret}",
                stderr=f"err {dummy_hf}",
            )
            timeout_err.__context__ = root_err
            outer_err = ColabProvisioningError(
                summary=f"Outer summary leaked {dummy_secret}",
                cause=f"Outer cause leaked {dummy_secret} Bearer {dummy_bearer}",
                suggested_fix=f"Fix without {dummy_secret}",
                runtime_may_be_active=True,
            )
            outer_err.__cause__ = timeout_err
            lifecycle.exc_to_raise = outer_err

        cli_runner = CliRunner()
        res = cli_runner.invoke(app, ["--verbose", "status"])
        assert res.exit_code != 0
        assert isinstance(res.exception, ColabProvisioningError)

        rendered_tb = "".join(
            traceback.format_exception(
                type(res.exception), res.exception, res.exception.__traceback__
            )
        )
        for secret in (dummy_secret, dummy_bearer, dummy_hf):
            assert secret not in res.output
            assert secret not in rendered_tb
            assert secret not in str(res.exception)
            assert secret not in (res.exception.cause or "")
            assert secret not in res.exception.suggested_fix
            assert secret not in str(res.exception.__cause__)
            assert secret not in getattr(res.exception.__cause__, "stdout", "")
            assert secret not in getattr(res.exception.__cause__, "stderr", "")
            assert secret not in str(res.exception.__cause__.__context__)
        assert REDACTED in str(res.exception)
        assert REDACTED in str(res.exception.__cause__)
        assert REDACTED in str(res.exception.__cause__.__context__)

        # Also check OSError in --verbose mode (strerror/filename are C-level attributes).
        lifecycle.exc_to_raise = OSError(2, f"failed with {dummy_secret}", f"/tmp/{dummy_secret}")
        os_res = cli_runner.invoke(app, ["--verbose", "status"])
        assert os_res.exit_code != 0
        assert isinstance(os_res.exception, OSError)
        os_tb = "".join(
            traceback.format_exception(
                type(os_res.exception), os_res.exception, os_res.exception.__traceback__
            )
        )
        assert dummy_secret not in str(os_res.exception)
        assert dummy_secret not in os_tb
        assert REDACTED in str(os_res.exception)

        # Verify SessionStore.begin_provisioning redacts last_error before persisting.
        rec = _make_record(
            session_id="sess-begin-redact",
            last_error=(
                f"Provisioning error Authorization: Bearer {dummy_bearer} "
                f"{dummy_hf} secret={dummy_secret}"
            ),
        )
        persisted = store.begin_provisioning(rec)
        assert persisted.last_error is not None
        for secret in (dummy_secret, dummy_bearer, dummy_hf):
            assert secret not in persisted.last_error

        active_raw = store.active_file.read_text(encoding="utf-8")
        last_raw = store.last_file.read_text(encoding="utf-8")
        for secret in (dummy_secret, dummy_bearer, dummy_hf):
            assert secret not in active_raw
            assert secret not in last_raw
        assert REDACTED in active_raw
        assert REDACTED in last_raw
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()


def test_lc_m26_exception_group_verbose_and_session_store_registry_redacted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy_secret = "TEST_SECRET_DO_NOT_USE_98765"
    registry = SecretRegistry()
    registry.register(dummy_secret)

    config = LocalColabConfig.from_env(
        env={
            "LOCALCOLAB_STATE_DIR": str(tmp_path / "state"),
            "LOCALCOLAB_CACHE_DIR": str(tmp_path / "cache"),
            "LOCALCOLAB_LOG_DIR": str(tmp_path / "logs"),
        }
    )
    logger = configure_logging(config.log_dir, verbose=True, registry=registry)
    store = SessionStore(config.state_dir, secret_registry=registry)

    class _DummyAdapter:
        pass

    class _GroupLifecycle(SessionLifecycle):
        def __init__(self) -> None:
            super().__init__(store=store, adapter=_DummyAdapter(), logger=logger)  # type: ignore[arg-type]

        def get_status(self) -> tuple[SessionRecord | None, ColabSessionInfo | None]:
            raise ExceptionGroup(
                f"outer {dummy_secret}",
                [RuntimeError(f"child leaked {dummy_secret}")],
            )

    runtime = CliRuntime(
        config=config,
        registry=registry,
        logger=logger,
        store=store,
        adapter=_DummyAdapter(),  # type: ignore[arg-type]
        lifecycle=_GroupLifecycle(),
        verbose=True,
    )
    monkeypatch.setattr("localcolab.cli.build_runtime", lambda **kwargs: runtime)

    try:
        res = CliRunner().invoke(app, ["--verbose", "status"])
        assert res.exit_code != 0
        assert isinstance(res.exception, ExceptionGroup)
        rendered_tb = "".join(
            traceback.format_exception(
                type(res.exception), res.exception, res.exception.__traceback__
            )
        )
        assert dummy_secret not in res.output
        assert dummy_secret not in rendered_tb
        assert REDACTED in rendered_tb

        rec = _make_record(
            session_id="sess-reg-state",
            last_error=f"unprefixed failure {dummy_secret}",
        )
        persisted = store.begin_provisioning(rec)
        assert persisted.last_error is not None
        assert dummy_secret not in persisted.last_error
        assert REDACTED in persisted.last_error
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()
