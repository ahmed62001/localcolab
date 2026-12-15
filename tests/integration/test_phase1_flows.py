"""Phase 1 end-to-end integration tests for LocalColab.

All tests wire the real combined stack (`LocalColabConfig`, `SecretRegistry`,
`configure_logging`, `SessionStore`, `ColabCliAdapter`, `SessionLifecycle`,
and the Typer `app`) against a mocked `CommandRunner` and isolated `tmp_path`
directories. The real `colab` binary is NEVER invoked.
"""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import localcolab.cli as cli_module
from localcolab.colab_cli import ColabCliAdapter
from localcolab.config import LocalColabConfig
from localcolab.errors import ColabProvisioningError
from localcolab.lifecycle import SessionLifecycle
from localcolab.logging import REDACTED, SecretRegistry, configure_logging
from localcolab.models import (
    AuthMode,
    ColabSessionInfo,
    CommandResult,
    SessionRecord,
    SessionStatus,
)
from localcolab.state import SessionStore

cli_runner = CliRunner()


class FakeColabRunner:
    """In-memory mock of `google-colab-cli` implementing `CommandRunner`."""

    def __init__(
        self,
        *,
        version_output: str = "Version: 0.8.1\n",
        gpu_sequence: Sequence[str] = ("T4",),
        stop_leaves_active: bool = False,
        fail_new_result: CommandResult | None = None,
        fail_new_exception: Exception | None = None,
        allocate_before_timeout: bool = False,
        on_command: Callable[[tuple[str, ...]], None] | None = None,
    ) -> None:
        self.version_output = version_output
        self.gpu_sequence = list(gpu_sequence)
        self.stop_leaves_active = stop_leaves_active
        self.fail_new_result = fail_new_result
        self.fail_new_exception = fail_new_exception
        self.allocate_before_timeout = allocate_before_timeout
        self.on_command = on_command
        self.commands: list[tuple[str, ...]] = []
        self.sessions: dict[str, dict[str, str]] = {}
        self._alloc_count = 0

    def _next_gpu(self, requested_gpu: str | None) -> str:
        if self._alloc_count < len(self.gpu_sequence):
            gpu = self.gpu_sequence[self._alloc_count]
        elif self.gpu_sequence:
            gpu = self.gpu_sequence[-1]
        else:
            gpu = requested_gpu or "T4"
        self._alloc_count += 1
        return gpu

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
        _ = (input_text, timeout, env)
        cmd_tuple = tuple(args)
        self.commands.append(cmd_tuple)
        if self.on_command is not None:
            self.on_command(cmd_tuple)

        subcmd, rest = self._extract_subcommand(list(args))

        if subcmd == "version":
            return CommandResult(
                args=cmd_tuple, returncode=0, stdout=self.version_output, stderr=""
            )

        if subcmd == "new":
            name = rest[rest.index("-s") + 1]
            requested_gpu = rest[rest.index("--gpu") + 1] if "--gpu" in rest else None

            if self.fail_new_exception is not None:
                if self.allocate_before_timeout:
                    gpu = self._next_gpu(requested_gpu)
                    self.sessions[name] = {
                        "endpoint": f"m-s-timeout-{self._alloc_count}",
                        "hardware": gpu,
                        "shape": "standard",
                        "variant": "GPU",
                        "status": "IDLE",
                    }
                raise self.fail_new_exception

            if self.fail_new_result is not None:
                return CommandResult(
                    args=cmd_tuple,
                    returncode=self.fail_new_result.returncode,
                    stdout=self.fail_new_result.stdout,
                    stderr=self.fail_new_result.stderr,
                )

            gpu = self._next_gpu(requested_gpu)
            endpoint = f"m-s-endpoint-{self._alloc_count}"
            self.sessions[name] = {
                "endpoint": endpoint,
                "hardware": gpu,
                "shape": "standard",
                "variant": "GPU",
                "status": "IDLE",
            }
            return CommandResult(
                args=cmd_tuple,
                returncode=0,
                stdout=f"[colab] Creating session '{name}'...\n[colab] Session READY.\n",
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
                    stderr=f"[colab] Session '{name}' not found.\n",
                )
            return CommandResult(
                args=cmd_tuple,
                returncode=0,
                stdout=self._format_session_line(name, meta, with_status=True) + "\n",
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

        if subcmd == "stop":
            assert "--all" not in rest, "LocalColab must never pass --all to colab stop"
            name = rest[rest.index("-s") + 1]
            if not self.stop_leaves_active:
                self.sessions.pop(name, None)
            return CommandResult(
                args=cmd_tuple,
                returncode=0,
                stdout=f"[colab] Stopped session '{name}'.\n",
                stderr="",
            )

        raise AssertionError(f"Unexpected colab subcommand in FakeColabRunner: {cmd_tuple}")


def _setup_isolated_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_runner: FakeColabRunner,
    *,
    create_fake_binary: bool = True,
    logger_name: str = "localcolab.integration",
) -> dict[str, Any]:
    """Configure isolated tmp_path XDG dirs and wire the real Phase 1 stack."""
    config_dir = tmp_path / "config"
    state_dir = tmp_path / "state"
    cache_dir = tmp_path / "cache"
    log_dir = tmp_path / "logs"

    fake_colab_bin = tmp_path / "bin" / "colab"
    if create_fake_binary:
        fake_colab_bin.parent.mkdir(parents=True, exist_ok=True)
        fake_colab_bin.write_text("#!/bin/sh\nexit 99\n", encoding="utf-8")

    monkeypatch.setenv("LOCALCOLAB_CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("LOCALCOLAB_STATE_DIR", str(state_dir))
    monkeypatch.setenv("LOCALCOLAB_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("LOCALCOLAB_LOG_DIR", str(log_dir))
    monkeypatch.setenv("LOCALCOLAB_COLAB_CLI_PATH", str(fake_colab_bin))

    created_runtimes: list[cli_module.CliRuntime] = []

    def _build_real_stack_with_fake_runner(
        auth_mode: AuthMode = AuthMode.OAUTH2,
        colab_config: Path | None = None,
        verbose: bool = False,
    ) -> cli_module.CliRuntime:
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
        store = SessionStore(config.state_dir)
        adapter = ColabCliAdapter(
            binary_path=config.colab_cli_path,
            auth_mode=config.auth_mode,
            colab_config_path=config.colab_config_path,
            min_version=config.min_colab_cli_version,
            runner=fake_runner,
        )
        lifecycle = SessionLifecycle(store=store, adapter=adapter, logger=logger)
        runtime = cli_module.CliRuntime(
            config=config,
            registry=registry,
            logger=logger,
            store=store,
            adapter=adapter,
            lifecycle=lifecycle,
            verbose=verbose,
        )
        created_runtimes.append(runtime)
        return runtime

    monkeypatch.setattr(cli_module, "build_runtime", _build_real_stack_with_fake_runner)

    return {
        "config_dir": config_dir,
        "state_dir": state_dir,
        "cache_dir": cache_dir,
        "log_dir": log_dir,
        "fake_colab_bin": fake_colab_bin,
        "runtimes": created_runtimes,
    }


def _file_mode(path: Path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def test_full_e2e_run_status_logs_restart_stop_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise full mocked run -> status -> logs -> restart -> stop lifecycle."""
    fake_runner = FakeColabRunner(gpu_sequence=("T4", "L4"))
    env = _setup_isolated_env(
        tmp_path,
        monkeypatch,
        fake_runner,
        logger_name="localcolab.integration.e2e",
    )
    state_dir: Path = env["state_dir"]
    log_dir: Path = env["log_dir"]
    active_file = state_dir / "active_session.json"
    last_file = state_dir / "last_session.json"
    log_file = log_dir / "localcolab.log"

    # 1. Run
    run_res = cli_runner.invoke(
        cli_module.app,
        [
            "run",
            "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF",
            "--gpu",
            "T4",
            "--port",
            "8085",
        ],
    )
    assert run_res.exit_code == 0, run_res.output
    assert "LocalColab session provisioned (Phase 1):" in run_res.output
    assert "Actual GPU:        T4" in run_res.output
    assert "127.0.0.1:8085" in run_res.output

    assert active_file.exists()
    assert last_file.exists()
    assert log_file.exists()
    assert _file_mode(state_dir) == 0o700
    assert _file_mode(log_dir) == 0o700
    assert _file_mode(active_file) == 0o600
    assert _file_mode(last_file) == 0o600
    assert _file_mode(log_file) == 0o600

    first_state = json.loads(active_file.read_text(encoding="utf-8"))
    first_colab_name = first_state["colab_session_name"]
    assert first_state["actual_gpu"] == "T4"
    assert first_state["local_port"] == 8085
    assert first_state["status"] == SessionStatus.PROVISIONED.value

    # 2. Status
    status_res = cli_runner.invoke(cli_module.app, ["status"])
    assert status_res.exit_code == 0, status_res.output
    assert "Active LocalColab session:" in status_res.output
    assert first_colab_name in status_res.output
    assert "Actual GPU:        T4" in status_res.output
    assert "VRAM used:         unavailable" in status_res.output
    assert "Quantization:      unavailable" in status_res.output
    assert "Context length:    unavailable" in status_res.output
    assert "Running requests:  unavailable" in status_res.output
    assert "Generation speed:  unavailable" in status_res.output
    assert "Idle duration:     unavailable" in status_res.output

    # 3. Logs
    env["runtimes"][-1].logger.info("Integration lifecycle check for %s", first_colab_name)
    logs_res = cli_runner.invoke(cli_module.app, ["logs", "--lines", "20"])
    assert logs_res.exit_code == 0, logs_res.output
    assert f"Integration lifecycle check for {first_colab_name}" in logs_res.output

    # 4. Restart (backend assigns L4 instead of T4)
    restart_res = cli_runner.invoke(cli_module.app, ["restart"])
    assert restart_res.exit_code == 0, restart_res.output
    assert "LocalColab session restarted:" in restart_res.output
    assert "Actual GPU:        L4" in restart_res.output
    assert "Notice: Allocated GPU changed on restart (now L4)." in restart_res.output
    assert "Allocated GPU changed from T4 to L4." in restart_res.output

    assert active_file.exists()
    assert _file_mode(active_file) == 0o600
    restarted_state = json.loads(active_file.read_text(encoding="utf-8"))
    second_colab_name = restarted_state["colab_session_name"]
    assert second_colab_name != first_colab_name
    assert restarted_state["actual_gpu"] == "L4"
    assert restarted_state["local_port"] == 8085

    # Ensure previous session was stopped specifically by name (never --all).
    stop_cmds = [cmd for cmd in fake_runner.commands if "stop" in cmd]
    assert any(first_colab_name in cmd and "--all" not in cmd for cmd in stop_cmds)

    # 5. Stop
    stop_res = cli_runner.invoke(cli_module.app, ["stop"])
    assert stop_res.exit_code == 0, stop_res.output
    assert second_colab_name in stop_res.output
    assert not active_file.exists()
    assert last_file.exists()
    assert _file_mode(last_file) == 0o600
    last_state = json.loads(last_file.read_text(encoding="utf-8"))
    assert last_state["status"] == SessionStatus.STOPPED.value
    assert last_state["colab_session_name"] == second_colab_name

    # Status after stop reports no active session.
    post_stop_status = cli_runner.invoke(cli_module.app, ["status"])
    assert post_stop_status.exit_code == 0, post_stop_status.output
    assert "No active LocalColab session." in post_stop_status.output


@pytest.mark.parametrize(
    ("stderr_text", "expected_category"),
    [
        (
            "Error: Allocation refused (precondition failed): TooManyAssignmentsError\n",
            "quota_limit",
        ),
        (
            "Error: Backend rejected accelerator A100 (HTTP 400)\n",
            "gpu_unavailable",
        ),
    ],
)
def test_provisioning_failure_before_allocation_leaves_no_active_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stderr_text: str,
    expected_category: str,
) -> None:
    """Pre-allocation failure exits non-zero cleanly and never leaves active_session.json."""
    fake_runner = FakeColabRunner(
        fail_new_result=CommandResult(
            args=("colab", "new"),
            returncode=1,
            stdout="",
            stderr=stderr_text,
        )
    )
    env = _setup_isolated_env(
        tmp_path,
        monkeypatch,
        fake_runner,
        logger_name=f"localcolab.integration.prealloc.{expected_category}",
    )
    state_dir: Path = env["state_dir"]
    active_file = state_dir / "active_session.json"
    last_file = state_dir / "last_session.json"

    res = cli_runner.invoke(
        cli_module.app,
        ["run", "https://huggingface.co/org/model", "--gpu", "A100"],
    )
    assert res.exit_code != 0
    assert f"Error [{expected_category}]:" in res.output
    assert "Suggested fix:" in res.output
    assert "Traceback (most recent call last)" not in res.output
    assert not active_file.exists()
    assert last_file.exists()
    last_state = json.loads(last_file.read_text(encoding="utf-8"))
    assert last_state["status"] == SessionStatus.FAILED.value

    status_res = cli_runner.invoke(cli_module.app, ["status"])
    assert status_res.exit_code == 0, status_res.output
    assert "No active LocalColab session." in status_res.output
    assert "Active LocalColab session:" not in status_res.output


def test_post_provision_hook_failure_triggers_automatic_cleanup_and_clears_active(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failure after allocation via post_provision_hook triggers colab stop -s <name> cleanup."""
    fake_runner = FakeColabRunner(gpu_sequence=("T4",))
    env = _setup_isolated_env(
        tmp_path,
        monkeypatch,
        fake_runner,
        logger_name="localcolab.integration.posthook",
    )
    runtime = cli_module.build_runtime()
    state_dir: Path = env["state_dir"]
    active_file = state_dir / "active_session.json"
    last_file = state_dir / "last_session.json"
    seen_name: list[str] = []

    def _failing_hook(record: SessionRecord, info: ColabSessionInfo) -> None:
        _ = info
        seen_name.append(record.colab_session_name)
        raise RuntimeError("Simulated post-provision bootstrap failure")

    with pytest.raises(ColabProvisioningError) as exc_info:
        runtime.lifecycle.start_session(
            "https://huggingface.co/org/model",
            gpu="T4",
            post_provision_hook=_failing_hook,
        )

    assert len(seen_name) == 1
    session_name = seen_name[0]
    assert exc_info.value.runtime_may_be_active is False
    assert exc_info.value.recovery_attempted is not None
    assert session_name in exc_info.value.recovery_attempted

    stop_cmds = [cmd for cmd in fake_runner.commands if "stop" in cmd]
    assert any("-s" in cmd and session_name in cmd and "--all" not in cmd for cmd in stop_cmds)
    assert not active_file.exists()
    assert last_file.exists()
    assert json.loads(last_file.read_text(encoding="utf-8"))["status"] == SessionStatus.FAILED.value


def test_allocation_timeout_triggers_automatic_cleanup_and_clears_active(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allocation timeout with possible active runtime triggers automatic colab stop -s <name>."""
    fake_runner = FakeColabRunner(
        gpu_sequence=("T4",),
        fail_new_exception=TimeoutError("Command timed out after 180.0s"),
        allocate_before_timeout=True,
    )
    env = _setup_isolated_env(
        tmp_path,
        monkeypatch,
        fake_runner,
        logger_name="localcolab.integration.timeout",
    )
    state_dir: Path = env["state_dir"]
    active_file = state_dir / "active_session.json"
    last_file = state_dir / "last_session.json"

    res = cli_runner.invoke(
        cli_module.app,
        ["run", "https://huggingface.co/org/model", "--gpu", "T4"],
    )
    assert res.exit_code != 0
    assert "Traceback (most recent call last)" not in res.output
    assert "Best-effort cleanup confirmed removal" in res.output

    stop_cmds = [cmd for cmd in fake_runner.commands if "stop" in cmd]
    assert len(stop_cmds) == 1
    assert "-s" in stop_cmds[0]
    assert "--all" not in stop_cmds[0]
    assert not active_file.exists()
    assert last_file.exists()
    assert json.loads(last_file.read_text(encoding="utf-8"))["status"] == SessionStatus.FAILED.value


def test_unconfirmed_cleanup_on_stop_warns_and_gives_exact_manual_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unconfirmed stop exits non-zero, warns runtime may be active, and prints colab stop -s."""
    fake_runner = FakeColabRunner(gpu_sequence=("T4",), stop_leaves_active=True)
    env = _setup_isolated_env(
        tmp_path,
        monkeypatch,
        fake_runner,
        logger_name="localcolab.integration.unconfirmed_stop",
    )
    state_dir: Path = env["state_dir"]
    active_file = state_dir / "active_session.json"

    run_res = cli_runner.invoke(
        cli_module.app,
        ["run", "https://huggingface.co/org/model", "--gpu", "T4"],
    )
    assert run_res.exit_code == 0, run_res.output
    session_name = json.loads(active_file.read_text(encoding="utf-8"))["colab_session_name"]

    stop_res = cli_runner.invoke(cli_module.app, ["stop"])
    assert stop_res.exit_code != 0
    assert "Error [cleanup_failure]:" in stop_res.output
    assert "Traceback (most recent call last)" not in stop_res.output
    assert "a Colab runtime may still be active" in stop_res.output
    assert f"colab stop -s {session_name}" in stop_res.output

    assert active_file.exists()
    updated = json.loads(active_file.read_text(encoding="utf-8"))
    assert updated["status"] == SessionStatus.CLEANUP_UNKNOWN.value


def test_missing_colab_cli_emits_structured_error_without_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pointing colab_cli_path to a nonexistent path yields a clean structured error."""
    fake_runner = FakeColabRunner()
    _setup_isolated_env(
        tmp_path,
        monkeypatch,
        fake_runner,
        create_fake_binary=False,
        logger_name="localcolab.integration.missing_cli",
    )

    res = cli_runner.invoke(
        cli_module.app,
        ["run", "https://huggingface.co/org/model"],
    )
    assert res.exit_code != 0
    assert "Error [colab_cli_missing]:" in res.output
    assert "Suggested fix:" in res.output
    assert "Traceback (most recent call last)" not in res.output
    assert fake_runner.commands == []


def test_incompatible_colab_version_emits_structured_error_without_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An outdated google-colab-cli version (0.1.0) yields a clean structured error."""
    fake_runner = FakeColabRunner(version_output="Version: 0.1.0\n")
    _setup_isolated_env(
        tmp_path,
        monkeypatch,
        fake_runner,
        create_fake_binary=True,
        logger_name="localcolab.integration.incompatible_cli",
    )

    res = cli_runner.invoke(
        cli_module.app,
        ["run", "https://huggingface.co/org/model"],
    )
    assert res.exit_code != 0
    assert "Error [colab_cli_incompatible]:" in res.output
    assert "0.1.0" in res.output
    assert "Suggested fix:" in res.output
    assert "Traceback (most recent call last)" not in res.output


def test_end_to_end_secret_redaction_across_outputs_logs_and_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Secrets never leak to stdout, stderr, logs, active_session.json, or last_session.json."""
    secret_hf_token = "hf_SuperSecretTestToken123456"
    secret_bearer = "eyJhbGciOiJIUzI1NiJ9.SuperSecretBearerPayload987654"
    monkeypatch.setenv("LOCALCOLAB_TEST_HF_TOKEN", secret_hf_token)

    # Phase A: successful run persists only the env var name, never the token value.
    ok_runner = FakeColabRunner(gpu_sequence=("T4",))
    env = _setup_isolated_env(
        tmp_path,
        monkeypatch,
        ok_runner,
        logger_name="localcolab.integration.redaction",
    )
    state_dir: Path = env["state_dir"]
    log_file: Path = env["log_dir"] / "localcolab.log"
    active_file = state_dir / "active_session.json"
    last_file = state_dir / "last_session.json"

    ok_res = cli_runner.invoke(
        cli_module.app,
        [
            "run",
            "https://huggingface.co/org/model",
            "--hf-token-env",
            "LOCALCOLAB_TEST_HF_TOKEN",
        ],
    )
    assert ok_res.exit_code == 0, ok_res.output
    assert secret_hf_token not in ok_res.output
    assert active_file.exists()
    active_raw = active_file.read_text(encoding="utf-8")
    last_raw = last_file.read_text(encoding="utf-8")
    assert "LOCALCOLAB_TEST_HF_TOKEN" in active_raw
    assert secret_hf_token not in active_raw
    assert secret_hf_token not in last_raw

    stop_res = cli_runner.invoke(cli_module.app, ["stop"])
    assert stop_res.exit_code == 0, stop_res.output

    # Phase B: trigger a logged error containing both the HF token and a Bearer header.
    def _log_leaky_diagnostic(cmd: tuple[str, ...]) -> None:
        if "new" in cmd and env["runtimes"]:
            env["runtimes"][-1].logger.error(
                "Upstream error with token=%s and Authorization: Bearer %s",
                secret_hf_token,
                secret_bearer,
            )

    failing_runner = FakeColabRunner(
        fail_new_result=CommandResult(
            args=("colab", "new"),
            returncode=1,
            stdout="",
            stderr=(
                f"Backend failure using {secret_hf_token} "
                f"with Authorization: Bearer {secret_bearer}\n"
            ),
        ),
        on_command=_log_leaky_diagnostic,
    )
    env = _setup_isolated_env(
        tmp_path,
        monkeypatch,
        failing_runner,
        logger_name="localcolab.integration.redaction",
    )

    fail_res = cli_runner.invoke(
        cli_module.app,
        [
            "run",
            "https://huggingface.co/org/model",
            "--hf-token-env",
            "LOCALCOLAB_TEST_HF_TOKEN",
        ],
    )
    assert fail_res.exit_code != 0
    assert REDACTED in fail_res.output

    logs_res = cli_runner.invoke(cli_module.app, ["logs", "--lines", "50"])
    assert logs_res.exit_code == 0, logs_res.output
    assert REDACTED in logs_res.output

    status_res = cli_runner.invoke(cli_module.app, ["status"])
    assert status_res.exit_code == 0, status_res.output

    artifacts_to_check: list[tuple[str, str]] = [
        ("run output", fail_res.output),
        ("logs output", logs_res.output),
        ("status output", status_res.output),
        ("localcolab.log", log_file.read_text(encoding="utf-8") if log_file.exists() else ""),
        (
            "active_session.json",
            active_file.read_text(encoding="utf-8") if active_file.exists() else "",
        ),
        (
            "last_session.json",
            last_file.read_text(encoding="utf-8") if last_file.exists() else "",
        ),
    ]
    for label, content in artifacts_to_check:
        assert secret_hf_token not in content, f"HF secret leaked in {label}"
        assert secret_bearer not in content, f"Bearer secret leaked in {label}"
