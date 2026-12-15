"""Unit tests for `localcolab.colab_cli` using a fake CommandRunner."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pytest

from localcolab.colab_cli import (
    SUPPORTED_GPUS,
    ColabCliAdapter,
    CommandTimeoutError,
    SubprocessRunner,
)
from localcolab.errors import (
    ColabAuthError,
    ColabCliIncompatibleError,
    ColabCliMissingError,
    ColabGpuUnavailableError,
    ColabProvisioningError,
    ColabQuotaError,
    ErrorCategory,
    InvalidInputError,
    LocalColabError,
)
from localcolab.models import AuthMode, CommandResult


class FakeRunner:
    """Deterministic in-memory CommandRunner for testing `ColabCliAdapter`."""

    def __init__(
        self,
        responses: list[CommandResult | Exception] | None = None,
        handler: Callable[[Sequence[str], str | None, float | None], CommandResult] | None = None,
    ) -> None:
        self._responses = list(responses or [])
        self._handler = handler
        self.calls: list[dict[str, object]] = []

    def run(
        self,
        args: Sequence[str],
        *,
        input_text: str | None = None,
        timeout: float | None = None,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        self.calls.append(
            {
                "args": list(args),
                "input_text": input_text,
                "timeout": timeout,
                "env": dict(env) if env is not None else None,
            }
        )
        if self._handler is not None:
            return self._handler(args, input_text, timeout)
        if not self._responses:
            raise AssertionError(f"Unexpected command invocation: {args}")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _make_binary(tmp_path: Path) -> Path:
    binary = tmp_path / "colab"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    return binary


def test_missing_binary_from_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr("shutil.which", lambda _: None)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "empty_venv" / "bin" / "python"))
    monkeypatch.setattr(sys, "argv", [str(tmp_path / "empty_bin" / "localcolab")])
    adapter = ColabCliAdapter(runner=FakeRunner())
    with pytest.raises(ColabCliMissingError):
        adapter.detect_and_verify()


def test_resolve_binary_from_path_hit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path_bin = tmp_path / "path_bin"
    path_bin.mkdir(parents=True, exist_ok=True)
    path_colab = _make_binary(path_bin)
    path_colab.chmod(0o755)
    monkeypatch.setattr("shutil.which", lambda name: str(path_colab) if name == "colab" else None)

    runner = FakeRunner([CommandResult((str(path_colab), "version"), 0, "Version: 0.8.1\n", "")])
    adapter = ColabCliAdapter(min_version="0.8.1", runner=runner)
    assert adapter.detect_and_verify() == "0.8.1"
    assert runner.calls[0]["args"] == [str(path_colab), "version"]


def test_resolve_binary_sibling_of_interpreter_with_empty_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    venv_bin = tmp_path / "tool_venv" / "bin"
    venv_bin.mkdir(parents=True)
    fake_python = venv_bin / "python"
    fake_python.write_text("", encoding="utf-8")
    sibling_colab = venv_bin / "colab"
    sibling_colab.write_text("#!/bin/sh\n", encoding="utf-8")
    sibling_colab.chmod(0o755)

    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(sys, "executable", str(fake_python))
    monkeypatch.setattr(sys, "argv", ["localcolab"])

    runner = FakeRunner([CommandResult((str(sibling_colab), "version"), 0, "Version: 0.8.1\n", "")])
    adapter = ColabCliAdapter(min_version="0.8.1", runner=runner)
    assert adapter.detect_and_verify() == "0.8.1"
    assert runner.calls[0]["args"] == [str(sibling_colab), "version"]


def test_resolve_binary_sibling_of_entrypoint_when_different(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    other_bin = tmp_path / "other_python" / "bin"
    other_bin.mkdir(parents=True)
    fake_python = other_bin / "python"
    fake_python.write_text("", encoding="utf-8")

    venv_bin = tmp_path / "tool_venv" / "bin"
    venv_bin.mkdir(parents=True)
    real_entrypoint = venv_bin / "localcolab"
    real_entrypoint.write_text("#!/bin/sh\n", encoding="utf-8")
    real_entrypoint.chmod(0o755)
    sibling_colab = venv_bin / "colab"
    sibling_colab.write_text("#!/bin/sh\n", encoding="utf-8")
    sibling_colab.chmod(0o755)

    user_bin = tmp_path / "user_bin"
    user_bin.mkdir()
    symlink_entrypoint = user_bin / "localcolab"
    os.symlink(real_entrypoint, symlink_entrypoint)

    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(sys, "executable", str(fake_python))
    monkeypatch.setattr(sys, "argv", [str(symlink_entrypoint)])

    runner = FakeRunner([CommandResult((str(sibling_colab), "version"), 0, "Version: 0.8.1\n", "")])
    adapter = ColabCliAdapter(min_version="0.8.1", runner=runner)
    assert adapter.detect_and_verify() == "0.8.1"
    assert runner.calls[0]["args"] == [str(sibling_colab), "version"]


def test_resolve_binary_ignores_non_executable_sibling(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    venv_bin = tmp_path / "tool_venv" / "bin"
    venv_bin.mkdir(parents=True)
    fake_python = venv_bin / "python"
    fake_python.write_text("", encoding="utf-8")
    non_exec_colab = venv_bin / "colab"
    non_exec_colab.write_text("#!/bin/sh\n", encoding="utf-8")
    non_exec_colab.chmod(0o644)

    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(sys, "executable", str(fake_python))
    monkeypatch.setattr(sys, "argv", [str(venv_bin / "localcolab")])

    adapter = ColabCliAdapter(runner=FakeRunner())
    with pytest.raises(ColabCliMissingError):
        adapter.detect_and_verify()


def test_isolated_tool_venv_layout_integration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Simulate uv/pipx isolated tool venv where only localcolab is symlinked onto PATH."""
    tool_venv_bin = tmp_path / "uv_tools" / "localcolab" / "bin"
    tool_venv_bin.mkdir(parents=True)
    venv_python = tool_venv_bin / "python"
    venv_python.write_text("", encoding="utf-8")
    venv_localcolab = tool_venv_bin / "localcolab"
    venv_localcolab.write_text("#!/bin/sh\n", encoding="utf-8")
    venv_localcolab.chmod(0o755)
    venv_colab = tool_venv_bin / "colab"
    venv_colab.write_text("#!/bin/sh\necho 'Version: 0.8.1'\n", encoding="utf-8")
    venv_colab.chmod(0o755)

    user_bin = tmp_path / "local_bin"
    user_bin.mkdir()
    exposed_localcolab = user_bin / "localcolab"
    os.symlink(venv_localcolab, exposed_localcolab)

    # PATH contains user_bin (with only `localcolab`), NOT tool_venv_bin (where `colab` lives).
    monkeypatch.setenv("PATH", str(user_bin))
    monkeypatch.setattr(sys, "executable", str(venv_python))
    monkeypatch.setattr(sys, "argv", [str(exposed_localcolab)])

    adapter = ColabCliAdapter(min_version="0.8.1")
    assert adapter.detect_and_verify() == "0.8.1"


def test_missing_explicit_binary_path(tmp_path: Path) -> None:
    adapter = ColabCliAdapter(binary_path=tmp_path / "does-not-exist", runner=FakeRunner())
    with pytest.raises(ColabCliMissingError):
        adapter.detect_and_verify()


def test_old_cli_version_rejected(tmp_path: Path) -> None:
    binary = _make_binary(tmp_path)
    runner = FakeRunner([CommandResult((str(binary), "version"), 0, "Version: 0.7.9\n", "")])
    adapter = ColabCliAdapter(binary_path=binary, min_version="0.8.1", runner=runner)
    with pytest.raises(ColabCliIncompatibleError, match="0.7.9"):
        adapter.detect_and_verify()


def test_unparseable_cli_version_rejected(tmp_path: Path) -> None:
    binary = _make_binary(tmp_path)
    runner = FakeRunner([CommandResult((str(binary), "version"), 0, "colab unknown\n", "")])
    adapter = ColabCliAdapter(binary_path=binary, runner=runner)
    with pytest.raises(ColabCliIncompatibleError):
        adapter.check_version()


def test_valid_cli_version(tmp_path: Path) -> None:
    binary = _make_binary(tmp_path)
    runner = FakeRunner([CommandResult((str(binary), "version"), 0, "Version: 0.8.1\n", "")])
    adapter = ColabCliAdapter(binary_path=binary, min_version="0.8.1", runner=runner)
    assert adapter.detect_and_verify() == "0.8.1"
    assert runner.calls[0]["args"] == [str(binary), "version"]


def test_global_flags_always_precede_subcommand(tmp_path: Path) -> None:
    binary = _make_binary(tmp_path)
    cfg = tmp_path / "sessions.json"
    runner = FakeRunner(
        [
            CommandResult(
                args=(),
                returncode=0,
                stdout="[colab] No active sessions found on server.\n",
                stderr="",
            )
        ]
    )
    adapter = ColabCliAdapter(
        binary_path=binary,
        auth_mode=AuthMode.ADC,
        colab_config_path=cfg,
        runner=runner,
    )
    assert adapter.list_sessions() == []
    assert runner.calls[0]["args"] == [
        str(binary),
        "--auth",
        "adc",
        "--config",
        str(cfg),
        "--no-public-api",
        "sessions",
    ]


def test_auth_guidance_contains_official_flows_and_warnings() -> None:
    adapter = ColabCliAdapter(runner=FakeRunner())
    guidance = adapter.get_auth_guidance()
    assert "oauth2" in guidance.lower()
    assert "keyring" in guidance.lower()
    assert "SecretService" in guidance
    assert "colab logout" in guidance
    assert "--auth adc" in guidance
    assert (
        "gcloud auth application-default login "
        "--scopes=openid,https://www.googleapis.com/auth/cloud-platform,"
        "https://www.googleapis.com/auth/userinfo.email,"
        "https://www.googleapis.com/auth/colaboratory"
    ) in guidance
    assert "colab auth" in guidance


@pytest.mark.parametrize("gpu", SUPPORTED_GPUS)
def test_normalize_gpu_valid_case_insensitive(gpu: str) -> None:
    adapter = ColabCliAdapter(runner=FakeRunner())
    assert adapter.normalize_gpu(gpu.lower()) == gpu
    assert adapter.normalize_gpu(f"  {gpu} ") == gpu


def test_normalize_gpu_invalid() -> None:
    adapter = ColabCliAdapter(runner=FakeRunner())
    with pytest.raises(ColabGpuUnavailableError):
        adapter.normalize_gpu("RTX4090")


def test_provision_happy_path_uses_status(tmp_path: Path) -> None:
    binary = _make_binary(tmp_path)
    runner = FakeRunner(
        [
            CommandResult((), 0, "[colab] Creating session 'localcolab-12345678'...\n", ""),
            CommandResult(
                (),
                0,
                "[localcolab-12345678] m-s-abc123 | Hardware: T4 | Shape: HIGHMEM | "
                "Variant: GPU | Status: IDLE (0s)\n",
                "",
            ),
        ]
    )
    adapter = ColabCliAdapter(binary_path=binary, runner=runner)
    info = adapter.provision("localcolab-12345678", gpu="t4", high_mem=True)

    assert info.name == "localcolab-12345678"
    assert info.endpoint == "m-s-abc123"
    assert info.hardware == "T4"
    assert info.shape == "HIGHMEM"
    assert info.variant == "GPU"
    assert info.status == "IDLE (0s)"
    assert runner.calls[0]["args"] == [
        str(binary),
        "--auth",
        "oauth2",
        "--no-public-api",
        "new",
        "-s",
        "localcolab-12345678",
        "--gpu",
        "T4",
        "--high-mem",
    ]


def test_provision_falls_back_to_list_sessions(tmp_path: Path) -> None:
    binary = _make_binary(tmp_path)
    runner = FakeRunner(
        [
            CommandResult((), 0, "[colab] Session READY.\n", ""),
            CommandResult((), 1, "", "[colab] Session 'localcolab-aa11bb22' not found.\n"),
            CommandResult(
                (),
                0,
                "[localcolab-aa11bb22] m-s-xyz789 | Hardware: L4 | "
                "Shape: STANDARD | Variant: GPU\n",
                "",
            ),
        ]
    )
    adapter = ColabCliAdapter(binary_path=binary, runner=runner)
    info = adapter.provision("localcolab-aa11bb22", gpu="L4")

    assert info.endpoint == "m-s-xyz789"
    assert info.hardware == "L4"
    assert info.status is None


@pytest.mark.parametrize(
    ("stderr", "expected_exc", "expected_category", "expected_active", "expected_substring"),
    [
        (
            "Allocation refused (precondition failed): TooManyAssignmentsError",
            ColabQuotaError,
            ErrorCategory.QUOTA_LIMIT,
            False,
            None,
        ),
        (
            "Backend rejected accelerator A100 (HTTP 400)",
            ColabGpuUnavailableError,
            ErrorCategory.GPU_UNAVAILABLE,
            False,
            None,
        ),
        (
            "unsupported value 'V100'. Supported: T4, L4, G4, A100, H100",
            ColabGpuUnavailableError,
            ErrorCategory.GPU_UNAVAILABLE,
            False,
            None,
        ),
        (
            "Backend returned HTTP 503 Service Unavailable",
            ColabProvisioningError,
            ErrorCategory.PROVISIONING_FAILURE,
            False,
            "https://colab.research.google.com/",
        ),
        (
            "Backend returned HTTP 502 Bad Gateway",
            ColabProvisioningError,
            ErrorCategory.PROVISIONING_FAILURE,
            False,
            "https://colab.research.google.com/",
        ),
        (
            "Backend returned HTTP 504 Gateway Timeout",
            ColabProvisioningError,
            ErrorCategory.PROVISIONING_FAILURE,
            False,
            "https://colab.research.google.com/",
        ),
        (
            "Allocation request for T4 timed out",
            ColabProvisioningError,
            ErrorCategory.PROVISIONING_FAILURE,
            True,
            None,
        ),
        (
            "google.auth.exceptions.RefreshError: token expired",
            ColabAuthError,
            ErrorCategory.AUTH_FAILURE,
            False,
            "colab logout",
        ),
        (
            "DefaultCredentialsError: Could not automatically determine credentials",
            ColabAuthError,
            ErrorCategory.AUTH_FAILURE,
            False,
            "--auth adc",
        ),
        (
            "HTTP 401 Unauthorized: OAuth keyring locked",
            ColabAuthError,
            ErrorCategory.AUTH_FAILURE,
            False,
            "SecretService",
        ),
        (
            "requests.exceptions.ConnectionError: NameResolutionError DNS lookup failed",
            ColabProvisioningError,
            ErrorCategory.NETWORK_ERROR,
            False,
            None,
        ),
        (
            "SSLError: certificate verify failed",
            ColabProvisioningError,
            ErrorCategory.NETWORK_ERROR,
            False,
            None,
        ),
        (
            "unexpected internal crash without known marker",
            ColabProvisioningError,
            ErrorCategory.INTERNAL_ERROR,
            False,
            None,
        ),
    ],
)
def test_provision_error_classification(
    tmp_path: Path,
    stderr: str,
    expected_exc: type[LocalColabError],
    expected_category: ErrorCategory,
    expected_active: bool,
    expected_substring: str | None,
) -> None:
    binary = _make_binary(tmp_path)
    runner = FakeRunner([CommandResult((), 1, "", stderr)])
    adapter = ColabCliAdapter(binary_path=binary, runner=runner)

    with pytest.raises(expected_exc) as exc_info:
        adapter.provision("localcolab-err00001", gpu="T4")

    err = exc_info.value
    assert err.category == expected_category
    assert err.runtime_may_be_active is expected_active
    if expected_substring is not None:
        assert expected_substring in err.suggested_fix


def test_provision_runner_timeout_marks_runtime_may_be_active(tmp_path: Path) -> None:
    binary = _make_binary(tmp_path)
    runner = FakeRunner([TimeoutError("Command timed out after 180.0s")])
    adapter = ColabCliAdapter(binary_path=binary, runner=runner)

    with pytest.raises(ColabProvisioningError) as exc_info:
        adapter.provision("localcolab-timeout1", gpu="T4")

    assert exc_info.value.category == ErrorCategory.PROVISIONING_FAILURE
    assert exc_info.value.runtime_may_be_active is True


def test_runtime_operation_timeout_uses_runtime_disconnect_category(tmp_path: Path) -> None:
    binary = _make_binary(tmp_path)
    runner = FakeRunner([TimeoutError("Command timed out after 30.0s")])
    adapter = ColabCliAdapter(binary_path=binary, runner=runner)

    with pytest.raises(ColabProvisioningError) as exc_info:
        adapter.get_status("localcolab-active1")

    assert exc_info.value.category == ErrorCategory.RUNTIME_DISCONNECT
    assert exc_info.value.category != ErrorCategory.INTERNAL_ERROR


def test_list_sessions_and_get_status(tmp_path: Path) -> None:
    binary = _make_binary(tmp_path)
    runner = FakeRunner(
        [
            CommandResult(
                (),
                0,
                "[s1] m-s-1 | Hardware: T4 | Shape: STANDARD | Variant: GPU\n"
                "[s2] m-s-2 | Hardware: A100 | Shape: HIGHMEM | Variant: GPU\n",
                "",
            ),
            CommandResult(
                (),
                0,
                "[s1] m-s-1 | Hardware: T4 | Shape: STANDARD | Variant: GPU | Status: BUSY (2s)\n",
                "",
            ),
            CommandResult((), 1, "", "[colab] Session 'missing' not found.\n"),
        ]
    )
    adapter = ColabCliAdapter(binary_path=binary, runner=runner)

    sessions = adapter.list_sessions()
    assert len(sessions) == 2
    assert sessions[0].name == "s1"
    assert sessions[1].hardware == "A100"

    status = adapter.get_status("s1")
    assert status is not None
    assert status.status == "BUSY (2s)"

    assert adapter.get_status("missing") is None


def test_get_status_returns_none_for_different_session_name(tmp_path: Path) -> None:
    binary = _make_binary(tmp_path)
    runner = FakeRunner(
        [
            CommandResult(
                (),
                0,
                "[other-sess] m-s-999 | Hardware: T4 | Shape: STANDARD | "
                "Variant: GPU | Status: IDLE\n",
                "",
            )
        ]
    )
    adapter = ColabCliAdapter(binary_path=binary, runner=runner)

    assert adapter.get_status("target-sess") is None


def test_exec_code_stdin_and_file_and_validation(tmp_path: Path) -> None:
    binary = _make_binary(tmp_path)
    script = tmp_path / "run.py"
    script.write_text("print(1)\n", encoding="utf-8")
    runner = FakeRunner(
        [
            CommandResult((), 0, "hello\n", ""),
            CommandResult((), 0, "1\n", ""),
        ]
    )
    adapter = ColabCliAdapter(binary_path=binary, runner=runner)

    res1 = adapter.exec_code("s1", code="print('hello')", timeout=45.0, env={"FOO": "bar"})
    assert res1.returncode == 0
    assert res1.stdout == "hello\n"
    assert runner.calls[0]["args"] == [
        str(binary),
        "--auth",
        "oauth2",
        "--no-public-api",
        "exec",
        "-s",
        "s1",
        "--timeout",
        "45",
        "--env",
        "FOO=bar",
    ]
    assert runner.calls[0]["input_text"] == "print('hello')"

    res2 = adapter.exec_code("s1", file_path=script)
    assert res2.stdout == "1\n"
    assert runner.calls[1]["args"] == [
        str(binary),
        "--auth",
        "oauth2",
        "--no-public-api",
        "exec",
        "-s",
        "s1",
        "--timeout",
        "60",
        "-f",
        str(script),
    ]

    with pytest.raises(InvalidInputError):
        adapter.exec_code("s1")
    with pytest.raises(InvalidInputError):
        adapter.exec_code("s1", code="x", file_path=script)


def test_exec_ssh_command_and_file_operations(tmp_path: Path) -> None:
    binary = _make_binary(tmp_path)
    ed_key = tmp_path / "id_ed25519"
    ed_key.write_text("PRIVATE KEY\n", encoding="utf-8")
    (tmp_path / "id_ed25519.pub").write_text("ssh-ed25519 AAAAC3Nza user@host\n", encoding="utf-8")

    local_file = tmp_path / "agent.py"
    local_file.write_text("# agent\n", encoding="utf-8")

    runner = FakeRunner(
        [
            CommandResult((), 0, "ok\n", ""),
            CommandResult((), 0, "", ""),
            CommandResult((), 0, "", ""),
            CommandResult((), 0, "agent.py\nmodels/\n", ""),
            CommandResult((), 0, "", ""),
        ]
    )
    adapter = ColabCliAdapter(binary_path=binary, runner=runner)

    ssh_res = adapter.exec_ssh_command("s1", ["nvidia-smi", "-L"], identity=ed_key, force=True)
    assert ssh_res.stdout == "ok\n"
    assert runner.calls[0]["args"] == [
        str(binary),
        "--auth",
        "oauth2",
        "--no-public-api",
        "ssh",
        "-s",
        "s1",
        "-i",
        str(ed_key),
        "--force",
        "--",
        "nvidia-smi",
        "-L",
    ]

    adapter.upload_file("s1", local_file, "content/agent.py")
    assert runner.calls[1]["args"][-6:] == [
        "upload",
        "-s",
        "s1",
        "--",
        str(local_file),
        "content/agent.py",
    ]

    adapter.download_file("s1", "content/out.log", tmp_path / "out.log")
    assert runner.calls[2]["args"][-6:] == [
        "download",
        "-s",
        "s1",
        "--",
        "content/out.log",
        str(tmp_path / "out.log"),
    ]

    files = adapter.list_files("s1", "content")
    assert files == ["agent.py", "models/"]
    assert runner.calls[3]["args"][-5:] == ["ls", "-s", "s1", "--", "content"]

    adapter.remove_file("s1", "content/agent.py")
    assert runner.calls[4]["args"][-5:] == ["rm", "-s", "s1", "--", "content/agent.py"]


def test_build_ssh_proxy_command_and_rsa_rejection(tmp_path: Path) -> None:
    binary = _make_binary(tmp_path)
    ed_key = tmp_path / "id_ed25519"
    ed_key.write_text("PRIVATE\n", encoding="utf-8")
    (tmp_path / "id_ed25519.pub").write_text("ssh-ed25519 AAAAC3 user@host\n", encoding="utf-8")

    adapter = ColabCliAdapter(binary_path=binary, auth_mode=AuthMode.ADC, runner=FakeRunner())
    cmd = adapter.build_ssh_proxy_command("s1", identity=ed_key, force=True)
    assert cmd == [
        str(binary),
        "--auth",
        "adc",
        "--no-public-api",
        "ssh",
        "--proxy-mode",
        "-s",
        "s1",
        "-i",
        str(ed_key),
        "--force",
    ]

    # Reject id_rsa filename
    with pytest.raises(InvalidInputError) as exc1:
        adapter.build_ssh_proxy_command("s1", identity=tmp_path / "id_rsa")
    assert "ed25519" in exc1.value.suggested_fix

    # Reject id_rsa.pub filename
    with pytest.raises(InvalidInputError):
        adapter.build_ssh_proxy_command("s1", identity=tmp_path / "id_rsa.pub")

    # Reject custom-named key whose .pub starts with ssh-rsa
    custom_key = tmp_path / "my_custom_key"
    custom_key.write_text("PRIVATE\n", encoding="utf-8")
    (tmp_path / "my_custom_key.pub").write_text(
        "ssh-rsa AAAAB3NzaC1yc2E user@host\n", encoding="utf-8"
    )
    with pytest.raises(InvalidInputError) as exc2:
        adapter.build_ssh_proxy_command("s1", identity=custom_key)
    assert "ecdsa" in exc2.value.suggested_fix


def test_stop_session_confirmed_never_uses_all(tmp_path: Path) -> None:
    binary = _make_binary(tmp_path)
    runner = FakeRunner(
        [
            CommandResult((), 0, "[colab] Stopped session 's1'.\n", ""),
            CommandResult((), 1, "", "[colab] Session 's1' not found.\n"),
            CommandResult((), 0, "[colab] No active sessions found on server.\n", ""),
        ]
    )
    adapter = ColabCliAdapter(binary_path=binary, runner=runner)
    result = adapter.stop_session("s1", endpoint="m-s-1")

    assert result.confirmed is True
    assert result.still_active_on_backend is False
    assert "--all" not in runner.calls[0]["args"]
    assert runner.calls[0]["args"] == [
        str(binary),
        "--auth",
        "oauth2",
        "--no-public-api",
        "stop",
        "-s",
        "s1",
    ]


def test_stop_session_unconfirmed_when_still_in_status(tmp_path: Path) -> None:
    binary = _make_binary(tmp_path)
    runner = FakeRunner(
        [
            CommandResult((), 0, "", ""),
            CommandResult(
                (),
                0,
                "[s1] m-s-1 | Hardware: T4 | Shape: STANDARD | Variant: GPU | Status: IDLE (0s)\n",
                "",
            ),
        ]
    )
    adapter = ColabCliAdapter(binary_path=binary, runner=runner)
    result = adapter.stop_session("s1", endpoint="m-s-1")

    assert result.confirmed is False
    assert result.still_active_on_backend is True


def test_stop_session_unconfirmed_when_still_in_sessions_list(tmp_path: Path) -> None:
    binary = _make_binary(tmp_path)
    runner = FakeRunner(
        [
            CommandResult((), 0, "", ""),
            CommandResult((), 1, "", "[colab] Session 's1' not found.\n"),
            CommandResult(
                (),
                0,
                "[other] m-s-1 | Hardware: T4 | Shape: STANDARD | Variant: GPU\n",
                "",
            ),
        ]
    )
    adapter = ColabCliAdapter(binary_path=binary, runner=runner)
    result = adapter.stop_session("s1", endpoint="m-s-1")

    assert result.confirmed is False
    assert result.still_active_on_backend is True


def test_subprocess_runner_maps_missing_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = SubprocessRunner()

    def raise_missing(*args: object, **kwargs: object) -> object:
        assert kwargs.get("shell") is False
        raise FileNotFoundError("colab not found")

    monkeypatch.setattr(subprocess, "run", raise_missing)
    with pytest.raises(ColabCliMissingError):
        runner.run(["colab", "version"])

    def raise_timeout(*args: object, **kwargs: object) -> object:
        assert kwargs.get("shell") is False
        raise subprocess.TimeoutExpired(cmd=["colab", "new"], timeout=10.0)

    monkeypatch.setattr(subprocess, "run", raise_timeout)
    with pytest.raises(CommandTimeoutError):
        runner.run(["colab", "new"], timeout=10.0)


def test_subprocess_runner_uses_devnull_when_no_input_and_preserves_timeout_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = SubprocessRunner()
    captured_kwargs: dict[str, object] = {}

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured_kwargs.update(kwargs)
        return subprocess.CompletedProcess(args=args[0], returncode=0, stdout="ok\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    runner.run(["colab", "sessions"], timeout=5.0)
    assert captured_kwargs.get("shell") is False
    assert captured_kwargs.get("stdin") is subprocess.DEVNULL
    assert "input" not in captured_kwargs

    def raise_timeout_with_prompt(*args: object, **kwargs: object) -> object:
        _ = (args, kwargs)
        raise subprocess.TimeoutExpired(
            cmd=["colab", "sessions"],
            timeout=15.0,
            output=b"To authorize colab-cli, visit this URL in any browser:\n",
            stderr=b"Enter the authorization code: ",
        )

    monkeypatch.setattr(subprocess, "run", raise_timeout_with_prompt)
    with pytest.raises(CommandTimeoutError) as exc_info:
        runner.run(["colab", "sessions"], timeout=15.0)
    assert "authorize colab-cli" in exc_info.value.stdout.lower()
    assert "enter the authorization code" in exc_info.value.stderr.lower()


def test_check_auth_passes_when_authenticated(tmp_path: Path) -> None:
    binary = _make_binary(tmp_path)
    runner = FakeRunner([CommandResult((), 0, "[colab] No active sessions found on server.\n", "")])
    adapter = ColabCliAdapter(binary_path=binary, runner=runner)
    adapter.check_auth()
    assert runner.calls[0]["args"] == [
        str(binary),
        "--auth",
        "oauth2",
        "--no-public-api",
        "sessions",
    ]


@pytest.mark.parametrize(
    "response",
    [
        CommandResult(
            (),
            1,
            "",
            "To authorize colab-cli, visit this URL in any browser:\n"
            "Enter the authorization code: EOFError: EOF when reading a line\n",
        ),
        CommandTimeoutError(
            "Command timed out after 15.0s: colab sessions",
            stdout="After approving, Google will display an authorization code.\n",
            stderr="Enter the authorization code: ",
        ),
    ],
)
def test_check_auth_detects_oauth_prompt_and_raises_clear_auth_error(
    tmp_path: Path,
    response: CommandResult | Exception,
) -> None:
    binary = _make_binary(tmp_path)
    runner = FakeRunner([response])
    adapter = ColabCliAdapter(binary_path=binary, runner=runner)
    with pytest.raises(ColabAuthError) as exc_info:
        adapter.check_auth()
    err = exc_info.value
    assert err.category == ErrorCategory.AUTH_FAILURE
    assert err.runtime_may_be_active is False
    assert "colab sessions" in err.suggested_fix
    assert "authorization code" in err.summary.lower()


def test_provision_detects_oauth_prompt_on_timeout_as_auth_error(tmp_path: Path) -> None:
    binary = _make_binary(tmp_path)
    runner = FakeRunner(
        [
            CommandTimeoutError(
                "Command timed out after 180.0s: colab new",
                stdout="To authorize colab-cli, visit this URL in any browser:\n",
                stderr="Enter the authorization code: ",
            )
        ]
    )
    adapter = ColabCliAdapter(binary_path=binary, runner=runner)
    with pytest.raises(ColabAuthError) as exc_info:
        adapter.provision("localcolab-auth1", gpu="T4")
    assert exc_info.value.category == ErrorCategory.AUTH_FAILURE
    assert exc_info.value.runtime_may_be_active is False
    assert "colab sessions" in exc_info.value.suggested_fix


def test_exec_code_cold_kernel_timeout_raises_outer_ceiling_and_translates_timeout(
    tmp_path: Path,
) -> None:
    binary = _make_binary(tmp_path)
    runner = FakeRunner(
        [
            CommandResult((), 0, "ok\n", ""),
            CommandTimeoutError("Command timed out after 165.0s: colab exec"),
        ]
    )
    adapter = ColabCliAdapter(binary_path=binary, runner=runner)

    res = adapter.exec_code("s-cold", code="print('ok')", timeout=150.0)
    assert res.returncode == 0
    assert runner.calls[0]["args"] == [
        str(binary),
        "--auth",
        "oauth2",
        "--no-public-api",
        "exec",
        "-s",
        "s-cold",
        "--timeout",
        "150",
    ]
    assert runner.calls[0]["timeout"] == 165.0

    with pytest.raises(ColabProvisioningError) as exc_info:
        adapter.exec_code("s-cold", code="print('slow')", timeout=150.0)
    assert exc_info.value.category == ErrorCategory.RUNTIME_DISCONNECT
    assert exc_info.value.runtime_may_be_active is True
    assert runner.calls[1]["timeout"] == 165.0
