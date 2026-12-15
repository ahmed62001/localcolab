"""Unit tests for the LocalColab Typer CLI surface."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from localcolab import __version__
from localcolab.cli import CliRuntime, app
from localcolab.config import LocalColabConfig
from localcolab.errors import ColabCliIncompatibleError, ColabCliMissingError
from localcolab.logging import SecretRegistry
from localcolab.models import (
    AuthMode,
    ColabSessionInfo,
    ProvisionOutcome,
    SessionRecord,
    SessionStatus,
    StopResult,
)
from localcolab.protocol import (
    BuildProfile,
    CacheEntryMetadata,
    CacheVerificationResult,
)

runner = CliRunner()


def _make_record(
    *,
    status: SessionStatus = SessionStatus.PROVISIONED,
    requested_gpu: str | None = "T4",
    actual_gpu: str | None = "T4",
    last_error: str | None = None,
) -> SessionRecord:
    now = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)
    return SessionRecord(
        session_id="sess-001",
        colab_session_name="localcolab-deadbeef",
        colab_endpoint="m-s-abc123",
        model_input="https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF",
        requested_gpu=requested_gpu,
        actual_gpu=actual_gpu,
        machine_shape="standard",
        local_port=8080,
        hf_token_env=None,
        auth_mode=AuthMode.OAUTH2,
        status=status,
        managed_by_localcolab=True,
        created_at=now,
        updated_at=now,
        last_error=last_error,
    )


def _make_colab_info(
    *,
    hardware: str = "T4",
    status: str | None = "running",
) -> ColabSessionInfo:
    return ColabSessionInfo(
        name="localcolab-deadbeef",
        endpoint="m-s-abc123",
        hardware=hardware,
        shape="standard",
        variant="GPU",
        status=status,
    )


class _FakeStore:
    def __init__(
        self,
        active: SessionRecord | None = None,
        last: SessionRecord | None = None,
    ) -> None:
        self._active = active
        self._last = last

    def get_active(self) -> SessionRecord | None:
        return self._active

    def get_last(self) -> SessionRecord | None:
        return self._last


class _FakeLifecycle:
    def __init__(self) -> None:
        self.start_calls: list[dict[str, Any]] = []
        self.start_outcome: ProvisionOutcome | None = None
        self.start_error: Exception | None = None
        self.status_result: tuple[SessionRecord | None, ColabSessionInfo | None] = (None, None)
        self.status_error: Exception | None = None
        self.restart_outcome: ProvisionOutcome | None = None
        self.restart_error: Exception | None = None
        self.stop_result: StopResult | None = None
        self.stop_error: Exception | None = None

    def start_session(
        self,
        model_input: str,
        *,
        gpu: str | None = None,
        port: int = 8080,
        hf_token_env: str | None = None,
        auth_mode: AuthMode = AuthMode.OAUTH2,
        post_provision_hook: Any = None,
    ) -> ProvisionOutcome:
        self.start_calls.append(
            {
                "model_input": model_input,
                "gpu": gpu,
                "port": port,
                "hf_token_env": hf_token_env,
                "auth_mode": auth_mode,
            }
        )
        if self.start_error is not None:
            raise self.start_error
        assert self.start_outcome is not None
        return self.start_outcome

    def get_status(self) -> tuple[SessionRecord | None, ColabSessionInfo | None]:
        if self.status_error is not None:
            raise self.status_error
        return self.status_result

    def restart_session(self) -> ProvisionOutcome:
        if self.restart_error is not None:
            raise self.restart_error
        assert self.restart_outcome is not None
        return self.restart_outcome

    def stop_session(self) -> StopResult:
        if self.stop_error is not None:
            raise self.stop_error
        assert self.stop_result is not None
        return self.stop_result


class _FakeCacheStore:
    def __init__(
        self,
        entries: list[CacheEntryMetadata] | None = None,
        verifications: dict[str, CacheVerificationResult] | None = None,
    ) -> None:
        self._entries: dict[str, CacheEntryMetadata] = {
            entry.build_id: entry for entry in (entries or [])
        }
        self._verifications: dict[str, CacheVerificationResult] = dict(verifications or {})
        self.deleted_ids: list[str] = []

    def list_builds(self) -> list[CacheEntryMetadata]:
        return list(self._entries.values())

    def get_build(self, build_id: str) -> CacheEntryMetadata | None:
        return self._entries.get(build_id)

    def verify_build(self, build_id: str) -> CacheVerificationResult:
        if build_id in self._verifications:
            return self._verifications[build_id]
        entry = self._entries.get(build_id)
        if entry is None:
            return CacheVerificationResult(
                build_id=build_id,
                valid=False,
                reasons=[f"Build '{build_id}' not found in cache."],
                entry=None,
            )
        return CacheVerificationResult(
            build_id=build_id,
            valid=True,
            reasons=[],
            entry=entry,
        )

    def verify_all(self) -> list[CacheVerificationResult]:
        return [self.verify_build(build_id) for build_id in self._entries]

    def delete_build(self, build_id: str) -> bool:
        if build_id not in self._entries:
            return False
        del self._entries[build_id]
        self.deleted_ids.append(build_id)
        return True


def _make_cache_entry(
    *,
    build_id: str = "build-t4-001",
    created_at: datetime | None = None,
    archive_sha256: str = "a" * 64,
    archive_size_bytes: int = 50 * 1024 * 1024,
    gpu_name: str = "Tesla T4",
    gpu_compute_capability: str = "7.5",
    cuda_arch: str = "sm_75",
    cuda_version: str = "12.4",
    driver_version: str = "550.54.15",
    drive_remote_path: str | None = None,
) -> CacheEntryMetadata:
    return CacheEntryMetadata(
        build_id=build_id,
        created_at=created_at or datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC),
        archive_filename="build.tar.gz",
        archive_sha256=archive_sha256,
        archive_size_bytes=archive_size_bytes,
        binary_sha256="b" * 64,
        profile=BuildProfile(
            gpu_name=gpu_name,
            gpu_compute_capability=gpu_compute_capability,
            cuda_arch=cuda_arch,
            cuda_version=cuda_version,
            driver_version=driver_version,
        ),
        drive_remote_path=drive_remote_path,
    )


def _install_fake_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    lifecycle: _FakeLifecycle | None = None,
    store: _FakeStore | None = None,
    cache_store: _FakeCacheStore | None = None,
) -> tuple[CliRuntime, _FakeLifecycle, _FakeStore]:
    fake_lifecycle = lifecycle or _FakeLifecycle()
    fake_store = store or _FakeStore()
    fake_cache_store = cache_store or _FakeCacheStore()
    registry = SecretRegistry()
    config = LocalColabConfig(
        config_dir=tmp_path / "config",
        state_dir=tmp_path / "state",
        cache_dir=tmp_path / "cache",
        log_dir=tmp_path / "logs",
    )
    runtime = CliRuntime(
        config=config,
        registry=registry,
        logger=logging.getLogger("localcolab.test"),
        store=fake_store,  # type: ignore[arg-type]
        adapter=object(),  # type: ignore[arg-type]
        lifecycle=fake_lifecycle,  # type: ignore[arg-type]
        cache_store=fake_cache_store,  # type: ignore[arg-type]
        verbose=False,
    )

    def _fake_build_runtime(
        auth_mode: AuthMode = AuthMode.OAUTH2,
        colab_config: Path | None = None,
        verbose: bool = False,
    ) -> CliRuntime:
        runtime.config = config.model_copy(
            update={"auth_mode": auth_mode, "colab_config_path": colab_config}
        )
        runtime.verbose = verbose
        return runtime

    monkeypatch.setattr("localcolab.cli.build_runtime", _fake_build_runtime)
    return runtime, fake_lifecycle, fake_store


def test_root_help_includes_disclaimer_license_and_terms() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    normalized = " ".join(result.output.split())
    assert (
        "Independent project; not an official Google product or endorsed by Google." in normalized
    )
    assert "MIT License" in normalized
    assert (
        "For personal interactive use only. "
        "Review current Google Colab Terms of Service before use." in normalized
    )


def test_version_option() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert f"localcolab {__version__}" in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["run", "--help"],
        ["status", "--help"],
        ["logs", "--help"],
        ["restart", "--help"],
        ["stop", "--help"],
        ["cache", "--help"],
        ["cache", "list", "--help"],
        ["cache", "verify", "--help"],
        ["cache", "delete", "--help"],
        ["cache", "upload-drive", "--help"],
    ],
)
def test_all_subcommand_help_outputs(args: list[str]) -> None:
    result = runner.invoke(app, args)
    assert result.exit_code == 0
    assert "Usage:" in result.output


def test_run_help_has_no_concurrency_option() -> None:
    result = runner.invoke(app, ["run", "--help"])
    assert result.exit_code == 0
    assert "--concurrency" not in result.output
    assert "--gpu" in result.output
    assert "--port" in result.output
    assert "--hf-token-env" in result.output


def test_run_command_success_and_secret_registration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    runtime, lifecycle, _ = _install_fake_runtime(monkeypatch, tmp_path)
    record = _make_record(requested_gpu="L4", actual_gpu="L4")
    info = _make_colab_info(hardware="L4")
    lifecycle.start_outcome = ProvisionOutcome(record=record, colab_info=info)

    secret_token = "hf_superSecretTokenValue12345"
    monkeypatch.setenv("MY_HF_TOKEN", secret_token)

    result = runner.invoke(
        app,
        [
            "run",
            "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF",
            "--gpu",
            "L4",
            "--port",
            "8080",
            "--hf-token-env",
            "MY_HF_TOKEN",
        ],
    )
    assert result.exit_code == 0
    assert "sess-001" in result.output
    assert "localcolab-deadbeef" in result.output
    assert "L4" in result.output
    assert "127.0.0.1:8080" in result.output
    assert "Phases 2-4" in result.output
    assert "localcolab stop" in result.output
    assert secret_token not in result.output

    assert len(lifecycle.start_calls) == 1
    assert lifecycle.start_calls[0]["hf_token_env"] == "MY_HF_TOKEN"
    assert secret_token in runtime.registry.values()


def test_missing_colab_cli_error_formatted_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _, lifecycle, _ = _install_fake_runtime(monkeypatch, tmp_path)
    lifecycle.start_error = ColabCliMissingError()

    result = runner.invoke(app, ["run", "org/model"])
    assert result.exit_code != 0
    assert "colab_cli_missing" in result.output
    assert "Suggested fix:" in result.output
    assert "Traceback" not in result.output


def test_incompatible_colab_cli_error_formatted_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _, lifecycle, _ = _install_fake_runtime(monkeypatch, tmp_path)
    lifecycle.status_error = ColabCliIncompatibleError(
        "Installed google-colab-cli 0.7.0 is older than required 0.8.1."
    )

    result = runner.invoke(app, ["status"])
    assert result.exit_code != 0
    assert "colab_cli_incompatible" in result.output
    assert "Suggested fix:" in result.output
    assert "Traceback" not in result.output


def test_unexpected_error_wrapped_unless_verbose(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _, lifecycle, _ = _install_fake_runtime(monkeypatch, tmp_path)
    lifecycle.status_error = RuntimeError("boom")

    non_verbose = runner.invoke(app, ["status"])
    assert non_verbose.exit_code != 0
    assert "internal_error" in non_verbose.output
    assert "Traceback" not in non_verbose.output

    verbose = runner.invoke(app, ["--verbose", "status"])
    assert verbose.exit_code != 0
    assert isinstance(verbose.exception, RuntimeError)


def test_status_no_active_session_with_last_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    last = _make_record(status=SessionStatus.FAILED, last_error="Quota exceeded")
    _, lifecycle, _ = _install_fake_runtime(
        monkeypatch,
        tmp_path,
        store=_FakeStore(active=None, last=last),
    )
    lifecycle.status_result = (None, None)

    result = runner.invoke(app, ["status"])
    assert result.exit_code == 0
    assert "No active LocalColab session." in result.output
    assert "sess-001" in result.output
    assert "failed" in result.output
    assert "Quota exceeded" in result.output


def test_status_active_session_marks_phase5_metrics_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    record = _make_record()
    info = _make_colab_info()
    _, lifecycle, _ = _install_fake_runtime(
        monkeypatch,
        tmp_path,
        store=_FakeStore(active=record, last=record),
    )
    lifecycle.status_result = (record, info)

    result = runner.invoke(app, ["status"])
    assert result.exit_code == 0
    assert "Active LocalColab session:" in result.output
    assert "localcolab-deadbeef" in result.output
    assert "m-s-abc123" in result.output
    assert "127.0.0.1:8080" in result.output
    for label in (
        "VRAM used:",
        "Quantization:",
        "Context length:",
        "Parallel target:",
        "Running requests:",
        "Queued requests:",
        "Token counts:",
        "Generation speed:",
        "Idle duration:",
    ):
        assert label in result.output
    assert "unavailable" in result.output


def test_logs_empty_and_redacted_and_follow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    runtime, _, _ = _install_fake_runtime(monkeypatch, tmp_path)
    runtime.follow_max_polls = 1

    empty_res = runner.invoke(app, ["logs"])
    assert empty_res.exit_code == 0
    assert "No logs recorded yet." in empty_res.output

    runtime.config.log_dir.mkdir(parents=True, exist_ok=True)
    runtime.config.log_file.write_text(
        "2026-12-10T12:00:00Z [cli] starting with hf_abcdefghijklmnopqrstuvwxyz12345\n"
        "2026-12-10T12:00:01Z [cli] ready\n",
        encoding="utf-8",
    )

    res = runner.invoke(app, ["logs", "--lines", "10", "--follow"])
    assert res.exit_code == 0
    assert "hf_abcdefghijklmnopqrstuvwxyz12345" not in res.output
    assert "[REDACTED]" in res.output
    assert "ready" in res.output
    assert "Phases 2/5" not in res.output


def test_restart_command_highlights_gpu_change(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _, lifecycle, _ = _install_fake_runtime(monkeypatch, tmp_path)
    record = _make_record(requested_gpu=None, actual_gpu="L4")
    info = _make_colab_info(hardware="L4")
    lifecycle.restart_outcome = ProvisionOutcome(
        record=record,
        colab_info=info,
        gpu_changed=True,
    )

    result = runner.invoke(app, ["restart"])
    assert result.exit_code == 0
    assert "LocalColab session restarted:" in result.output
    assert "GPU changed" in result.output
    assert "L4" in result.output


def test_stop_command_success(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _, lifecycle, _ = _install_fake_runtime(monkeypatch, tmp_path)
    lifecycle.stop_result = StopResult(
        session_name="localcolab-deadbeef",
        confirmed=True,
        message="Colab backend confirmed session removal.",
    )

    result = runner.invoke(app, ["stop"])
    assert result.exit_code == 0
    assert "localcolab-deadbeef" in result.output
    assert "released" in result.output
    assert "cleared" in result.output


def test_cache_help_has_no_phase2_stub_wording() -> None:
    result = runner.invoke(app, ["cache", "--help"])
    assert result.exit_code == 0
    assert "Phase 2+" not in result.output


def test_cache_list_empty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_fake_runtime(monkeypatch, tmp_path, cache_store=_FakeCacheStore())
    result = runner.invoke(app, ["cache", "list"])
    assert result.exit_code == 0
    assert "No cached llama.cpp builds found." in result.output


def test_cache_list_populated_short_and_verbose_sha(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    full_sha = "0123456789abcdef" * 4
    entry1 = _make_cache_entry(
        build_id="build-t4-001",
        archive_sha256=full_sha,
        archive_size_bytes=25 * 1024 * 1024,
        drive_remote_path=None,
    )
    entry2 = _make_cache_entry(
        build_id="build-l4-002",
        created_at=datetime(2026, 12, 10, 13, 0, 0, tzinfo=UTC),
        archive_sha256="fedcba9876543210" * 4,
        archive_size_bytes=32 * 1024 * 1024,
        gpu_name="NVIDIA L4",
        gpu_compute_capability="8.9",
        cuda_arch="sm_89",
        cuda_version="12.6",
        driver_version="560.35.03",
        drive_remote_path="/content/drive/MyDrive/localcolab/build-l4-002.tar.gz",
    )
    _install_fake_runtime(
        monkeypatch,
        tmp_path,
        cache_store=_FakeCacheStore(entries=[entry1, entry2]),
    )

    short_res = runner.invoke(app, ["cache", "list"])
    assert short_res.exit_code == 0
    assert "build-t4-001" in short_res.output
    assert "v1.1.1" in short_res.output
    assert "1579b02545" in short_res.output
    assert "Tesla T4" in short_res.output
    assert "7.5" in short_res.output
    assert "sm_75" in short_res.output
    assert "12.4" in short_res.output
    assert "550.54.15" in short_res.output
    assert "25.00 MiB" in short_res.output
    assert "0123456789abcdef..." in short_res.output
    assert full_sha not in short_res.output
    assert "not uploaded" in short_res.output
    assert "build-l4-002" in short_res.output
    assert "uploaded: /content/drive/MyDrive/localcolab/build-l4-002.tar.gz" in short_res.output

    verbose_res = runner.invoke(app, ["--verbose", "cache", "list"])
    assert verbose_res.exit_code == 0
    assert full_sha in verbose_res.output

    sub_verbose_res = runner.invoke(app, ["cache", "list", "--verbose"])
    assert sub_verbose_res.exit_code == 0
    assert full_sha in sub_verbose_res.output


def test_cache_verify_single_valid_and_corrupt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    good = _make_cache_entry(build_id="build-good")
    bad = _make_cache_entry(build_id="build-bad")
    cache_store = _FakeCacheStore(
        entries=[good, bad],
        verifications={
            "build-bad": CacheVerificationResult(
                build_id="build-bad",
                valid=False,
                reasons=["SHA-256 mismatch", "Archive is truncated"],
                entry=bad,
            ),
        },
    )
    _install_fake_runtime(monkeypatch, tmp_path, cache_store=cache_store)

    ok_res = runner.invoke(app, ["cache", "verify", "build-good"])
    assert ok_res.exit_code == 0
    assert "PASS" in ok_res.output
    assert "build-good" in ok_res.output

    bad_res = runner.invoke(app, ["cache", "verify", "build-bad"])
    assert bad_res.exit_code == 1
    assert "FAIL" in bad_res.output
    assert "build-bad" in bad_res.output
    assert "SHA-256 mismatch" in bad_res.output
    assert "Archive is truncated" in bad_res.output


def test_cache_verify_all_empty_and_mixed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_fake_runtime(monkeypatch, tmp_path, cache_store=_FakeCacheStore())
    empty_res = runner.invoke(app, ["cache", "verify"])
    assert empty_res.exit_code == 0
    assert "No cached llama.cpp builds to verify." in empty_res.output

    good = _make_cache_entry(build_id="build-good")
    bad = _make_cache_entry(build_id="build-bad")
    cache_store = _FakeCacheStore(
        entries=[good, bad],
        verifications={
            "build-bad": CacheVerificationResult(
                build_id="build-bad",
                valid=False,
                reasons=["Corrupted tar archive"],
                entry=bad,
            ),
        },
    )
    _install_fake_runtime(monkeypatch, tmp_path, cache_store=cache_store)
    mixed_res = runner.invoke(app, ["cache", "verify"])
    assert mixed_res.exit_code == 1
    assert "PASS  build-good" in mixed_res.output
    assert "FAIL  build-bad" in mixed_res.output
    assert "Corrupted tar archive" in mixed_res.output


def test_cache_delete_existing_and_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    entry = _make_cache_entry(build_id="build-del-1")
    cache_store = _FakeCacheStore(entries=[entry])
    _install_fake_runtime(monkeypatch, tmp_path, cache_store=cache_store)

    ok_res = runner.invoke(app, ["cache", "delete", "build-del-1"])
    assert ok_res.exit_code == 0
    assert "build-del-1" in ok_res.output
    assert cache_store.deleted_ids == ["build-del-1"]

    missing_res = runner.invoke(app, ["cache", "delete", "build-missing"])
    assert missing_res.exit_code != 0
    assert "invalid_state" in missing_res.output
    assert "build-missing" in missing_res.output
    assert "Traceback" not in missing_res.output


def test_cache_upload_drive_skip_and_decline_prompt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_fake_runtime(monkeypatch, tmp_path, cache_store=_FakeCacheStore())

    skip_res = runner.invoke(app, ["cache", "upload-drive", "--skip"])
    assert skip_res.exit_code == 0
    assert "skipped" in skip_res.output.lower()
    assert "local" in skip_res.output.lower()

    decline_res = runner.invoke(app, ["cache", "upload-drive"], input="n\n")
    assert decline_res.exit_code == 0
    assert "skipped" in decline_res.output.lower()
    assert "optional" in decline_res.output.lower()


def test_cache_upload_drive_yes_corrupt_build_fails_cache_corrupt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    bad = _make_cache_entry(build_id="build-corrupt")
    cache_store = _FakeCacheStore(
        entries=[bad],
        verifications={
            "build-corrupt": CacheVerificationResult(
                build_id="build-corrupt",
                valid=False,
                reasons=["Archive SHA-256 mismatch"],
                entry=bad,
            ),
        },
    )
    _install_fake_runtime(monkeypatch, tmp_path, cache_store=cache_store)

    res = runner.invoke(app, ["cache", "upload-drive", "build-corrupt", "--yes"])
    assert res.exit_code != 0
    assert "cache_corrupt" in res.output
    assert "Archive SHA-256 mismatch" in res.output
    assert "Traceback" not in res.output


def test_cache_upload_drive_yes_no_active_session_fails_drive_upload_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    older = _make_cache_entry(
        build_id="build-old",
        created_at=datetime(2026, 12, 9, 12, 0, 0, tzinfo=UTC),
    )
    newer = _make_cache_entry(
        build_id="build-new",
        created_at=datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC),
    )
    cache_store = _FakeCacheStore(entries=[older, newer])
    _install_fake_runtime(
        monkeypatch,
        tmp_path,
        store=_FakeStore(active=None),
        cache_store=cache_store,
    )

    res = runner.invoke(app, ["cache", "upload-drive", "--yes"])
    assert res.exit_code != 0
    assert "drive_upload_failure" in res.output
    assert "colab drivemount" in res.output
    assert "optional" in res.output.lower()
    assert "Traceback" not in res.output


def test_cache_upload_drive_yes_empty_cache_fails_invalid_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_fake_runtime(monkeypatch, tmp_path, cache_store=_FakeCacheStore())

    res = runner.invoke(app, ["cache", "upload-drive", "--yes"])
    assert res.exit_code != 0
    assert "invalid_state" in res.output
    assert "Traceback" not in res.output
