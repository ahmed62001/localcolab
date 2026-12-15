"""Batch 7 security regression tests for log/CLI/HF control & escape injection (LC-M19)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
import typer

from localcolab.cli import (
    _handle_error,
    _render_cache_entry,
    _render_restart_diff,
    _render_session_summary,
    _render_stop_report,
)
from localcolab.errors import ErrorCategory, InvalidModelUrlError, LocalColabError
from localcolab.huggingface import _validate_safe_segment, parse_hf_input
from localcolab.logging import (
    SecretRegistry,
    append_remote_logs,
    configure_logging,
    read_combined_redacted_logs,
    sanitize_control_chars,
    sanitize_terminal_text,
)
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
    RestartDiff,
)


def _assert_no_raw_escapes(text: str) -> None:
    for bad in ("\x1b", "\x07", "\x9b", "\x9d", "\x85", "\x7f", "\r"):
        assert bad not in text, f"Found unescaped control/escape byte {bad!r} in: {text!r}"


def test_log_and_cli_renderers_strip_crlf_and_ansi_c1_escapes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """LC-M19: HF parser, logger, and CLI renderers must reject/sanitize CRLF, ANSI, and C1."""
    # 1. Hugging Face segment validation rejects DEL (\x7f) and C1 (0x80..0x9f).
    for bad_seg in ("rev\x7fname", "rev\x9bname", "rev\x80name", "rev\x9fname"):
        with pytest.raises(InvalidModelUrlError):
            _validate_safe_segment(bad_seg, label="revision")

    for bad_input in (
        "owner/repo@main\x9b31m",
        "owner/repo@main\x7f",
        "https://huggingface.co/owner/repo/tree/main%7f",
        "https://huggingface.co/owner/repo/tree/main%c2%9b",
    ):
        with pytest.raises(InvalidModelUrlError):
            parse_hf_input(bad_input)

    # 2. Logging escapes/strips newline/CR log injection and ANSI/C1 escapes.
    log_dir = tmp_path / "logs"
    cli_log = log_dir / "localcolab.log"
    remote_log = log_dir / "remote.log"
    registry = SecretRegistry()
    logger = configure_logging(log_dir, registry=registry, logger_name="localcolab.test.m19")
    try:
        logger.info(
            "User message %s",
            "ok\n2026-01-01T00:00:00Z [cli] INFO fake: spoofed\r\x1b]0;pwn\x07\x9b31m",
        )
    finally:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)

    cli_log_lines = [line for line in cli_log.read_text(encoding="utf-8").splitlines() if line]
    assert len(cli_log_lines) == 1
    assert "spoofed" in cli_log_lines[0]
    _assert_no_raw_escapes(cli_log_lines[0])

    append_remote_logs(
        remote_log,
        [
            (
                "agent\n[cli] forged",
                "line1\r\n[agent] forged \x1b[31mRED\x1b[0m \x9b32mGREEN",
                "2026-01-01T00:00:00Z\n[cli] forged",
            )
        ],
        extra_secrets=registry.values(),
    )
    combined = read_combined_redacted_logs(cli_log, remote_log, lines=20)
    assert len(combined) >= 2
    for line in combined:
        _assert_no_raw_escapes(line)

    # 3. CLI renderers sanitize CRLF, ANSI/OSC, and C1 escapes in rendered fields.
    ansi_spoof = "T4\x1b]0;title\x07\x9b31m\r\nSPOOFED_LINE"
    now = datetime.now(UTC)
    record = SessionRecord(
        session_id=f"sid-{ansi_spoof}",
        colab_session_name=f"colab-{ansi_spoof}",
        model_input=f"org/model-{ansi_spoof}",
        requested_gpu="T4",
        actual_gpu=ansi_spoof,
        machine_shape=ansi_spoof,
        colab_endpoint=f"m-s-{ansi_spoof}",
        local_port=8080,
        auth_mode=AuthMode.OAUTH2,
        status=SessionStatus.PROVISIONED,
        created_at=now,
        updated_at=now,
    )
    info = ColabSessionInfo(
        name=record.colab_session_name,
        endpoint=record.colab_endpoint or "m-s-x",
        hardware=ansi_spoof,
        shape=ansi_spoof,
        variant="GPU",
        status="running",
    )
    _render_session_summary(
        ProvisionOutcome(record=record, colab_info=info, notes=[ansi_spoof]),
        heading=f"Heading {ansi_spoof}",
    )
    _render_stop_report(
        StopResult(
            session_name=ansi_spoof,
            confirmed=False,
            message=ansi_spoof,
            next_action=ansi_spoof,
        )
    )
    _render_restart_diff(
        RestartDiff(
            previous_session_id=ansi_spoof,
            previous_status=ansi_spoof,
            gpu_changed=True,
            previous_gpu=ansi_spoof,
            new_gpu=ansi_spoof,
            notes=[ansi_spoof],
        )
    )
    _render_cache_entry(
        CacheEntryMetadata(
            build_id=f"build-{ansi_spoof}",
            created_at=now,
            archive_sha256="a" * 64,
            archive_size_bytes=123,
            binary_sha256="b" * 64,
            drive_remote_path=f"/drive/{ansi_spoof}",
            profile=BuildProfile(
                gpu_name=ansi_spoof,
                gpu_compute_capability="7.5",
                cuda_arch="75",
                cuda_version="13.0",
                driver_version=ansi_spoof,
            ),
        ),
        verbose=False,
    )

    out = capsys.readouterr().out
    _assert_no_raw_escapes(out)
    assert "\nSPOOFED_LINE" not in out

    # 4. _handle_error sanitizes ANSI/C1/CR in formatted error messages.
    with pytest.raises(typer.Exit):
        _handle_error(
            LocalColabError(
                category=ErrorCategory.INTERNAL_ERROR,
                summary=f"Bad summary {ansi_spoof}",
                cause=f"Bad cause {ansi_spoof}",
                suggested_fix=f"Fix {ansi_spoof}",
            ),
            runtime=None,
            verbose=False,
        )
    err_out = capsys.readouterr().err
    _assert_no_raw_escapes(err_out)
    assert "Bad summary" in err_out


def test_lc_m19_unicode_line_separators_escaped_and_rejected(tmp_path: Path) -> None:
    for sep in ("\u2028", "\u2029"):
        assert sep not in sanitize_control_chars(f"hello{sep}forged")
        assert sep not in sanitize_terminal_text(f"hello{sep}forged")
        with pytest.raises(InvalidModelUrlError):
            _validate_safe_segment(f"main{sep}forged", label="revision")
        with pytest.raises(InvalidModelUrlError):
            parse_hf_input("https://huggingface.co/owner/repo/tree/main%e2%80%a8forged")

    remote_log = tmp_path / "remote.log"
    append_remote_logs(
        remote_log,
        [("agent\u2028forged", "msg\u2028line2", "2026-12-15T00:00:00Z\u2029bad")],
    )
    lines = remote_log.read_text(encoding="utf-8").splitlines()
    assert all("\u2028" not in line and "\u2029" not in line for line in lines)
