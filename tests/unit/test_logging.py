"""Unit tests for `localcolab.logging`."""

from __future__ import annotations

import logging
import stat
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path

from localcolab.logging import (
    REDACTED,
    SecretRedactingFilter,
    SecretRegistry,
    append_remote_logs,
    configure_logging,
    follow_redacted_logs,
    read_combined_redacted_logs,
    read_redacted_logs,
    redact_secrets,
)


def test_secret_registry_ignores_short_and_sorts_longest_first() -> None:
    registry = SecretRegistry()
    registry.register(None)
    registry.register("")
    registry.register("abc")
    registry.register("   ")
    registry.register("tok1")
    registry.register("tok1_extended_secret")

    assert registry.values() == ("tok1_extended_secret", "tok1")

    registry.clear()
    assert registry.values() == ()


def test_redact_secrets_patterns_and_dynamic_values() -> None:
    samples = [
        ("Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.secret", "eyJhbGciOiJIUzI1NiJ9.secret"),
        ("Bearer super_secret_token_123", "super_secret_token_123"),
        (
            "https://example.colab.dev/?colab-runtime-proxy-token=proxy_tok_987654&foo=bar",
            "proxy_tok_987654",
        ),
        (
            "X-Colab-Ssh-Pubkey: ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKey user@host",
            "AAAAC3NzaC1lZDI1NTE5AAAAITestKey",
        ),
        ("token is hf_AbCdEfGhIjKlMnOpQrSt", "hf_AbCdEfGhIjKlMnOpQrSt"),
        ("key is lc_sk_0123456789abcdef", "lc_sk_0123456789abcdef"),
        ("X-LocalColab-Control-Secret: ctrl_secret_xyz123", "ctrl_secret_xyz123"),
        ('{"X-LocalColab-Control-Secret": "ctrl_secret_json_999"}', "ctrl_secret_json_999"),
        ('{"api_key": "sk-live-12345", "api-key": "sk-dash-67890"}', "sk-live-12345"),
        ('{"token": "tok_json_val", "secret": "sec_val", "password": "pw_val"}', "pw_val"),
        ("password=my_secret_pw authorization=Basic_abc123", "my_secret_pw"),
    ]

    for text, secret in samples:
        redacted = redact_secrets(text)
        assert secret not in redacted
        assert REDACTED in redacted

    dynamic_redacted = redact_secrets(
        "connecting with custom-runtime-val-999 and keeping ok_field=visible",
        extra_secrets=["custom-runtime-val-999"],
    )
    assert "custom-runtime-val-999" not in dynamic_redacted
    assert REDACTED in dynamic_redacted
    assert "ok_field=visible" in dynamic_redacted

    # Non-secret metadata field name ending in `_env` should remain intact.
    preserved = redact_secrets('{"hf_token_env": "HF_TOKEN"}')
    assert "HF_TOKEN" in preserved


def test_configure_logging_permissions_format_dedup_and_redaction(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    registry = SecretRegistry()
    registry.register("dynamic_secret_value_42")

    logger_name = "localcolab.test.configure"
    logger = configure_logging(log_dir, verbose=False, registry=registry, logger_name=logger_name)
    # Reconfiguring must not duplicate handlers.
    logger = configure_logging(log_dir, verbose=True, registry=registry, logger_name=logger_name)
    assert len(logger.handlers) == 1

    handler = logger.handlers[0]
    assert isinstance(handler, RotatingFileHandler)
    assert handler.maxBytes == 5 * 1024 * 1024
    assert handler.backupCount == 3

    log_file = log_dir / "localcolab.log"
    assert stat.S_IMODE(log_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(log_file.stat().st_mode) == 0o600

    logger.info("Starting with token %s and %s", "hf_1234567890abcdef", "dynamic_secret_value_42")
    logger.debug("Verbose detail", extra={"source": "colab"})
    try:
        raise RuntimeError("boom with lc_sk_secretkey12345 and dynamic_secret_value_42")
    except RuntimeError:
        logger.exception("Unhandled error")

    handler.flush()

    lines = read_redacted_logs(log_file, lines=50)
    joined = "\n".join(lines)
    assert "hf_1234567890abcdef" not in joined
    assert "dynamic_secret_value_42" not in joined
    assert "lc_sk_secretkey12345" not in joined
    assert "[cli] INFO" in joined
    assert "[colab] DEBUG" in joined
    assert "Z [" in joined
    assert REDACTED in joined

    # Clean up handlers on test logger
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()


def test_secret_redacting_filter_handles_bad_format_args() -> None:
    filt = SecretRedactingFilter()
    record = logging.LogRecord(
        name="localcolab.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="broken %d",
        args=("hf_1234567890abcdef",),
        exc_info=None,
    )
    assert filt.filter(record) is True
    assert "hf_1234567890abcdef" not in str(record.msg)
    assert REDACTED in str(record.msg)
    assert record.args == ()


def test_read_redacted_logs_missing_and_tail_redaction(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.log"
    assert read_redacted_logs(missing) == []

    log_file = tmp_path / "localcolab.log"
    log_file.write_text(
        "line 1\nline 2 Bearer leaked_tok_abc\nline 3 custom_dyn_secret\n",
        encoding="utf-8",
    )

    tail = read_redacted_logs(log_file, lines=2, extra_secrets=["custom_dyn_secret"])
    assert len(tail) == 2
    assert "leaked_tok_abc" not in tail[0]
    assert REDACTED in tail[0]
    assert "custom_dyn_secret" not in tail[1]
    assert REDACTED in tail[1]


def test_append_remote_logs_permissions_redaction_and_bounded_size(tmp_path: Path) -> None:
    remote_log = tmp_path / "logs" / "remote.log"
    append_remote_logs(
        remote_log,
        [
            (
                "agent",
                "Started with X-LocalColab-Control-Secret: ctrl_sec_123 and custom_dyn_1",
                "2026-12-13T02:00:01Z",
            ),
            ("llama-server", "Model loaded Bearer hf_AbCdEfGhIjKlMnOpQrSt", None),
        ],
        extra_secrets=["custom_dyn_1"],
    )

    assert stat.S_IMODE(remote_log.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(remote_log.stat().st_mode) == 0o600
    content = remote_log.read_text(encoding="utf-8")
    assert "2026-12-13T02:00:01Z [agent]" in content
    assert "[llama-server]" in content
    assert "ctrl_sec_123" not in content
    assert "custom_dyn_1" not in content
    assert "hf_AbCdEfGhIjKlMnOpQrSt" not in content
    assert REDACTED in content

    # Enforce bounded size by truncating oldest lines while keeping newest
    many_entries = [
        ("llama-server", f"entry-{i:03d} payload-padding-text", f"2026-12-13T02:01:{i:02d}Z")
        for i in range(30)
    ]
    append_remote_logs(remote_log, many_entries, max_bytes=300)
    assert stat.S_IMODE(remote_log.stat().st_mode) == 0o600
    assert remote_log.stat().st_size <= 300
    bounded_text = remote_log.read_text(encoding="utf-8")
    assert "entry-029" in bounded_text
    assert "entry-000" not in bounded_text


def test_read_combined_redacted_logs_merges_filters_and_redacts(tmp_path: Path) -> None:
    cli_log = tmp_path / "localcolab.log"
    remote_log = tmp_path / "remote.log"

    cli_log.write_text(
        "\n".join(
            [
                "2026-12-13T02:00:00Z [cli] INFO localcolab: starting lc_sk_cli_secret_000",
                "2026-12-13T02:00:03Z [cli] ERROR localcolab: traceback follows",
                "Traceback (most recent call last):",
                "RuntimeError: failed with Bearer tok_trace_123",
                "2026-12-13T02:00:05Z [cli] INFO localcolab: done",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    append_remote_logs(
        remote_log,
        [
            ("agent", "agent ready", "2026-12-13T02:00:01Z"),
            ("llama-server", "server listening", "2026-12-13T02:00:02Z"),
            ("agent", "metrics collected", "2026-12-13T02:00:04Z"),
        ],
    )

    merged = read_combined_redacted_logs(cli_log, remote_log, lines=20)
    assert len(merged) == 8
    assert merged[0].startswith("2026-12-13T02:00:00Z [cli]")
    assert merged[1].startswith("2026-12-13T02:00:01Z [agent]")
    assert merged[2].startswith("2026-12-13T02:00:02Z [llama-server]")
    assert merged[3].startswith("2026-12-13T02:00:03Z [cli]")
    assert merged[4] == "Traceback (most recent call last):"
    assert "tok_trace_123" not in merged[5]
    assert REDACTED in merged[5]
    assert merged[6].startswith("2026-12-13T02:00:04Z [agent]")
    assert merged[7].startswith("2026-12-13T02:00:05Z [cli]")
    assert "lc_sk_cli_secret_000" not in merged[0]

    only_agent = read_combined_redacted_logs(cli_log, remote_log, source_filter="agent")
    assert len(only_agent) == 2
    assert all("[agent]" in line for line in only_agent)

    only_last_two = read_combined_redacted_logs(cli_log, remote_log, lines=2)
    assert len(only_last_two) == 2
    assert "[agent] metrics collected" in only_last_two[0]
    assert "done" in only_last_two[1]


def test_follow_redacted_logs_tails_redacts_and_stops(tmp_path: Path) -> None:
    cli_log = tmp_path / "localcolab.log"
    remote_log = tmp_path / "remote.log"
    cli_log.write_text("2026-12-13T02:00:00Z [cli] old cli line\n", encoding="utf-8")
    remote_log.write_text("2026-12-13T02:00:00Z [agent] old agent line\n", encoding="utf-8")

    emitted: list[str] = []
    stop_event = threading.Event()

    def _emit(line: str) -> None:
        emitted.append(line)
        if len(emitted) >= 2:
            stop_event.set()

    worker = threading.Thread(
        target=follow_redacted_logs,
        args=(cli_log, remote_log),
        kwargs={
            "emit": _emit,
            "extra_secrets": ["dyn_follow_secret"],
            "poll_interval": 0.02,
            "stop_event": stop_event,
            "max_polls": 50,
        },
        daemon=True,
    )
    worker.start()

    # Wait briefly so initial EOF cursors are established before appending new lines.
    threading.Event().wait(0.05)
    with cli_log.open("a", encoding="utf-8") as fh:
        fh.write("2026-12-13T02:00:01Z [cli] new cli Bearer secret_follow_1\n")
    with remote_log.open("a", encoding="utf-8") as fh:
        fh.write("2026-12-13T02:00:02Z [llama-server] new server dyn_follow_secret\n")

    worker.join(timeout=3.0)
    assert not worker.is_alive()
    assert len(emitted) == 2
    assert "old cli line" not in "\n".join(emitted)
    assert "secret_follow_1" not in emitted[0]
    assert REDACTED in emitted[0]
    assert "dyn_follow_secret" not in emitted[1]
    assert REDACTED in emitted[1]

    # max_polls=1 exits cleanly even with no new lines
    follow_redacted_logs(
        cli_log,
        remote_log,
        emit=emitted.append,
        poll_interval=0.01,
        max_polls=1,
    )
