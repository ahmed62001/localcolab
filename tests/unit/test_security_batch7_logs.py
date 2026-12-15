"""Batch 7 security regression tests for LC-M16, LC-M18, and LC-M19 (logging side)."""

from __future__ import annotations

import base64
import os
import stat
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path

import pytest

from localcolab.agent.metrics import _redact_inline, read_remote_logs
from localcolab.config import ensure_secure_dir
from localcolab.errors import InvalidInputError
from localcolab.logging import (
    REDACTED,
    SecretRegistry,
    append_remote_logs,
    configure_logging,
    follow_redacted_logs,
    read_combined_redacted_logs,
    read_redacted_logs,
    redact_secrets,
    sanitize_control_chars,
    sanitize_terminal_text,
)
from localcolab.models import SessionRecord, SessionStatus
from localcolab.state import SessionStore


def test_logging_and_secure_dir_reject_symlinks_and_create_0600_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. ensure_secure_dir rejects symlinks and enforces 0o700 under umask(0o000).
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir(mode=0o755)
    sym_dir = tmp_path / "sym_secure_dir"
    sym_dir.symlink_to(outside_dir)
    with pytest.raises(InvalidInputError, match="symlink"):
        ensure_secure_dir(sym_dir)
    assert stat.S_IMODE(outside_dir.stat().st_mode) == 0o755

    # 2. Under umask(0o000), localcolab.log and remote.log are opened atomically with 0o600.
    open_modes: list[int] = []
    orig_os_open = os.open

    def _spy_open(
        path: os.PathLike[str] | str,
        flags: int,
        mode: int = 0o777,
        *args: object,
    ) -> int:
        open_modes.append(mode)
        return orig_os_open(path, flags, mode, *args)  # type: ignore[arg-type]

    old_umask = os.umask(0o000)
    logger = None
    try:
        monkeypatch.setattr(os, "open", _spy_open)
        log_dir = tmp_path / "umask_logs"
        logger = configure_logging(log_dir, logger_name="test.sec.b7.umask")
        logger.info("hello atomic log")
        for h in logger.handlers:
            h.flush()

        remote_log = log_dir / "remote.log"
        append_remote_logs(remote_log, [("agent", "remote line", "2026-12-13T00:00:00Z")])

        assert stat.S_IMODE(log_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE((log_dir / "localcolab.log").stat().st_mode) == 0o600
        assert stat.S_IMODE(remote_log.stat().st_mode) == 0o600
        assert open_modes
        assert all(m == 0o600 for m in open_modes)
    finally:
        os.umask(old_umask)
        if logger is not None:
            for h in list(logger.handlers):
                logger.removeHandler(h)
                h.close()

    # 3. Symlinked localcolab.log / remote.log are rejected without modifying or chmodding target.
    victim = tmp_path / "victim.txt"
    victim.write_text("UNCHANGED", encoding="utf-8")
    os.chmod(victim, 0o644)

    sym_log_dir = tmp_path / "sym_logs"
    sym_log_dir.mkdir(mode=0o700)
    (sym_log_dir / "localcolab.log").symlink_to(victim)
    with pytest.raises(InvalidInputError, match="symlink"):
        configure_logging(sym_log_dir, logger_name="test.sec.b7.symlog")
    assert victim.read_text(encoding="utf-8") == "UNCHANGED"
    assert stat.S_IMODE(victim.stat().st_mode) == 0o644

    (sym_log_dir / "remote.log").symlink_to(victim)
    with pytest.raises(InvalidInputError, match="symlink"):
        append_remote_logs(
            sym_log_dir / "remote.log",
            [("agent", "should not write", "2026-12-13T00:00:00Z")],
        )
    assert victim.read_text(encoding="utf-8") == "UNCHANGED"
    assert stat.S_IMODE(victim.stat().st_mode) == 0o644

    with pytest.raises(InvalidInputError, match="symlink"):
        read_redacted_logs(sym_log_dir / "localcolab.log")
    with pytest.raises(InvalidInputError, match="symlink"):
        read_combined_redacted_logs(sym_log_dir / "localcolab.log", sym_log_dir / "remote.log")


def test_redaction_blocks_encoded_multiline_and_auth_scheme_variants(tmp_path: Path) -> None:
    dummy_secret = "TEST_SECRET_DO_NOT_USE_12345"
    dummy_hf = "hf_DummySecretToken12345"

    registry = SecretRegistry()
    registry.register(dummy_secret)
    b64_std = base64.b64encode(dummy_secret.encode("utf-8")).decode("ascii")
    b64_url = base64.urlsafe_b64encode(dummy_secret.encode("utf-8")).decode("ascii")
    assert b64_std in registry.encoded_variants()

    # 1. Alternative auth schemes (Basic, Token, ApiKey) without clobbering prose.
    assert redact_secrets("  Token counts:      unavailable") == "  Token counts:      unavailable"
    for scheme in ("Bearer", "Basic", "Token", "ApiKey"):
        out = redact_secrets(f"Authorization: {scheme} secret_cred_999")
        assert "secret_cred_999" not in out
        assert REDACTED in out
        agent_out = _redact_inline(f"Authorization: {scheme} secret_cred_999")
        assert "secret_cred_999" not in agent_out
        assert REDACTED in agent_out

    # 2. Base64, URL-encoded, and JSON-escaped variants of dynamic & pattern secrets.
    url_enc_hf = "hf%5FDummySecretToken12345"
    url_enc_kv = "secret%3Dinline_url_secret_77"
    url_enc_dyn = urllib.parse.quote(dummy_secret, safe="")
    json_escaped = r"{\"api_key\": \"sk-json-escaped-999\"} secret\u003djson_u_secret_88"
    for sample, leaked in (
        (f"b64={b64_std}", b64_std),
        (f"b64url={b64_url}", b64_url),
        (f"q={url_enc_hf}", "DummySecretToken12345"),
        (url_enc_kv, "inline_url_secret_77"),
        (f"dyn={url_enc_dyn}", url_enc_dyn),
        (json_escaped, "sk-json-escaped-999"),
        (json_escaped, "json_u_secret_88"),
    ):
        red = redact_secrets(sample, extra_secrets=registry.values())
        assert leaked not in red
        assert REDACTED in red

    # 3. Agent metrics password= redaction and multi-line remote log redaction.
    assert "my_pass_123" not in _redact_inline("password=my_pass_123")
    assert REDACTED in _redact_inline("password=my_pass_123")

    work_dir = tmp_path / "agent_work"
    work_dir.mkdir(parents=True)
    (work_dir / "agent.stdout.log").write_text(
        f"2026-12-13T00:00:00Z Authorization: Bearer\n{dummy_secret}\n",
        encoding="utf-8",
    )
    agent_entries = read_remote_logs(work_dir, work_dir / "llama-server.log", max_lines=10)
    assert all(dummy_secret not in e.message for e in agent_entries)

    remote_log = tmp_path / "logs" / "remote.log"
    append_remote_logs(
        remote_log,
        [
            (
                "agent\n2026-01-01T00:00:00Z [cli] forged",
                f"Authorization: Bearer\n{dummy_secret}\x1b]0;pwned\x07\x9b31m",
                "2026-12-13T00:00:01Z\r\n",
            )
        ],
        extra_secrets=registry.values(),
    )
    remote_text = remote_log.read_text(encoding="utf-8")
    assert dummy_secret not in remote_text
    assert "\x1b" not in remote_text
    assert "\x9b" not in remote_text
    assert "2026-01-01T00:00:00Z [cli] forged" not in remote_text.splitlines()
    for line in remote_text.splitlines():
        assert line.startswith("2026-12-13T00:00:01Z")

    # 4. CLI logger log-injection sanitization & SessionStore.begin_provisioning redaction.
    cli_log_dir = tmp_path / "cli_logs"
    logger = configure_logging(cli_log_dir, registry=registry, logger_name="test.sec.b7.inject")
    try:
        logger.info("line1\n2026-01-01T00:00:00Z [cli] INFO forged: %s", dummy_hf)
        for h in logger.handlers:
            h.flush()
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()

    cli_lines = read_redacted_logs(cli_log_dir / "localcolab.log", lines=20)
    assert len(cli_lines) == 1
    assert "DummySecretToken12345" not in cli_lines[0]
    assert "\\n2026-01-01T00:00:00Z" in cli_lines[0]

    assert sanitize_control_chars("a\rb\nc\x1b[31mred\x1b[0m\x9b2J\x7f") == "a\\rb\\ncred"
    assert sanitize_terminal_text("a\r\nb\x1b]0;evil\x07\x9b31m\rc\x7f") == "a\nb\\rc"

    store = SessionStore(tmp_path / "state")
    now = datetime.now(UTC)
    rec = SessionRecord(
        session_id="sess-b7",
        colab_session_name="localcolab-b7",
        model_input="org/model",
        created_at=now,
        updated_at=now,
        status=SessionStatus.PROVISIONING,
        last_error=f"Authorization: Basic secret_basic_99 {dummy_hf} password=pw_val_77",
    )
    saved = store.begin_provisioning(rec)
    assert saved.last_error is not None
    assert "secret_basic_99" not in saved.last_error
    assert "DummySecretToken12345" not in saved.last_error
    assert "pw_val_77" not in saved.last_error


def test_lc_m16_ensure_secure_dir_parent_symlink_and_follow_logs_symlink_rejected(
    tmp_path: Path,
) -> None:
    # 1. Symlinked ancestor component is rejected by ensure_secure_dir before creating/chmodding.
    outside = tmp_path / "outside_target"
    outside.mkdir(mode=0o755)
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(outside)
    with pytest.raises(InvalidInputError, match="symlink"):
        ensure_secure_dir(sym_parent / "logs")
    assert not (outside / "logs").exists()
    assert stat.S_IMODE(outside.stat().st_mode) == 0o755

    # 2. follow_redacted_logs rejects symlinked log files.
    secret_target = tmp_path / "secret_target.log"
    secret_target.write_text("2026-12-15T00:00:00Z [cli] leaked line\n", encoding="utf-8")
    cli_log = tmp_path / "cli.log"
    cli_log.symlink_to(secret_target)
    emitted: list[str] = []
    with pytest.raises(InvalidInputError, match="symlink"):
        follow_redacted_logs(cli_log, emit=emitted.append, max_polls=1, poll_interval=0.0)
    assert emitted == []


def test_lc_m18_double_url_json_escapes_and_metrics_opposite_quote_redacted() -> None:
    dummy = "TEST_SECRET_DO_NOT_USE=12345/abc"
    reg = SecretRegistry()
    reg.register(dummy)

    double_url = urllib.parse.quote(urllib.parse.quote(dummy, safe=""), safe="")
    double_url_plus = urllib.parse.quote_plus(urllib.parse.quote_plus(dummy))
    json_slash_eq = dummy.replace("/", r"\/").replace("=", r"\u003d")

    payload = (
        f"u1={double_url} u2={double_url_plus} "
        f'json_escaped="{json_slash_eq}" '
        f"url_hf=hf%255F1234567890abcdef"
    )
    redacted = redact_secrets(payload, extra_secrets=reg.values())
    assert double_url not in redacted
    assert double_url_plus not in redacted
    assert json_slash_eq not in redacted
    assert "hf%255F1234567890abcdef" not in redacted
    assert REDACTED in redacted

    # metrics._redact_inline must not truncate redaction at embedded opposite quotes.
    metrics_line = """password="foo'secret_tail" api_key='bar"other_tail'"""
    redacted_metrics = _redact_inline(metrics_line)
    assert "secret_tail" not in redacted_metrics
    assert "other_tail" not in redacted_metrics
    assert redacted_metrics == f"password=\"{REDACTED}\" api_key='{REDACTED}'"
