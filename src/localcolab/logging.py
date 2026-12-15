"""Secret-redacting structured logging for LocalColab."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import tempfile
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from io import TextIOWrapper
from logging.handlers import RotatingFileHandler
from pathlib import Path

from localcolab.config import ensure_secure_dir
from localcolab.errors import InvalidInputError

REDACTED = "[REDACTED]"
_MIN_DYNAMIC_SECRET_LEN = 4

_ANSI_ESCAPE_RE = re.compile(
    r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"
    r"|\x1b\[[0-?]*[ -/]*[@-~]"
    r"|\x9b[0-?]*[ -/]*[@-~]"
)
_CONTROL_CHAR_RE = re.compile(r"[\r\n\x00-\x1f\x7f\x80-\x9f\u2028\u2029]")
_TERMINAL_CONTROL_CHAR_RE = re.compile(r"[\r\x00-\x08\x0b\x0c\x0e-\x1f\x7f\x80-\x9f\u2028\u2029]")


def _escape_control_match(match: re.Match[str]) -> str:
    ch = match.group(0)
    if ch == "\n":
        return "\\n"
    if ch == "\r":
        return "\\r"
    if ch == "\t":
        return "\\t"
    if ch == "\u2028":
        return "\\u2028"
    if ch == "\u2029":
        return "\\u2029"
    return ""


def sanitize_control_chars(text: str) -> str:
    """Strip ANSI/OSC/C1 escapes and escape/strip `[\\r\\n\\x00-\\x1f\\x7f\\x80-\\x9f]`."""
    cleaned = _ANSI_ESCAPE_RE.sub("", text)
    return _CONTROL_CHAR_RE.sub(_escape_control_match, cleaned)


def sanitize_terminal_text(text: str) -> str:
    """Strip ANSI/OSC/C1 and dangerous control chars while preserving benign `\\n`."""
    cleaned = _ANSI_ESCAPE_RE.sub("", text).replace("\r\n", "\n")
    return _TERMINAL_CONTROL_CHAR_RE.sub(_escape_control_match, cleaned)


# Patterns applied in order so specific formats (Bearer/Basic/Token/ApiKey, SSH pubkeys, tokens)
# are handled cleanly before generic key/value redaction.
_BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)([^\s\"',;]+)")
_AUTH_HEADER_SCHEME_RE = re.compile(
    r"(?i)(\bauthorization\s*[:=]\s*(?:Bearer|Basic|Token|ApiKey)\s+)([^\s\"',;]+)"
)
_COLAB_PROXY_TOKEN_RE = re.compile(r"(?i)(colab-runtime-proxy-token\s*[=:]\s*)([^\s&\"',;]+)")
_SSH_PUBKEY_QUOTED_RE = re.compile(
    r"""(?i)(["']?X-Colab-Ssh-Pubkey["']?\s*[:=]\s*["'])([^"']+)(["'])"""
)
_SSH_PUBKEY_HEADER_RE = re.compile(r"(?i)(X-Colab-Ssh-Pubkey\s*[:=]\s*)([^\r\n]+)")
_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")
_LOCALCOLAB_KEY_RE = re.compile(r"\blc_sk_[A-Za-z0-9_-]{8,}\b")

_SENSITIVE_FIELD_NAMES = r"(?:api[_-]?key|token|secret|password|authorization)"
_KV_QUOTED_RE = re.compile(
    rf"""(?i)(\\?["']?(?:[a-z0-9_-]*[_-])?{_SENSITIVE_FIELD_NAMES}\\?["']?\s*(?:[:=]|\\u003[ad])\s*\\?["'])([^"\\]+)(\\?["'])"""
)
_KV_UNQUOTED_RE = re.compile(
    rf"""(?i)(\b(?:[a-z0-9_-]*[_-])?{_SENSITIVE_FIELD_NAMES}\s*(?:[:=]|\\u003[ad])\s*)(?!(?:Bearer|Basic|Token|ApiKey)\s+)([^\s&"',;}}\]\\]+)"""
)
_URL_HF_TOKEN_RE = re.compile(r"(?i)\bhf(?:_|%5f|%255f|\\u005f)[A-Za-z0-9]{10,}\b")
_URL_LOCALCOLAB_KEY_RE = re.compile(
    r"(?i)\blc(?:_|%5f|%255f|\\u005f)sk(?:_|%5f|%255f|\\u005f)[A-Za-z0-9_-]{8,}\b"
)
_URL_AUTH_SCHEME_RE = re.compile(
    r"(?i)\b((?:Bearer|Basic|Token|ApiKey)(?:%20|%2520|\+)+)([^\s&\"',;]+)"
)
_URL_PROXY_TOKEN_RE = re.compile(
    r"(?i)(colab-runtime-proxy-token(?:%3a|%3d|%253a|%253d))([^\s&\"',;]+)"
)
_URL_KV_RE = re.compile(
    rf"(?i)((?:[a-z0-9_-]*[_-])?{_SENSITIVE_FIELD_NAMES}(?:%3a|%3d|%253a|%253d))([^\s&\"',;}}\]]+)"
)


def _expand_secret_variants(secret: str) -> set[str]:
    """Return raw, Base64, URL-encoded, and JSON-escaped variants of `secret`."""
    variants: set[str] = {secret}
    raw_bytes = secret.encode("utf-8")
    for encoded in (
        base64.b64encode(raw_bytes).decode("ascii"),
        base64.urlsafe_b64encode(raw_bytes).decode("ascii"),
    ):
        variants.add(encoded)
        unpadded = encoded.rstrip("=")
        if len(unpadded) >= _MIN_DYNAMIC_SECRET_LEN:
            variants.add(unpadded)
    quoted = urllib.parse.quote(secret, safe="")
    quoted_plus = urllib.parse.quote_plus(secret)
    variants.add(quoted)
    variants.add(quoted_plus)
    variants.add(urllib.parse.quote(quoted, safe=""))
    variants.add(urllib.parse.quote_plus(quoted_plus))
    json_escaped = json.dumps(secret)[1:-1]
    variants.add(json_escaped)
    variants.add(json_escaped.replace("/", r"\/"))
    variants.add(json_escaped.replace("=", r"\u003d"))
    variants.add(json_escaped.replace("/", r"\/").replace("=", r"\u003d"))
    return {
        v
        for v in variants
        if v and len(v) >= _MIN_DYNAMIC_SECRET_LEN and len(v.strip()) >= _MIN_DYNAMIC_SECRET_LEN
    }


class SecretRegistry:
    """Thread-safe registry of dynamic runtime secret values to redact from logs."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._secrets: set[str] = set()
        self._encoded_variants: set[str] = set()

    def register(self, secret: str | None) -> None:
        """Register a secret string and its encoded forms; ignores None, empty, or short (<4)."""
        if (
            not secret
            or len(secret) < _MIN_DYNAMIC_SECRET_LEN
            or len(secret.strip()) < _MIN_DYNAMIC_SECRET_LEN
        ):
            return
        variants = _expand_secret_variants(secret)
        with self._lock:
            self._secrets.add(secret)
            self._encoded_variants.update(variants)

    def values(self) -> tuple[str, ...]:
        """Return registered raw secrets sorted longest-first for safe replacement."""
        with self._lock:
            return tuple(sorted(self._secrets, key=len, reverse=True))

    def encoded_variants(self) -> tuple[str, ...]:
        """Return registered secrets plus Base64/URL/JSON-escaped variants, longest-first."""
        with self._lock:
            return tuple(sorted(self._encoded_variants, key=len, reverse=True))

    def clear(self) -> None:
        """Remove all registered secrets and encoded variants."""
        with self._lock:
            self._secrets.clear()
            self._encoded_variants.clear()


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Redact known token formats, encoded variants, sensitive fields, and dynamic secrets."""
    result = text

    expanded_values: set[str] = set()
    for secret in extra_secrets:
        if (
            secret
            and len(secret) >= _MIN_DYNAMIC_SECRET_LEN
            and len(secret.strip()) >= _MIN_DYNAMIC_SECRET_LEN
        ):
            expanded_values.update(_expand_secret_variants(secret))
    for secret in sorted(expanded_values, key=len, reverse=True):
        result = result.replace(secret, REDACTED)

    result = _AUTH_HEADER_SCHEME_RE.sub(rf"\1{REDACTED}", result)
    result = _BEARER_RE.sub(rf"\1{REDACTED}", result)
    result = _COLAB_PROXY_TOKEN_RE.sub(rf"\1{REDACTED}", result)
    result = _SSH_PUBKEY_QUOTED_RE.sub(rf"\1{REDACTED}\3", result)
    result = _SSH_PUBKEY_HEADER_RE.sub(rf"\1{REDACTED}", result)
    result = _HF_TOKEN_RE.sub(REDACTED, result)
    result = _LOCALCOLAB_KEY_RE.sub(REDACTED, result)
    result = _URL_HF_TOKEN_RE.sub(REDACTED, result)
    result = _URL_LOCALCOLAB_KEY_RE.sub(REDACTED, result)
    result = _URL_AUTH_SCHEME_RE.sub(rf"\1{REDACTED}", result)
    result = _URL_PROXY_TOKEN_RE.sub(rf"\1{REDACTED}", result)
    result = _KV_QUOTED_RE.sub(rf"\1{REDACTED}\3", result)
    result = _KV_UNQUOTED_RE.sub(rf"\1{REDACTED}", result)
    result = _URL_KV_RE.sub(rf"\1{REDACTED}", result)
    return result


class SecretRedactingFilter(logging.Filter):
    """Logging filter that redacts secrets from messages, args, and exceptions."""

    def __init__(self, registry: SecretRegistry | None = None) -> None:
        super().__init__()
        self._registry = registry
        self._exc_formatter = logging.Formatter()

    def filter(self, record: logging.LogRecord) -> bool:
        secrets = self._registry.values() if self._registry is not None else ()

        raw_source = str(getattr(record, "source", "cli"))
        record.source = sanitize_control_chars(raw_source) or "cli"

        if record.args:
            try:
                rendered = record.getMessage()
            except Exception:
                rendered = f"{record.msg} {record.args}"
            record.msg = sanitize_control_chars(redact_secrets(rendered, extra_secrets=secrets))
            record.args = ()
        else:
            record.msg = sanitize_control_chars(
                redact_secrets(str(record.msg), extra_secrets=secrets)
            )

        if record.exc_text:
            record.exc_text = sanitize_control_chars(
                redact_secrets(record.exc_text, extra_secrets=secrets)
            )
        elif record.exc_info and record.exc_info != (None, None, None):
            formatted_exc = self._exc_formatter.formatException(record.exc_info)
            record.exc_text = sanitize_control_chars(
                redact_secrets(formatted_exc, extra_secrets=secrets)
            )

        if record.stack_info:
            record.stack_info = sanitize_control_chars(
                redact_secrets(record.stack_info, extra_secrets=secrets)
            )

        return True


class _UtcIsoFormatter(logging.Formatter):
    """Formatter emitting UTC ISO-8601 timestamps and a `[source]` tag."""

    def __init__(self) -> None:
        super().__init__(
            fmt="%(asctime)s [%(source)s] %(levelname)s %(name)s: %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%SZ",
        )
        self.converter = time.gmtime

    def format(self, record: logging.LogRecord) -> str:
        raw_source = str(getattr(record, "source", "cli"))
        record.source = sanitize_control_chars(raw_source) or "cli"
        return super().format(record)


def _open_secure_log_append(path: Path, *, encoding: str = "utf-8") -> TextIOWrapper:
    """Open a log file atomically with `0o600` mode, rejecting symlinks."""
    if path.is_symlink():
        raise InvalidInputError(
            summary=f"Refusing symlinked log file: {path}.",
            suggested_fix="Remove the symlink and retry.",
        )
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags, 0o600)
    except OSError as exc:
        raise InvalidInputError(
            summary=f"Refusing to open unsafe log file '{path}': {exc}",
            cause=str(exc),
            suggested_fix="Remove any symlink or inspect permissions on the log file.",
        ) from exc
    try:
        os.fchmod(fd, 0o600)
        return os.fdopen(fd, "a", encoding=encoding)
    except Exception:
        os.close(fd)
        raise


class _SecureRotatingFileHandler(RotatingFileHandler):
    """RotatingFileHandler that creates log files atomically with `0o600` and rejects symlinks."""

    def _open(self) -> TextIOWrapper:
        return _open_secure_log_append(
            Path(self.baseFilename),
            encoding=self.encoding or "utf-8",
        )


def configure_logging(
    log_dir: Path,
    *,
    verbose: bool = False,
    registry: SecretRegistry | None = None,
    logger_name: str = "localcolab",
) -> logging.Logger:
    """Configure a secure rotating file logger with secret redaction."""
    ensure_secure_dir(log_dir)
    log_file = log_dir / "localcolab.log"
    if log_file.is_symlink():
        raise InvalidInputError(
            summary=f"Refusing symlinked log file: {log_file}.",
            suggested_fix="Remove the symlink and retry.",
        )

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.propagate = False

    for existing_handler in list(logger.handlers):
        logger.removeHandler(existing_handler)
        existing_handler.close()

    handler = _SecureRotatingFileHandler(
        log_file,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    handler.setFormatter(_UtcIsoFormatter())
    handler.addFilter(SecretRedactingFilter(registry=registry))

    logger.addHandler(handler)
    return logger


def read_redacted_logs(
    log_file: Path,
    *,
    lines: int = 100,
    extra_secrets: Iterable[str] = (),
) -> list[str]:
    """Read up to the last `lines` log lines, applying secret redaction as defense-in-depth."""
    if log_file.is_symlink():
        raise InvalidInputError(
            summary=f"Refusing symlinked log file: {log_file}.",
            suggested_fix="Remove the symlink and retry.",
        )
    if lines <= 0 or not log_file.exists():
        return []

    raw_text = log_file.read_text(encoding="utf-8", errors="replace")
    redacted_text = redact_secrets(raw_text, extra_secrets=extra_secrets)
    all_lines = redacted_text.splitlines()
    selected = all_lines[-lines:]
    return [redact_secrets(line, extra_secrets=extra_secrets) for line in selected]


_REMOTE_LOG_LOCK = threading.RLock()
_LOG_PREFIX_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2}))(?:\s+\[([^\]]+)\])?"
)
_SOURCE_ONLY_RE = re.compile(r"^\[([^\]]+)\]\s*")
_EPOCH_MIN_UTC = datetime.min.replace(tzinfo=UTC)


def _trim_lines_to_max_bytes(lines: Sequence[str], max_bytes: int) -> list[str]:
    """Keep the newest suffix of `lines` whose UTF-8 byte length does not exceed `max_bytes`."""
    if max_bytes <= 0:
        return list(lines)

    kept_reversed: list[str] = []
    total_bytes = 0
    for line in reversed(lines):
        encoded_len = len(line.encode("utf-8"))
        if total_bytes + encoded_len <= max_bytes:
            kept_reversed.append(line)
            total_bytes += encoded_len
            continue
        if not kept_reversed:
            # Single line exceeds `max_bytes`; truncate bytes safely preserving trailing newline.
            suffix_budget = max(0, max_bytes - 1)
            raw_line = line.rstrip("\n").encode("utf-8")
            trimmed = (
                raw_line[-suffix_budget:].decode("utf-8", errors="ignore") if suffix_budget else ""
            )
            if max_bytes >= 1:
                kept_reversed.append(f"{trimmed}\n")
        break
    kept_reversed.reverse()
    return kept_reversed


def append_remote_logs(
    remote_log_file: Path,
    entries: Sequence[tuple[str, str, str | None]],
    *,
    extra_secrets: Iterable[str] = (),
    max_bytes: int = 5 * 1024 * 1024,
) -> None:
    """Append redacted `[source]`-tagged remote log entries with `0o600` and bounded size."""
    if not entries:
        return

    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    formatted_lines: list[str] = []
    for source, message, timestamp in entries:
        clean_source = sanitize_control_chars(source.strip().strip("[]")) or "remote"
        ts = sanitize_control_chars((timestamp or "").strip()) or now_iso
        redacted_message = redact_secrets(message, extra_secrets=extra_secrets)
        sublines = redacted_message.splitlines() or [""]
        for subline in sublines:
            safe_msg = sanitize_control_chars(subline)
            formatted_lines.append(f"{ts} [{clean_source}] {safe_msg}\n")

    new_payload = "".join(formatted_lines)
    new_bytes = new_payload.encode("utf-8")

    with _REMOTE_LOG_LOCK:
        ensure_secure_dir(remote_log_file.parent)
        if remote_log_file.is_symlink():
            raise InvalidInputError(
                summary=f"Refusing symlinked remote log file: {remote_log_file}.",
                suggested_fix="Remove the symlink and retry.",
            )
        existing_size = remote_log_file.stat().st_size if remote_log_file.exists() else 0

        if max_bytes > 0 and (existing_size + len(new_bytes)) > max_bytes:
            existing_lines: list[str] = []
            if remote_log_file.exists():
                existing_lines = remote_log_file.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines(keepends=True)
            bounded_lines = _trim_lines_to_max_bytes(
                [*existing_lines, *formatted_lines],
                max_bytes,
            )
            bounded_payload = "".join(bounded_lines)
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=remote_log_file.parent,
                    prefix=f".{remote_log_file.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as tmp:
                    tmp_path = Path(tmp.name)
                    tmp.write(bounded_payload)
                    tmp.flush()
                    os.fsync(tmp.fileno())
                os.chmod(tmp_path, 0o600)
                os.replace(tmp_path, remote_log_file)
                tmp_path = None
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
            return

        with _open_secure_log_append(remote_log_file, encoding="utf-8") as fh:
            fh.write(new_payload)


def _parse_log_line_meta(
    line: str,
    *,
    last_ts: datetime,
    last_source: str,
) -> tuple[datetime, str]:
    """Extract ISO timestamp and `[source]` tag, inheriting context on continuation lines."""
    match = _LOG_PREFIX_RE.match(line)
    if match:
        ts_raw, source_raw = match.group(1), match.group(2)
        try:
            parsed_dt = datetime.fromisoformat(ts_raw)
            if parsed_dt.tzinfo is None:
                parsed_dt = parsed_dt.replace(tzinfo=UTC)
        except ValueError:
            parsed_dt = last_ts
        source = source_raw.strip().lower() if source_raw else last_source
        return parsed_dt, source

    source_only = _SOURCE_ONLY_RE.match(line)
    if source_only:
        return last_ts, source_only.group(1).strip().lower()

    return last_ts, last_source


def _normalize_source_filter(source_filter: str | None) -> str | None:
    if source_filter is None:
        return None
    normalized = source_filter.strip().strip("[]").lower()
    return normalized or None


def _matches_source_filter(
    line_source: str,
    *,
    is_remote: bool,
    target_filter: str | None,
) -> bool:
    if target_filter is None:
        return True
    if line_source.lower() == target_filter:
        return True
    return target_filter == "remote" and is_remote


def read_combined_redacted_logs(
    cli_log_file: Path,
    remote_log_file: Path | None = None,
    *,
    lines: int = 100,
    source_filter: str | None = None,
    extra_secrets: Iterable[str] = (),
) -> list[str]:
    """Merge local and remote logs chronologically, filter by source, and redact secrets."""
    if lines <= 0:
        return []

    target_filter = _normalize_source_filter(source_filter)
    entries: list[tuple[datetime, int, int, str]] = []

    sources: list[tuple[Path, str, bool, int]] = [(cli_log_file, "cli", False, 0)]
    if remote_log_file is not None:
        sources.append((remote_log_file, "remote", True, 1))

    for file_path, default_source, is_remote, file_order in sources:
        if file_path.is_symlink():
            raise InvalidInputError(
                summary=f"Refusing symlinked log file: {file_path}.",
                suggested_fix="Remove the symlink and retry.",
            )
        if not file_path.exists():
            continue
        raw_text = file_path.read_text(encoding="utf-8", errors="replace")
        redacted_text = redact_secrets(raw_text, extra_secrets=extra_secrets)
        last_ts = _EPOCH_MIN_UTC
        last_source = default_source
        for idx, line in enumerate(redacted_text.splitlines()):
            parsed_dt, line_source = _parse_log_line_meta(
                line,
                last_ts=last_ts,
                last_source=last_source,
            )
            last_ts = parsed_dt
            last_source = line_source
            if _matches_source_filter(
                line_source,
                is_remote=is_remote,
                target_filter=target_filter,
            ):
                entries.append((parsed_dt, file_order, idx, line))

    entries.sort(key=lambda item: (item[0], item[1], item[2]))
    selected = entries[-lines:]
    return [redact_secrets(item[3], extra_secrets=extra_secrets) for item in selected]


@dataclass
class _TailCursor:
    path: Path
    default_source: str
    is_remote: bool
    file_order: int
    offset: int = 0
    inode: int | None = None
    partial: str = ""
    last_ts: datetime = _EPOCH_MIN_UTC
    last_source: str = ""

    def __post_init__(self) -> None:
        if not self.last_source:
            self.last_source = self.default_source
        if self.path.is_symlink():
            raise InvalidInputError(
                summary=f"Refusing symlinked log file: {self.path}.",
                suggested_fix="Remove the symlink and retry.",
            )
        if self.path.exists():
            st = self.path.stat()
            self.offset = st.st_size
            self.inode = st.st_ino


def follow_redacted_logs(
    cli_log_file: Path,
    remote_log_file: Path | None = None,
    *,
    emit: Callable[[str], None],
    source_filter: str | None = None,
    extra_secrets: Iterable[str] = (),
    poll_interval: float = 0.25,
    stop_event: threading.Event | None = None,
    max_polls: int | None = None,
) -> None:
    """Tail new lines appended to local or remote logs, redacting every emitted line."""
    if max_polls is not None and max_polls <= 0:
        return

    target_filter = _normalize_source_filter(source_filter)
    cursors = [_TailCursor(path=cli_log_file, default_source="cli", is_remote=False, file_order=0)]
    if remote_log_file is not None:
        cursors.append(
            _TailCursor(path=remote_log_file, default_source="remote", is_remote=True, file_order=1)
        )

    polls = 0
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                return

            batch: list[tuple[datetime, int, int, str]] = []
            for cursor in cursors:
                if cursor.path.is_symlink():
                    raise InvalidInputError(
                        summary=f"Refusing symlinked log file: {cursor.path}.",
                        suggested_fix="Remove the symlink and retry.",
                    )
                if not cursor.path.exists():
                    cursor.offset = 0
                    cursor.inode = None
                    cursor.partial = ""
                    continue
                st = cursor.path.stat()
                if cursor.inode is not None and st.st_ino != cursor.inode:
                    cursor.offset = 0
                    cursor.partial = ""
                elif st.st_size < cursor.offset:
                    cursor.offset = 0
                    cursor.partial = ""
                cursor.inode = st.st_ino

                if st.st_size <= cursor.offset:
                    continue

                flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                fd = os.open(cursor.path, flags)
                with os.fdopen(fd, "rb") as fh:
                    fh.seek(cursor.offset)
                    chunk = fh.read()
                cursor.offset += len(chunk)
                text = cursor.partial + chunk.decode("utf-8", errors="replace")
                if not text:
                    continue
                if text.endswith("\n"):
                    redacted_chunk = redact_secrets(text, extra_secrets=extra_secrets)
                    raw_lines = redacted_chunk.splitlines()
                    cursor.partial = ""
                else:
                    split_lines = text.splitlines()
                    cursor.partial = split_lines.pop() if split_lines else ""
                    if split_lines:
                        redacted_chunk = redact_secrets(
                            "\n".join(split_lines),
                            extra_secrets=extra_secrets,
                        )
                        raw_lines = redacted_chunk.splitlines()
                    else:
                        raw_lines = []

                for idx, raw_line in enumerate(raw_lines):
                    line = raw_line.rstrip("\r")
                    parsed_dt, line_source = _parse_log_line_meta(
                        line,
                        last_ts=cursor.last_ts,
                        last_source=cursor.last_source,
                    )
                    cursor.last_ts = parsed_dt
                    cursor.last_source = line_source
                    if _matches_source_filter(
                        line_source,
                        is_remote=cursor.is_remote,
                        target_filter=target_filter,
                    ):
                        batch.append((parsed_dt, cursor.file_order, idx, line))

            if batch:
                batch.sort(key=lambda item: (item[0], item[1], item[2]))
                for _, _, _, line in batch:
                    emit(redact_secrets(line, extra_secrets=extra_secrets))

            polls += 1
            if max_polls is not None and polls >= max_polls:
                return

            sleep_for = max(0.0, poll_interval)
            if stop_event is not None:
                if stop_event.wait(timeout=sleep_for):
                    return
            else:
                time.sleep(sleep_for)
    except KeyboardInterrupt:
        return
