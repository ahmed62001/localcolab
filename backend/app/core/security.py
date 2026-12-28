from __future__ import annotations

import re
import secrets
from urllib.parse import urlsplit

_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
_FILE_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+@() -]{0,180}$")
_ALLOWED_GOOGLE_AUTH_HOSTS = frozenset({"accounts.google.com"})
_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(authorization\s*:\s*bearer\s+)[^\s\"']+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(\"?(?:access[_ -]?token|refresh[_ -]?token|id[_ -]?token|api[_ -]?key|client[_ -]?secret|password|secret)\"?\s*[=:]\s*\"?)[^\s,;\"'&}]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)([?&](?:code|token|access_token|refresh_token|id_token|client_secret|state)=)[^&\s\"']+"), r"\1[REDACTED]"),
    (re.compile(r"ya29\.[A-Za-z0-9._-]+"), "[REDACTED_TOKEN]"),
    (re.compile(r"1//[A-Za-z0-9._-]+"), "[REDACTED_TOKEN]"),
    (re.compile(r"GOCSPX-[A-Za-z0-9._-]+"), "[REDACTED_SECRET]"),
    (re.compile(r"AIza[0-9A-Za-z_-]{16,}"), "[REDACTED_KEY]"),
    (re.compile(r"hf_[A-Za-z0-9]{10,}"), "[REDACTED_TOKEN]"),
    (re.compile(r"lc-[A-Za-z0-9_-]{16,}"), "[REDACTED_KEY]"),
    (re.compile(r"(?i)data:image/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=\s]+"), "[REDACTED_IMAGE_DATA]"),
)


class ValidationError(ValueError):
    pass


def validate_repo_id(repo_id: str) -> str:
    value = (repo_id or "").strip()
    if len(value) > 194 or not _REPO_RE.fullmatch(value) or ".." in value:
        raise ValidationError("Enter a valid Hugging Face repo ID in the form owner/model.")
    return value


def validate_gguf_file(filename: str) -> str:
    value = (filename or "").strip()
    if value == "__auto__":
        return value
    if not value or len(value) > 512 or value.startswith(("/", "\\")) or "\\" in value:
        raise ValidationError("Choose a relative GGUF file path from the repository.")
    parts = value.split("/")
    if any(not p or p in {".", ".."} or not _FILE_PART_RE.fullmatch(p) for p in parts):
        raise ValidationError("The selected GGUF filename contains invalid path characters.")
    if not value.lower().endswith(".gguf"):
        raise ValidationError("Only GGUF model files are supported in v1.")
    return value


def validate_google_auth_url(raw_url: str) -> str | None:
    candidate = (raw_url or "").strip().rstrip(".,)")
    if not candidate or len(candidate) > 4096 or any(ord(ch) < 32 or ch.isspace() for ch in candidate):
        return None
    try:
        parsed = urlsplit(candidate)
    except ValueError:
        return None
    if parsed.scheme.lower() != "https":
        return None
    if (parsed.hostname or "").lower() not in _ALLOWED_GOOGLE_AUTH_HOSTS:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if parsed.port not in (None, 443):
        return None
    return candidate


def validate_host_header(raw_host: str) -> tuple[str, str] | None:
    """Validate an HTTP Host header and return (normalized_hostname, normalized_host_port)."""
    value = (raw_host or "").strip()
    if not value or len(value) > 255:
        return None
    if any(ch in value for ch in "@/\\?#") or any(ord(ch) <= 32 or ord(ch) == 127 for ch in value):
        return None
    try:
        parsed = urlsplit("//" + value)
        port = parsed.port
    except ValueError:
        return None
    if (
        parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
        or not parsed.hostname
    ):
        return None
    hostname = parsed.hostname.lower()
    if ":" in hostname:
        netloc = f"[{hostname}]"
    else:
        netloc = hostname
    if port is not None:
        if not (1 <= port <= 65535):
            return None
        netloc = f"{netloc}:{port}"
    return hostname, netloc


def new_api_key() -> str:
    return "lc-" + secrets.token_urlsafe(36)


def verify_api_key(expected: str, provided: str | None) -> bool:
    if not expected or not provided:
        return False
    return secrets.compare_digest(expected.encode("utf-8"), provided.encode("utf-8"))


def redact(text: str) -> str:
    """Best-effort redaction before CLI/SSH output is persisted or broadcast."""
    if not text:
        return ""
    for pattern, replacement in _REDACTION_PATTERNS:
        text = pattern.sub(replacement, text)
    return text
