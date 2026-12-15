"""Hugging Face input parsing, GGUF discovery, and download manifest generation."""

from __future__ import annotations

import ipaddress
import json
import logging
import math
import os
import posixpath
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, NoReturn, Protocol

from localcolab import __version__
from localcolab.errors import (
    ErrorCategory,
    GatedModelAccessError,
    IncompleteSplitGgufError,
    InvalidInputError,
    InvalidModelUrlError,
    LocalColabError,
    NoGgufFilesError,
)
from localcolab.protocol import (
    DownloadFileSpec,
    GgufFileEntry,
    GgufQuantVariant,
    HfInputKind,
    HfModelDescriptor,
    MmprojFileEntry,
    ModelArchitectureMetadata,
    ModelDownloadManifest,
    ParsedHfInput,
)

_HF_ALLOWED_HOSTS = frozenset({"huggingface.co", "www.huggingface.co", "hf.co"})
_HF_RESERVED_TOP_LEVEL = frozenset(
    {
        "api",
        "datasets",
        "docs",
        "join",
        "login",
        "organizations",
        "settings",
        "spaces",
    }
)
_HF_URL_ACTIONS = frozenset({"tree", "blob", "resolve", "raw"})
_HF_ID_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_](?:[A-Za-z0-9._-]*[A-Za-z0-9_-])?$")
_SPLIT_GGUF_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$",
    re.IGNORECASE,
)
_QUANT_TOKEN_RE = re.compile(
    r"(?:^|[._-])("
    r"IQ[1-4]_(?:XXS|XS|NL|[SM])"
    r"|TQ[12]_0"
    r"|MXFP4(?:_MOE)?"
    r"|Q4_0_(?:4_4|4_8|8_8)"
    r"|Q[2-8]_(?:K_(?:XXS|XS|XL|S|M|L)|K|[01])"
    r"|BF16|F16|F32"
    r")(?=$|[._-])",
    re.IGNORECASE,
)
_MMPROJ_PRECISION_RE = re.compile(
    r"(?:^|[._-])(bf16|f16|f32|q8_0|q6_k|q5_k_m|q4_k_m|q4_0)(?=$|[._-])",
    re.IGNORECASE,
)
_MMPROJ_PRECISION_RANK: dict[str, int] = {
    "f16": 0,
    "bf16": 1,
    "q8_0": 2,
    "f32": 3,
    "q6_k": 4,
    "q5_k_m": 5,
    "q4_k_m": 6,
    "q4_0": 7,
}
_TOOL_USE_MARKERS = ("tools", "tool_call", "tool_calls")


_MAX_GGUF_SIZE_BYTES = 10 * 1024 * 1024 * 1024 * 1024
_LOGGER = logging.getLogger(__name__)


def _is_stdlib_urlopen() -> bool:
    fn = urllib.request.urlopen
    return (
        getattr(fn, "__module__", None) == "urllib.request"
        and getattr(fn, "__qualname__", None) == "urlopen"
    )


def _reject_non_finite_json(value: str) -> NoReturn:
    raise ValueError(f"Non-finite JSON constant {value!r} is forbidden.")


def _is_loopback_host(host: str) -> bool:
    normalized = host.strip().lower().strip("[]")
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _origin_tuple(parsed: urllib.parse.SplitResult) -> tuple[str, str, int]:
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    return (scheme, host, port)


class _SafeHfRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTPS->HTTP downgrades / userinfo and strip Authorization cross-origin."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        old_parsed = urllib.parse.urlsplit(req.full_url)
        new_parsed = urllib.parse.urlsplit(newurl)
        old_scheme = old_parsed.scheme.lower()
        new_scheme = new_parsed.scheme.lower()
        new_host = (new_parsed.hostname or "").lower()

        if new_scheme not in {"https", "http"} or not new_parsed.netloc or not new_host:
            raise urllib.error.URLError(
                f"Blocked redirect to unsupported URL scheme {new_scheme!r}."
            )
        if (
            "@" in new_parsed.netloc
            or new_parsed.username is not None
            or new_parsed.password is not None
        ):
            raise urllib.error.URLError("Blocked redirect containing URL userinfo.")
        if old_scheme == "https" and new_scheme != "https":
            raise urllib.error.URLError(
                f"Blocked HTTPS-to-{new_scheme.upper()} redirect downgrade."
            )
        if new_scheme != "https" and not _is_loopback_host(new_host):
            raise urllib.error.URLError(
                f"Blocked cleartext {new_scheme}:// redirect to non-loopback host {new_host!r}."
            )

        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None

        if _origin_tuple(old_parsed) != _origin_tuple(new_parsed):
            for hdr_dict in (new_req.headers, new_req.unredirected_hdrs):
                for key in [k for k in hdr_dict if k.lower() == "authorization"]:
                    hdr_dict.pop(key, None)
        return new_req


def _open_hf_request(req: urllib.request.Request, *, timeout: float) -> Any:
    if not _is_stdlib_urlopen():
        return urllib.request.urlopen(req, timeout=timeout)
    opener = urllib.request.build_opener(_SafeHfRedirectHandler())
    return opener.open(req, timeout=timeout)


class HfHttpClient(Protocol):
    """Protocol for JSON HTTP GET calls against Hugging Face endpoints."""

    def get_json(self, url: str, *, token: str | None = None) -> tuple[int, Any, dict[str, str]]:
        """Fetch JSON from `url`, returning `(status_code, payload, headers)`."""
        ...


class UrllibHfHttpClient:
    """Stdlib `urllib.request` implementation of `HfHttpClient`."""

    def __init__(
        self,
        *,
        timeout: float = 30.0,
        user_agent: str | None = None,
    ) -> None:
        self._timeout = timeout
        self._user_agent = user_agent or f"localcolab/{__version__}"

    def get_json(self, url: str, *, token: str | None = None) -> tuple[int, Any, dict[str, str]]:
        """Fetch JSON from `url` using `Authorization: Bearer` only when `token` is provided."""
        parsed = urllib.parse.urlsplit(url)
        scheme = parsed.scheme.lower()
        host = (parsed.hostname or "").lower()
        if scheme not in {"https", "http"} or not parsed.netloc or not host:
            raise InvalidModelUrlError(
                summary="Unsupported Hugging Face API URL.",
                cause=f"Invalid URL scheme or host: {parsed.scheme!r}",
            )
        if "@" in parsed.netloc or parsed.username is not None or parsed.password is not None:
            raise InvalidModelUrlError(
                summary="Hugging Face API URL must not include credentials.",
                cause="Userinfo in URLs is forbidden.",
            )
        if scheme != "https" and not _is_loopback_host(host):
            raise InvalidModelUrlError(
                summary="Unsupported Hugging Face API URL.",
                cause="Only HTTPS Hugging Face API URLs are supported for non-loopback hosts.",
            )

        headers: dict[str, str] = {
            "Accept": "application/json",
            "User-Agent": self._user_agent,
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"

        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with _open_hf_request(req, timeout=self._timeout) as resp:
                status = int(getattr(resp, "status", 200))
                raw_body = resp.read()
                resp_headers = {str(k).lower(): str(v) for k, v in resp.headers.items()}
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            raw_body = exc.read() if exc.fp is not None else b""
            resp_headers = {str(k).lower(): str(v) for k, v in exc.headers.items()}
            return status, _try_parse_json(raw_body), resp_headers
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LocalColabError(
                category=ErrorCategory.NETWORK_ERROR,
                summary="Failed to reach Hugging Face.",
                cause=str(exc.reason) if isinstance(exc, urllib.error.URLError) else str(exc),
                suggested_fix="Check your internet connection and retry.",
                runtime_may_be_active=False,
            ) from exc

        try:
            payload = (
                json.loads(raw_body.decode("utf-8"), parse_constant=_reject_non_finite_json)
                if raw_body
                else None
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise LocalColabError(
                category=ErrorCategory.NETWORK_ERROR,
                summary="Hugging Face returned malformed JSON.",
                cause=str(exc),
                suggested_fix="Retry the request; if the problem persists, verify the model URL.",
                runtime_may_be_active=False,
            ) from exc
        return status, payload, resp_headers


def _try_parse_json(raw_body: bytes) -> Any:
    if not raw_body:
        return None
    try:
        return json.loads(raw_body.decode("utf-8"), parse_constant=_reject_non_finite_json)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None


def _validate_safe_segment(segment: str, *, label: str) -> None:
    if not segment:
        raise InvalidModelUrlError(
            summary=f"Invalid Hugging Face {label}: empty path segment.",
            cause=f"Empty {label} segment is not allowed.",
        )
    if (
        segment in {".", ".."}
        or ".." in segment
        or "\\" in segment
        or "\x00" in segment
        or any(
            ord(ch) < 32 or ord(ch) == 0x7F or 0x80 <= ord(ch) <= 0x9F or ch in {"\u2028", "\u2029"}
            for ch in segment
        )
    ):
        raise InvalidModelUrlError(
            summary=f"Invalid Hugging Face {label}: unsafe path segment.",
            cause=f"Rejected unsafe segment {segment!r} in {label}.",
        )


def _validate_repo_part(part: str, *, role: str) -> None:
    _validate_safe_segment(part, label=role)
    if not _HF_ID_SEGMENT_RE.fullmatch(part):
        raise InvalidModelUrlError(
            summary=f"Invalid Hugging Face repository {role} '{part}'.",
            cause=f"Repository {role} contains unsupported characters.",
        )


def _validate_revision(revision: str) -> None:
    if not revision or revision.startswith("/") or revision.endswith("/"):
        raise InvalidModelUrlError(
            summary="Invalid Hugging Face revision.",
            cause=f"Malformed revision {revision!r}.",
        )
    for part in revision.split("/"):
        _validate_safe_segment(part, label="revision")


def parse_hf_input(raw_input: str) -> ParsedHfInput:
    """Parse a Hugging Face repo ID, repo URL, tree/subfolder URL, or direct GGUF URL."""
    if not isinstance(raw_input, str):
        raise InvalidModelUrlError(
            summary="Hugging Face model input must be a string.",
            cause=f"Received {type(raw_input).__name__}.",
        )

    cleaned = raw_input.strip()
    if not cleaned:
        raise InvalidModelUrlError(
            summary="Hugging Face model input cannot be empty.",
            cause="Empty model reference provided.",
        )
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise InvalidModelUrlError(
            summary="Hugging Face model input contains invalid whitespace or control characters.",
            cause="Whitespace or control characters are not allowed inside model references.",
        )

    split = urllib.parse.urlsplit(cleaned)
    if not split.scheme:
        if cleaned.startswith("//"):
            raise InvalidModelUrlError(
                summary="Unsupported Hugging Face URL format.",
                cause="Protocol-relative URLs are not supported.",
            )
        first_part = cleaned.split("/", 1)[0].lower()
        if first_part in _HF_ALLOWED_HOSTS:
            split = urllib.parse.urlsplit(f"https://{cleaned}")
        else:
            return _parse_repo_id_input(raw_input, cleaned)

    return _parse_url_input(raw_input, split)


def _parse_repo_id_input(raw_input: str, cleaned: str) -> ParsedHfInput:
    if cleaned.startswith("/") or cleaned.endswith("/"):
        raise InvalidModelUrlError(
            summary=f"Invalid Hugging Face repository ID '{cleaned}'.",
            cause="Repository ID must be in `owner/repo` format without leading/trailing slashes.",
        )

    revision = "main"
    repo_part = cleaned
    if "@" in cleaned:
        repo_part, rev_part = cleaned.split("@", 1)
        if not rev_part or "@" in rev_part:
            raise InvalidModelUrlError(
                summary=f"Invalid Hugging Face repository reference '{cleaned}'.",
                cause="Malformed `@revision` suffix.",
            )
        revision = urllib.parse.unquote(rev_part)
        _validate_revision(revision)

    parts = repo_part.split("/")
    if len(parts) != 2:
        raise InvalidModelUrlError(
            summary=f"Invalid Hugging Face model reference '{cleaned}'.",
            cause="Expected `owner/repo` or a valid `https://huggingface.co/...` URL.",
        )

    owner, repo = (urllib.parse.unquote(p) for p in parts)
    _validate_safe_segment(parts[0], label="owner")
    _validate_safe_segment(parts[1], label="repository")
    _validate_repo_part(owner, role="owner")
    _validate_repo_part(repo, role="repository")
    if owner.lower() in _HF_RESERVED_TOP_LEVEL:
        raise InvalidModelUrlError(
            summary=f"Unsupported Hugging Face namespace '{owner}/{repo}'.",
            cause="Only Hugging Face model repositories are supported.",
        )

    return ParsedHfInput(
        raw_input=raw_input,
        kind=HfInputKind.REPO_ID,
        repo_id=f"{owner}/{repo}",
        revision=revision,
    )


def _parse_url_input(raw_input: str, split: urllib.parse.SplitResult) -> ParsedHfInput:
    scheme = split.scheme.lower()
    if scheme != "https":
        raise InvalidModelUrlError(
            summary=f"Unsupported URL scheme '{split.scheme}'.",
            cause="Only HTTPS Hugging Face URLs are supported.",
        )
    if "@" in split.netloc or split.username is not None or split.port is not None:
        raise InvalidModelUrlError(
            summary="Hugging Face URL must not include credentials or a custom port.",
            cause="Unsupported URL authority component.",
        )

    host = (split.hostname or "").lower()
    if host not in _HF_ALLOWED_HOSTS:
        raise InvalidModelUrlError(
            summary=f"Unsupported host '{split.hostname or ''}'.",
            cause="Only `huggingface.co`, `www.huggingface.co`, and `hf.co` hosts are allowed.",
        )

    trimmed_path = split.path.strip("/")
    if not trimmed_path:
        raise InvalidModelUrlError(
            summary="Hugging Face URL is missing `owner/repo`.",
            cause="No repository path was found in the URL.",
        )

    raw_segments = trimmed_path.split("/")
    segments: list[str] = []
    for raw_seg in raw_segments:
        _validate_safe_segment(raw_seg, label="URL path")
        decoded_seg = urllib.parse.unquote(raw_seg)
        if raw_seg == decoded_seg:
            segments.append(decoded_seg)
            continue
        # Decoded revisions (e.g. refs%2Fpr%2F12 -> refs/pr/12) may contain slashes,
        # so validate each component after decoding.
        if decoded_seg.startswith("/") or decoded_seg.endswith("/"):
            raise InvalidModelUrlError(
                summary="Invalid Hugging Face URL path segment.",
                cause=f"Malformed encoded path segment {raw_seg!r}.",
            )
        for sub_part in decoded_seg.split("/"):
            _validate_safe_segment(sub_part, label="URL path")
        segments.append(decoded_seg)

    if len(segments) < 2:
        raise InvalidModelUrlError(
            summary="Hugging Face URL must include both `owner` and `repo`.",
            cause=f"Only one path segment found: {segments[0]!r}.",
        )

    owner, repo = segments[0], segments[1]
    _validate_repo_part(owner, role="owner")
    _validate_repo_part(repo, role="repository")
    if owner.lower() in _HF_RESERVED_TOP_LEVEL:
        raise InvalidModelUrlError(
            summary=f"Unsupported Hugging Face URL path '/{owner}/{repo}'.",
            cause="Only Hugging Face model repositories are supported.",
        )

    repo_id = f"{owner}/{repo}"
    if len(segments) == 2:
        return ParsedHfInput(
            raw_input=raw_input,
            kind=HfInputKind.REPO_URL,
            repo_id=repo_id,
        )

    action = segments[2]
    if action not in _HF_URL_ACTIONS:
        raise InvalidModelUrlError(
            summary=f"Unsupported Hugging Face URL path '/{action}/...'.",
            cause=f"Expected one of {sorted(_HF_URL_ACTIONS)} after `owner/repo`.",
        )
    if len(segments) < 4:
        raise InvalidModelUrlError(
            summary=f"Hugging Face `/{action}/` URL is missing a revision.",
            cause="Expected revision name after action segment.",
        )

    revision = segments[3]
    _validate_revision(revision)

    if action == "tree":
        subfolder = "/".join(segments[4:]) if len(segments) > 4 else None
        return ParsedHfInput(
            raw_input=raw_input,
            kind=HfInputKind.TREE_URL,
            repo_id=repo_id,
            revision=revision,
            subfolder=subfolder,
        )

    if len(segments) < 5:
        raise InvalidModelUrlError(
            summary=f"Hugging Face `/{action}/` URL is missing a `.gguf` file path.",
            cause="Direct file URLs must specify a `.gguf` filename.",
        )

    filename = "/".join(segments[4:])
    if not filename.lower().endswith(".gguf"):
        raise InvalidModelUrlError(
            summary=f"Direct file URL '{filename}' is not a `.gguf` file.",
            cause="LocalColab only serves GGUF models; direct file URLs must end with `.gguf`.",
        )

    return ParsedHfInput(
        raw_input=raw_input,
        kind=HfInputKind.FILE_URL,
        repo_id=repo_id,
        revision=revision,
        filename=filename,
    )


def resolve_hf_token(hf_token_env: str | None) -> str | None:
    """Resolve an optional Hugging Face token from a named environment variable."""
    if hf_token_env is None:
        return None
    env_name = hf_token_env.strip()
    if not env_name:
        raise InvalidInputError(
            summary="Environment variable name for `--hf-token-env` cannot be empty.",
            cause="Empty environment variable name provided.",
            suggested_fix=(
                "Pass a valid environment variable name such as `--hf-token-env HF_TOKEN`."
            ),
        )
    value = os.environ.get(env_name)
    if value is None or not value.strip():
        raise GatedModelAccessError(
            summary=f"Hugging Face token environment variable '{env_name}' is not set or empty.",
            cause=f"Requested token from environment variable `{env_name}`, which has no value.",
            suggested_fix=(
                f"Export a valid Hugging Face token into `{env_name}` "
                f"(for example `export {env_name}=...`) or omit `--hf-token-env` for public models."
            ),
        )
    return value.strip()


def _raise_for_hf_api_status(
    status: int,
    *,
    repo_id: str,
    revision: str,
    has_token: bool,
    endpoint_label: str,
) -> None:
    if status == 200:
        return
    if status in {401, 403}:
        if has_token:
            raise GatedModelAccessError(
                summary=f"Access denied to Hugging Face model '{repo_id}'.",
                cause=f"Hugging Face returned HTTP {status} for {endpoint_label}.",
                suggested_fix=(
                    "Ensure your Hugging Face account has accepted the model license and the "
                    "provided token has read access to this repository."
                ),
            )
        raise GatedModelAccessError(
            summary=f"Hugging Face model '{repo_id}' is private or gated and requires a token.",
            cause=f"Hugging Face returned HTTP {status} without authentication.",
            suggested_fix=(
                "Accept the model terms on Hugging Face if gated, export a read token in an "
                "environment variable, and pass `--hf-token-env <ENV_VAR>`."
            ),
        )
    if status == 404:
        raise InvalidModelUrlError(
            summary=f"Hugging Face repository '{repo_id}' (revision '{revision}') was not found.",
            cause=f"Hugging Face returned HTTP 404 for {endpoint_label}.",
            suggested_fix=(
                "Verify the `owner/repo` name, revision/branch, or pass `--hf-token-env` if "
                "the repository is private."
            ),
        )
    raise LocalColabError(
        category=ErrorCategory.NETWORK_ERROR,
        summary=f"Hugging Face API request failed with HTTP {status}.",
        cause=f"Unexpected HTTP {status} from {endpoint_label}.",
        suggested_fix="Retry shortly or check Hugging Face service status.",
        runtime_may_be_active=False,
    )


def _encode_repo_path(repo_path: str) -> str:
    return "/".join(urllib.parse.quote(seg, safe="") for seg in repo_path.split("/"))


def _build_resolve_url(repo_id: str, revision: str, repo_path: str) -> str:
    encoded_rev = urllib.parse.quote(revision, safe="")
    encoded_path = _encode_repo_path(repo_path)
    return f"https://huggingface.co/{repo_id}/resolve/{encoded_rev}/{encoded_path}"


def _extract_quant_label(path: str) -> str:
    basename = posixpath.basename(path)
    split_match = _SPLIT_GGUF_RE.match(basename)
    if split_match:
        stem = split_match.group("prefix")
    elif basename.lower().endswith(".gguf"):
        stem = basename[:-5]
    else:
        stem = basename

    matches = _QUANT_TOKEN_RE.findall(stem)
    if matches:
        return str(matches[-1]).upper()
    return "UNKNOWN"


def _extract_mmproj_precision(path: str) -> str | None:
    basename = posixpath.basename(path)
    stem = basename[:-5] if basename.lower().endswith(".gguf") else basename
    matches = _MMPROJ_PRECISION_RE.findall(stem)
    if matches:
        return str(matches[-1]).lower()
    return None


def _is_safe_tree_path(path: str) -> bool:
    if (
        not path
        or path.startswith("/")
        or path.endswith("/")
        or "\\" in path
        or "\x00" in path
        or any(ord(ch) < 32 or ord(ch) == 0x7F or 0x80 <= ord(ch) <= 0x9F for ch in path)
    ):
        return False
    parts = path.split("/")
    return all(part not in {"", ".", ".."} for part in parts)


def _parse_tree_size_bytes(size_val: Any) -> int:
    if size_val is None:
        return 0
    if isinstance(size_val, bool):
        raise LocalColabError(
            category=ErrorCategory.NETWORK_ERROR,
            summary="Hugging Face returned an invalid file size.",
            cause=f"Invalid boolean size value: {size_val!r}.",
            suggested_fix="Verify the Hugging Face model repository metadata and retry.",
            runtime_may_be_active=False,
        )
    if isinstance(size_val, float):
        if not math.isfinite(size_val) or size_val < 0 or not size_val.is_integer():
            raise LocalColabError(
                category=ErrorCategory.NETWORK_ERROR,
                summary="Hugging Face returned an invalid file size.",
                cause=f"Non-finite or invalid float size value: {size_val!r}.",
                suggested_fix="Verify the Hugging Face model repository metadata and retry.",
                runtime_may_be_active=False,
            )
        size_bytes = int(size_val)
    elif isinstance(size_val, int):
        size_bytes = size_val
    elif isinstance(size_val, str):
        stripped = size_val.strip()
        if not stripped or not stripped.isdigit() or len(stripped) > 20:
            raise LocalColabError(
                category=ErrorCategory.NETWORK_ERROR,
                summary="Hugging Face returned an invalid file size.",
                cause=f"Unparseable or oversized size string (len={len(stripped)}).",
                suggested_fix="Verify the Hugging Face model repository metadata and retry.",
                runtime_may_be_active=False,
            )
        size_bytes = int(stripped)
    else:
        raise LocalColabError(
            category=ErrorCategory.NETWORK_ERROR,
            summary="Hugging Face returned an invalid file size.",
            cause=f"Unsupported size type: {type(size_val).__name__}.",
            suggested_fix="Verify the Hugging Face model repository metadata and retry.",
            runtime_may_be_active=False,
        )

    if size_bytes < 0 or size_bytes > _MAX_GGUF_SIZE_BYTES:
        raise LocalColabError(
            category=ErrorCategory.NETWORK_ERROR,
            summary="Hugging Face returned an out-of-range file size.",
            cause=f"File size {size_bytes} is outside [0, {_MAX_GGUF_SIZE_BYTES}].",
            suggested_fix="Verify the Hugging Face model repository metadata and retry.",
            runtime_may_be_active=False,
        )
    return size_bytes


def _extract_size_and_sha256(entry: dict[str, Any]) -> tuple[int, str | None]:
    lfs = entry.get("lfs")
    size_val: Any = None
    sha256: str | None = None
    if isinstance(lfs, dict):
        size_val = lfs.get("size")
        oid = lfs.get("oid")
        if isinstance(oid, str) and len(oid) == 64:
            sha256 = oid.lower()
    if size_val is None:
        size_val = entry.get("size")
    return _parse_tree_size_bytes(size_val), sha256


def _select_mmproj_for_variant(
    primary_file_path: str,
    mmproj_files: list[MmprojFileEntry],
) -> MmprojFileEntry | None:
    if not mmproj_files:
        return None
    variant_dir = posixpath.dirname(primary_file_path)
    same_dir = [m for m in mmproj_files if posixpath.dirname(m.path) == variant_dir]
    candidates = same_dir if same_dir else mmproj_files

    def _rank(entry: MmprojFileEntry) -> tuple[int, str]:
        hint = (entry.precision_hint or "").lower()
        return (_MMPROJ_PRECISION_RANK.get(hint, 99), entry.path)

    return min(candidates, key=_rank)


def _build_variants(
    model_entries: list[GgufFileEntry],
    mmproj_files: list[MmprojFileEntry],
) -> tuple[list[GgufQuantVariant], list[GgufQuantVariant]]:
    split_groups: dict[tuple[str, int], list[GgufFileEntry]] = {}
    single_entries: list[GgufFileEntry] = []

    for entry in model_entries:
        match = _SPLIT_GGUF_RE.match(entry.path)
        if match:
            prefix = match.group("prefix")
            total = int(match.group("total"))
            idx = int(match.group("idx"))
            updated = entry.model_copy(update={"shard_index": idx, "shard_count": total})
            split_groups.setdefault((prefix, total), []).append(updated)
        else:
            single_entries.append(entry)

    complete: list[GgufQuantVariant] = []
    incomplete: list[GgufQuantVariant] = []

    for (prefix, total), files in sorted(split_groups.items(), key=lambda item: item[0]):
        sorted_files = sorted(files, key=lambda f: (f.shard_index or 0, f.path))
        present_indices = {
            f.shard_index
            for f in sorted_files
            if f.shard_index is not None and 1 <= f.shard_index <= total
        }
        has_invalid_shard = any(
            f.shard_index is None or f.shard_index < 1 or f.shard_index > total
            for f in sorted_files
        )
        missing_shards = sorted(set(range(1, total + 1)) - present_indices) if total >= 1 else []
        is_complete = (
            total >= 1
            and not missing_shards
            and not has_invalid_shard
            and len(sorted_files) == total
        )
        primary_path = sorted_files[0].path
        variant = GgufQuantVariant(
            quant_name=_extract_quant_label(primary_path),
            group_key=prefix,
            files=sorted_files,
            total_size_bytes=sum(f.size_bytes for f in sorted_files),
            is_split=True,
            is_complete=is_complete,
            missing_shards=missing_shards,
            primary_file_path=primary_path,
            mmproj=_select_mmproj_for_variant(primary_path, mmproj_files),
        )
        if is_complete:
            complete.append(variant)
        else:
            incomplete.append(variant)

    for entry in sorted(single_entries, key=lambda f: f.path):
        group_key = entry.path[:-5] if entry.path.lower().endswith(".gguf") else entry.path
        complete.append(
            GgufQuantVariant(
                quant_name=_extract_quant_label(entry.path),
                group_key=group_key,
                files=[entry],
                total_size_bytes=entry.size_bytes,
                is_split=False,
                is_complete=True,
                missing_shards=[],
                primary_file_path=entry.path,
                mmproj=_select_mmproj_for_variant(entry.path, mmproj_files),
            )
        )

    complete.sort(key=lambda v: v.primary_file_path)
    incomplete.sort(key=lambda v: v.primary_file_path)
    return complete, incomplete


def _fetch_optional_json(
    client: HfHttpClient,
    repo_id: str,
    revision: str,
    repo_path: str,
    *,
    token: str | None,
) -> dict[str, Any] | None:
    url = _build_resolve_url(repo_id, revision, repo_path)
    try:
        status, payload, _ = client.get_json(url, token=token)
    except LocalColabError:
        return None
    if status == 200 and isinstance(payload, dict):
        return payload
    return None


def _as_positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int) and value > 0:
        return value
    return None


def _extract_chat_template(tokenizer_cfg: dict[str, Any] | None) -> tuple[str | None, bool]:
    if not tokenizer_cfg:
        return None, False
    raw_template = tokenizer_cfg.get("chat_template")
    if isinstance(raw_template, str):
        lowered = raw_template.lower()
        has_tools = any(marker in lowered for marker in _TOOL_USE_MARKERS)
        return raw_template, has_tools
    if isinstance(raw_template, list):
        templates: list[tuple[str, str]] = []
        has_tools = False
        for item in raw_template:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", ""))
            tmpl = item.get("template")
            if isinstance(tmpl, str):
                templates.append((name, tmpl))
                lowered = tmpl.lower()
                if "tool" in name.lower() or any(m in lowered for m in _TOOL_USE_MARKERS):
                    has_tools = True
        for preferred_name in ("tool_use", "default"):
            for name, tmpl in templates:
                if name == preferred_name:
                    return tmpl, has_tools
        if templates:
            return templates[0][1], has_tools
    return None, False


def _build_architecture_metadata(
    meta_payload: dict[str, Any],
    config_json: dict[str, Any] | None,
    tokenizer_cfg: dict[str, Any] | None,
    mmproj_files: list[MmprojFileEntry],
) -> ModelArchitectureMetadata:
    cfg = config_json or {}
    text_cfg_raw = cfg.get("text_config")
    text_cfg = text_cfg_raw if isinstance(text_cfg_raw, dict) else cfg

    architecture: str | None = None
    architectures = cfg.get("architectures")
    if isinstance(architectures, list) and architectures and isinstance(architectures[0], str):
        architecture = architectures[0]
    elif isinstance(cfg.get("model_type"), str):
        architecture = cfg["model_type"]
    elif isinstance(text_cfg.get("model_type"), str):
        architecture = text_cfg["model_type"]

    context_length = (
        _as_positive_int(text_cfg.get("max_position_embeddings"))
        or _as_positive_int(cfg.get("max_position_embeddings"))
        or _as_positive_int(text_cfg.get("n_ctx"))
        or _as_positive_int(cfg.get("n_ctx"))
        or _as_positive_int(text_cfg.get("max_sequence_length"))
        or _as_positive_int(cfg.get("max_sequence_length"))
    )
    num_hidden_layers = (
        _as_positive_int(text_cfg.get("num_hidden_layers"))
        or _as_positive_int(text_cfg.get("n_layer"))
        or _as_positive_int(cfg.get("num_hidden_layers"))
    )
    num_attention_heads = (
        _as_positive_int(text_cfg.get("num_attention_heads"))
        or _as_positive_int(text_cfg.get("n_head"))
        or _as_positive_int(cfg.get("num_attention_heads"))
    )
    num_key_value_heads = (
        _as_positive_int(text_cfg.get("num_key_value_heads"))
        or _as_positive_int(cfg.get("num_key_value_heads"))
        or num_attention_heads
    )
    embedding_length = (
        _as_positive_int(text_cfg.get("hidden_size"))
        or _as_positive_int(text_cfg.get("n_embd"))
        or _as_positive_int(cfg.get("hidden_size"))
    )
    head_dim = _as_positive_int(text_cfg.get("head_dim")) or _as_positive_int(cfg.get("head_dim"))
    if head_dim is None and embedding_length and num_attention_heads:
        head_dim = embedding_length // num_attention_heads

    safetensors = meta_payload.get("safetensors")
    parameter_count = (
        _as_positive_int(safetensors.get("total")) if isinstance(safetensors, dict) else None
    )

    chat_template, has_tool_use_template = _extract_chat_template(tokenizer_cfg)
    is_vision_model = bool(mmproj_files) or isinstance(cfg.get("vision_config"), dict)
    if not is_vision_model:
        is_vision_model = any(
            key in cfg for key in ("vision_tower", "mm_vision_tower", "image_token_id")
        )

    return ModelArchitectureMetadata(
        architecture=architecture,
        context_length=context_length,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        embedding_length=embedding_length,
        parameter_count=parameter_count,
        chat_template=chat_template,
        has_tool_use_template=has_tool_use_template,
        is_vision_model=is_vision_model,
    )


def _fetch_tree_entries(
    client: HfHttpClient,
    repo_id: str,
    revision: str,
    *,
    token: str | None,
) -> list[dict[str, Any]]:
    encoded_rev = urllib.parse.quote(revision, safe="")
    tree_url = f"https://huggingface.co/api/models/{repo_id}/tree/{encoded_rev}?recursive=1"
    status, payload, _ = client.get_json(tree_url, token=token)
    if status == 404 and "/" in revision:
        alt_rev = urllib.parse.quote(revision, safe="/")
        alt_url = f"https://huggingface.co/api/models/{repo_id}/tree/{alt_rev}?recursive=1"
        status, payload, _ = client.get_json(alt_url, token=token)
        tree_url = alt_url

    _raise_for_hf_api_status(
        status,
        repo_id=repo_id,
        revision=revision,
        has_token=bool(token),
        endpoint_label="repository file tree",
    )
    if not isinstance(payload, list):
        raise LocalColabError(
            category=ErrorCategory.NETWORK_ERROR,
            summary="Hugging Face file tree response had an unexpected format.",
            cause=f"Expected JSON list from {tree_url}, received {type(payload).__name__}.",
            suggested_fix="Retry shortly or inspect the repository on Hugging Face.",
            runtime_may_be_active=False,
        )
    return [item for item in payload if isinstance(item, dict)]


_NON_LLM_PIPELINE_TAGS: frozenset[str] = frozenset(
    {
        "text-to-image",
        "image-to-image",
        "unconditional-image-generation",
        "text-to-video",
        "image-to-video",
        "video-to-video",
        "text-to-3d",
        "image-to-3d",
        "text-to-audio",
        "text-to-speech",
        "automatic-speech-recognition",
        "audio-to-audio",
        "audio-classification",
        "image-classification",
        "object-detection",
        "image-segmentation",
        "depth-estimation",
        "mask-generation",
        "video-classification",
        "reinforcement-learning",
        "robotics",
    }
)
_NON_LLM_LIBRARIES: frozenset[str] = frozenset({"diffusers", "timm"})
_NON_LLM_TAGS: frozenset[str] = frozenset(
    {
        "diffusers",
        "stable-diffusion",
        "stable-diffusion-xl",
        "sdxl",
        "flux",
        "text-to-image",
        "image-generation",
        "text-to-video",
        "image-to-video",
        "comfyui",
        "lora",
        "controlnet",
    }
)


def _detect_non_llm_reason(
    *,
    pipeline_tag: str | None,
    library_name: str | None,
    tags: list[str],
    config_class_name: str | None = None,
) -> str | None:
    if pipeline_tag:
        norm_tag = pipeline_tag.strip().lower()
        if norm_tag in _NON_LLM_PIPELINE_TAGS:
            return f"pipeline_tag '{pipeline_tag}'"
    if library_name:
        norm_lib = library_name.strip().lower()
        if norm_lib in _NON_LLM_LIBRARIES:
            return f"library '{library_name}'"
    for tag in tags:
        norm = tag.strip().lower()
        if norm in _NON_LLM_TAGS:
            return f"tag '{tag}'"
    if config_class_name:
        lower_cls = config_class_name.lower()
        if any(marker in lower_cls for marker in ("diffusion", "fluxpipeline", "stablediffusion")):
            return f"model class '{config_class_name}'"
    return None


def validate_llm_model_descriptor(descriptor: HfModelDescriptor) -> None:
    """Reject image-generation and other non-LLM repositories before Colab provisioning."""
    detected = _detect_non_llm_reason(
        pipeline_tag=descriptor.pipeline_tag,
        library_name=descriptor.library_name,
        tags=descriptor.tags,
        config_class_name=descriptor.config_class_name,
    )
    if detected is not None:
        raise InvalidInputError(
            summary=(
                f"Model '{descriptor.repo_id}' appears to be a non-LLM repository "
                f"(detected {detected}); LocalColab serves GGUF language models only."
            ),
            cause=f"Detected non-LLM metadata ({detected}).",
            suggested_fix=(
                "Provide a Hugging Face GGUF text/vision-language LLM repository, "
                "or pass `--skip-model-check` to override preflight validation."
            ),
            exit_code=2,
        )


def inspect_hf_model(
    raw_input: str,
    *,
    hf_token: str | None = None,
    http_client: HfHttpClient | None = None,
    check_llm: bool = False,
) -> HfModelDescriptor:
    """Inspect a Hugging Face repository/URL and discover GGUF quant variants and metadata."""
    parsed = parse_hf_input(raw_input)
    client: HfHttpClient = http_client if http_client is not None else UrllibHfHttpClient()

    meta_url = f"https://huggingface.co/api/models/{parsed.repo_id}"
    meta_status, meta_payload, _ = client.get_json(meta_url, token=hf_token)
    _raise_for_hf_api_status(
        meta_status,
        repo_id=parsed.repo_id,
        revision=parsed.revision,
        has_token=bool(hf_token),
        endpoint_label="repository metadata",
    )
    if not isinstance(meta_payload, dict):
        raise LocalColabError(
            category=ErrorCategory.NETWORK_ERROR,
            summary="Hugging Face model metadata response had an unexpected format.",
            cause=f"Expected JSON object from {meta_url}.",
            suggested_fix="Retry shortly or inspect the repository on Hugging Face.",
            runtime_may_be_active=False,
        )

    is_private = bool(meta_payload.get("private", False))
    is_gated = bool(meta_payload.get("gated", False))
    requires_token = is_private or is_gated
    commit_sha = meta_payload.get("sha") if isinstance(meta_payload.get("sha"), str) else None
    raw_pipeline = meta_payload.get("pipeline_tag")
    pipeline_tag = (
        raw_pipeline.strip() if isinstance(raw_pipeline, str) and raw_pipeline.strip() else None
    )
    raw_lib = meta_payload.get("library_name")
    library_name = raw_lib.strip() if isinstance(raw_lib, str) and raw_lib.strip() else None
    raw_tags = meta_payload.get("tags")
    tags = [str(t) for t in raw_tags if isinstance(t, str)] if isinstance(raw_tags, list) else []

    if check_llm:
        early_reason = _detect_non_llm_reason(
            pipeline_tag=pipeline_tag,
            library_name=library_name,
            tags=tags,
        )
        if early_reason is not None:
            raise InvalidInputError(
                summary=(
                    f"Model '{parsed.repo_id}' appears to be a non-LLM repository "
                    f"(detected {early_reason}); LocalColab serves GGUF language models only."
                ),
                cause=f"Detected non-LLM metadata ({early_reason}).",
                suggested_fix=(
                    "Provide a Hugging Face GGUF text/vision-language LLM repository, "
                    "or pass `--skip-model-check` to override preflight validation."
                ),
                exit_code=2,
            )

    tree_entries = _fetch_tree_entries(
        client,
        parsed.repo_id,
        parsed.revision,
        token=hf_token,
    )

    all_gguf_model_files: list[GgufFileEntry] = []
    all_mmproj_files: list[MmprojFileEntry] = []
    all_file_paths: set[str] = set()

    for entry in tree_entries:
        if entry.get("type", "file") != "file":
            continue
        path = entry.get("path")
        if not isinstance(path, str) or not _is_safe_tree_path(path):
            continue
        all_file_paths.add(path)
        if not path.lower().endswith(".gguf"):
            continue

        size_bytes, sha256 = _extract_size_and_sha256(entry)
        if sha256 is None or size_bytes == 0:
            _LOGGER.warning(
                "Hugging Face tree entry '%s' is missing LFS integrity metadata "
                "(sha256=%s, size_bytes=%d); GGUF header validation will still be enforced.",
                path,
                sha256 is not None,
                size_bytes,
            )
        download_url = _build_resolve_url(parsed.repo_id, parsed.revision, path)
        basename = posixpath.basename(path)
        if "mmproj" in basename.lower():
            all_mmproj_files.append(
                MmprojFileEntry(
                    path=path,
                    size_bytes=size_bytes,
                    sha256=sha256,
                    download_url=download_url,
                    precision_hint=_extract_mmproj_precision(path),
                )
            )
        else:
            all_gguf_model_files.append(
                GgufFileEntry(
                    path=path,
                    size_bytes=size_bytes,
                    sha256=sha256,
                    download_url=download_url,
                )
            )

    all_mmproj_files.sort(key=lambda m: m.path)

    selected_variant_hint: str | None = None
    if parsed.kind == HfInputKind.FILE_URL:
        assert parsed.filename is not None
        if parsed.filename not in all_file_paths:
            raise InvalidModelUrlError(
                summary=f"File '{parsed.filename}' was not found in '{parsed.repo_id}'.",
                cause=f"No file at path '{parsed.filename}' on revision '{parsed.revision}'.",
                suggested_fix="Verify the exact GGUF file path and revision in the repository.",
            )
        if "mmproj" in posixpath.basename(parsed.filename).lower():
            raise NoGgufFilesError(
                summary=(
                    f"Target file '{parsed.filename}' is an mmproj projector, not a model GGUF."
                ),
                cause="An `mmproj` file cannot be served standalone without a base GGUF model.",
                suggested_fix="Provide the repository URL or direct URL to the model `.gguf` file.",
            )

        target_dir = posixpath.dirname(parsed.filename)
        scoped_mmproj = [
            m for m in all_mmproj_files if posixpath.dirname(m.path) in {target_dir, ""}
        ]
        split_match = _SPLIT_GGUF_RE.match(parsed.filename)
        if split_match:
            target_prefix = split_match.group("prefix")
            target_total = int(split_match.group("total"))
            scoped_models = [
                f
                for f in all_gguf_model_files
                if (m := _SPLIT_GGUF_RE.match(f.path)) is not None
                and m.group("prefix") == target_prefix
                and int(m.group("total")) == target_total
            ]
        else:
            scoped_models = [f for f in all_gguf_model_files if f.path == parsed.filename]

        complete_variants, incomplete_variants = _build_variants(scoped_models, scoped_mmproj)
        if incomplete_variants:
            target_incomplete = incomplete_variants[0]
            raise IncompleteSplitGgufError(
                summary=(
                    f"Split GGUF '{target_incomplete.group_key}' is missing shard(s): "
                    f"{target_incomplete.missing_shards}."
                ),
                cause=(
                    f"Direct file URL '{parsed.filename}' belongs to an incomplete split GGUF "
                    f"group missing parts {target_incomplete.missing_shards}."
                ),
            )
        if not complete_variants:
            raise NoGgufFilesError(
                summary=f"No usable GGUF model found for '{parsed.filename}'.",
                cause="Direct file URL could not be resolved to a complete GGUF variant.",
            )
        selected_variant_hint = complete_variants[0].quant_name
        scoped_mmproj_result = scoped_mmproj
    else:
        if parsed.subfolder:
            sub_prefix = parsed.subfolder.strip("/") + "/"
            scoped_models = [f for f in all_gguf_model_files if f.path.startswith(sub_prefix)]
            scoped_mmproj = [
                m for m in all_mmproj_files if m.path.startswith(sub_prefix) or "/" not in m.path
            ]
        else:
            scoped_models = all_gguf_model_files
            scoped_mmproj = all_mmproj_files

        if not scoped_models:
            location = (
                f"subfolder '{parsed.subfolder}' of '{parsed.repo_id}'"
                if parsed.subfolder
                else f"repository '{parsed.repo_id}'"
            )
            raise NoGgufFilesError(
                summary=f"No usable GGUF model files found in {location}.",
                cause="No non-mmproj `.gguf` files were discovered.",
            )

        complete_variants, incomplete_variants = _build_variants(scoped_models, scoped_mmproj)
        if not complete_variants and incomplete_variants:
            details = "; ".join(
                f"{v.group_key} (missing {v.missing_shards})" for v in incomplete_variants
            )
            raise IncompleteSplitGgufError(
                summary=f"All split GGUF variants in '{parsed.repo_id}' are incomplete.",
                cause=f"Incomplete split GGUF shard group(s): {details}.",
            )
        scoped_mmproj_result = scoped_mmproj

    config_json = _fetch_optional_json(
        client,
        parsed.repo_id,
        parsed.revision,
        "config.json",
        token=hf_token,
    )
    if config_json is None and parsed.subfolder:
        config_json = _fetch_optional_json(
            client,
            parsed.repo_id,
            parsed.revision,
            f"{parsed.subfolder.strip('/')}/config.json",
            token=hf_token,
        )

    tokenizer_cfg = _fetch_optional_json(
        client,
        parsed.repo_id,
        parsed.revision,
        "tokenizer_config.json",
        token=hf_token,
    )
    if tokenizer_cfg is None and parsed.subfolder:
        tokenizer_cfg = _fetch_optional_json(
            client,
            parsed.repo_id,
            parsed.revision,
            f"{parsed.subfolder.strip('/')}/tokenizer_config.json",
            token=hf_token,
        )

    architecture = _build_architecture_metadata(
        meta_payload,
        config_json,
        tokenizer_cfg,
        scoped_mmproj_result,
    )

    config_class_name = (
        str(config_json.get("_class_name"))
        if isinstance(config_json, dict) and isinstance(config_json.get("_class_name"), str)
        else None
    )

    descriptor = HfModelDescriptor(
        parsed_input=parsed,
        repo_id=parsed.repo_id,
        revision=parsed.revision,
        commit_sha=commit_sha,
        is_private=is_private,
        is_gated=is_gated,
        requires_token=requires_token,
        variants=complete_variants,
        incomplete_variants=incomplete_variants,
        mmproj_files=scoped_mmproj_result,
        architecture=architecture,
        selected_variant_hint=selected_variant_hint,
        pipeline_tag=pipeline_tag,
        library_name=library_name,
        tags=tags,
        config_class_name=config_class_name,
    )
    if check_llm:
        validate_llm_model_descriptor(descriptor)
    return descriptor


def build_download_manifest(
    descriptor: HfModelDescriptor,
    variant: GgufQuantVariant,
    *,
    download_id: str,
) -> ModelDownloadManifest:
    """Build a non-secret `ModelDownloadManifest` for the Agent to fetch inside Colab."""
    if not download_id or not download_id.strip():
        raise InvalidInputError(
            summary="Download ID cannot be empty.",
            cause="A non-empty download_id is required to build a ModelDownloadManifest.",
            suggested_fix="Provide a valid download identifier.",
        )
    if not variant.is_complete or not variant.files:
        raise IncompleteSplitGgufError(
            summary=f"Cannot build download manifest for incomplete variant '{variant.group_key}'.",
            cause=f"Missing shards: {variant.missing_shards}",
        )

    sorted_files = sorted(
        variant.files,
        key=lambda f: (f.shard_index if f.shard_index is not None else 0, f.path),
    )

    specs: list[DownloadFileSpec] = []
    for entry in sorted_files:
        if not _is_safe_tree_path(entry.path):
            raise InvalidModelUrlError(
                summary=f"Unsafe repository file path '{entry.path}'.",
                cause="File path contains traversal or invalid characters.",
            )
        specs.append(
            DownloadFileSpec(
                repo_path=entry.path,
                relative_dest=entry.path,
                url=entry.download_url,
                expected_size_bytes=entry.size_bytes,
                expected_sha256=entry.sha256,
            )
        )

    mmproj_relative_path: str | None = None
    if variant.mmproj is not None:
        if not _is_safe_tree_path(variant.mmproj.path):
            raise InvalidModelUrlError(
                summary=f"Unsafe repository mmproj path '{variant.mmproj.path}'.",
                cause="mmproj path contains traversal or invalid characters.",
            )
        mmproj_relative_path = variant.mmproj.path
        specs.append(
            DownloadFileSpec(
                repo_path=variant.mmproj.path,
                relative_dest=variant.mmproj.path,
                url=variant.mmproj.download_url,
                expected_size_bytes=variant.mmproj.size_bytes,
                expected_sha256=variant.mmproj.sha256,
            )
        )

    return ModelDownloadManifest(
        download_id=download_id,
        repo_id=descriptor.repo_id,
        revision=descriptor.revision,
        quant_name=variant.quant_name,
        primary_file_relative_path=sorted_files[0].path,
        mmproj_relative_path=mmproj_relative_path,
        files=specs,
        total_size_bytes=sum(spec.expected_size_bytes for spec in specs),
        requires_auth=descriptor.requires_token,
    )
