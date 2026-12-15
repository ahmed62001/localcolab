"""In-Colab runtime metrics, `llama-server` slot probing, and redacted log collection.

Note: This module is packaged inside the Agent `.pyz` zipapp and MUST only import
Python stdlib modules plus `localcolab.{__init__,errors,models,protocol}` and
peer `localcolab.agent.*` modules.
"""

from __future__ import annotations

import http.client
import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from localcolab.agent.runtime_info import AgentSubprocessRunner
from localcolab.agent.serving import LlamaServerManager
from localcolab.models import CommandRunner
from localcolab.protocol import (
    AgentMetricsPayload,
    LlamaServerState,
    MetricQuality,
    RemoteLogEntry,
)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1"})
_REDACTED = "[REDACTED]"

_BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)([^\s\"',;]+)")
_AUTH_HEADER_SCHEME_RE = re.compile(
    r"(?i)(\bauthorization\s*[:=]\s*(?:Bearer|Basic|Token|ApiKey)\s+)([^\s\"',;]+)"
)
_COLAB_PROXY_TOKEN_RE = re.compile(r"(?i)(colab-runtime-proxy-token\s*[=:]\s*)([^\s&\"',;]+)")
_SSH_PUBKEY_QUOTED_RE = re.compile(
    r"""(?i)(["']?X-Colab-Ssh-Pubkey["']?\s*[:=]\s*["'])([^"']+)(["'])"""
)
_SSH_PUBKEY_HEADER_RE = re.compile(r"(?i)(X-Colab-Ssh-Pubkey\s*[:=]\s*)([^\r\n]+)")
_CONTROL_SECRET_QUOTED_RE = re.compile(
    r"""(?i)(["']?X-LocalColab-Control-Secret["']?\s*[:=]\s*["'])([^"']+)(["'])"""
)
_CONTROL_SECRET_HEADER_RE = re.compile(r"(?i)(X-LocalColab-Control-Secret\s*[:=]\s*)([^\r\n]+)")
_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")
_LOCALCOLAB_KEY_RE = re.compile(r"\blc_sk_[A-Za-z0-9_-]{8,}\b")

_SENSITIVE_FIELD_NAMES = r"(?:api[_-]?key|token|secret|password|authorization)"
_KV_QUOTED_RE = re.compile(
    rf"""(?i)(["']?(?:[a-z0-9_-]*[_-])?{_SENSITIVE_FIELD_NAMES}["']?\s*[:=]\s*(?P<q>["']))(?:\\.|(?!(?P=q)).)+(?P=q)"""
)
_KV_UNQUOTED_RE = re.compile(
    rf"""(?i)(\b(?:[a-z0-9_-]*[_-])?{_SENSITIVE_FIELD_NAMES}\s*[:=]\s*)(?!(?:Bearer|Basic|Token|ApiKey)\s+)([^\s&"',;}}\]]+)"""
)

_ISO_TS_PREFIX_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?)\s+(.*)$"
)


def _redact_inline(text: str) -> str:
    """Apply stdlib-only secret redaction for remote Agent and `llama-server` logs."""
    result = _AUTH_HEADER_SCHEME_RE.sub(rf"\1{_REDACTED}", text)
    result = _BEARER_RE.sub(rf"\1{_REDACTED}", result)
    result = _COLAB_PROXY_TOKEN_RE.sub(rf"\1{_REDACTED}", result)
    result = _SSH_PUBKEY_QUOTED_RE.sub(rf"\1{_REDACTED}\3", result)
    result = _SSH_PUBKEY_HEADER_RE.sub(rf"\1{_REDACTED}", result)
    result = _CONTROL_SECRET_QUOTED_RE.sub(rf"\1{_REDACTED}\3", result)
    result = _CONTROL_SECRET_HEADER_RE.sub(rf"\1{_REDACTED}", result)
    result = _HF_TOKEN_RE.sub(_REDACTED, result)
    result = _LOCALCOLAB_KEY_RE.sub(_REDACTED, result)
    result = _KV_QUOTED_RE.sub(rf"\1{_REDACTED}\g<q>", result)
    result = _KV_UNQUOTED_RE.sub(rf"\1{_REDACTED}", result)
    return result


def collect_gpu_vram(
    runner: CommandRunner | None = None,
) -> tuple[str | None, int | None, int | None, int | None, MetricQuality]:
    """Query GPU name and VRAM usage via `nvidia-smi` (`shell=False`, never fabricated)."""
    active_runner: CommandRunner = runner if runner is not None else AgentSubprocessRunner()
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ]
    try:
        res = active_runner.run(cmd, timeout=10.0)
    except (OSError, subprocess.TimeoutExpired):
        return (None, None, None, None, MetricQuality.UNAVAILABLE)

    if res.returncode != 0:
        return (None, None, None, None, MetricQuality.UNAVAILABLE)

    first_line = ""
    for line in res.stdout.splitlines():
        stripped = line.strip()
        if stripped:
            first_line = stripped
            break
    if not first_line:
        return (None, None, None, None, MetricQuality.UNAVAILABLE)

    fields = [part.strip() for part in first_line.split(",")]
    if len(fields) < 4:
        return (None, None, None, None, MetricQuality.UNAVAILABLE)

    gpu_name = fields[0] or None
    try:
        vram_total = int(float(fields[1]))
        vram_used = int(float(fields[2]))
        vram_free = int(float(fields[3]))
    except ValueError:
        return (None, None, None, None, MetricQuality.UNAVAILABLE)

    if vram_total < 0 or vram_used < 0 or vram_free < 0:
        return (None, None, None, None, MetricQuality.UNAVAILABLE)

    return (gpu_name, vram_total, vram_used, vram_free, MetricQuality.MEASURED)


def probe_llama_server_slots(
    host: str,
    port: int,
    *,
    timeout: float = 2.0,
) -> tuple[bool, int | None, int | None]:
    """Probe loopback `llama-server` `/health` and `/slots` endpoints."""
    if host not in _LOOPBACK_HOSTS or not (1 <= port <= 65535):
        return (False, None, None)

    healthy = False
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", "/health")
        resp = conn.getresponse()
        resp.read()
        healthy = resp.status == 200
    except (OSError, http.client.HTTPException):
        return (False, None, None)
    finally:
        conn.close()

    if not healthy:
        return (False, None, None)

    slots_conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        slots_conn.request("GET", "/slots")
        slots_resp = slots_conn.getresponse()
        raw_body = slots_resp.read()
        if slots_resp.status != 200:
            return (True, None, None)
        parsed = json.loads(raw_body.decode("utf-8"))
    except (OSError, http.client.HTTPException, UnicodeDecodeError, json.JSONDecodeError):
        return (True, None, None)
    finally:
        slots_conn.close()

    if not isinstance(parsed, list):
        return (True, None, None)

    active = 0
    idle = 0
    for slot in parsed:
        if not isinstance(slot, dict):
            continue
        if "is_processing" in slot:
            is_active = bool(slot["is_processing"])
        elif isinstance(slot.get("state"), int):
            is_active = slot["state"] != 0
        else:
            is_active = slot.get("id_task", -1) not in (-1, None)
        if is_active:
            active += 1
        else:
            idle += 1

    return (True, active, idle)


def collect_agent_metrics(
    server_manager: LlamaServerManager,
    *,
    runner: CommandRunner | None = None,
) -> AgentMetricsPayload:
    """Collect measured GPU VRAM, Agent health, and `llama-server` slot metrics."""
    gpu_name, vram_total, vram_used, vram_free, vram_quality = collect_gpu_vram(runner=runner)
    srv_status = server_manager.get_status()

    if srv_status.state == LlamaServerState.READY and srv_status.port is not None:
        server_healthy, slots_active, slots_idle = probe_llama_server_slots(
            srv_status.host,
            srv_status.port,
        )
    else:
        server_healthy, slots_active, slots_idle = (False, None, None)

    return AgentMetricsPayload(
        gpu_name=gpu_name,
        vram_total_mib=vram_total,
        vram_used_mib=vram_used,
        vram_free_mib=vram_free,
        vram_quality=vram_quality,
        agent_healthy=True,
        llama_server_state=srv_status.state.value,
        llama_server_pid=srv_status.pid,
        llama_server_healthy=server_healthy,
        llama_slots_active=slots_active,
        llama_slots_idle=slots_idle,
        captured_at=datetime.now(UTC),
    )


def _tail_entries_from_file(
    path: Path,
    *,
    source: str,
    max_lines: int,
) -> list[RemoteLogEntry]:
    if max_lines <= 0 or not path.is_file():
        return []
    raw_lines = []
    try:
        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []

    tail_lines = raw_lines[-max_lines:]
    redacted_block = _redact_inline("\n".join(line.rstrip("\r") for line in tail_lines))
    entries: list[RemoteLogEntry] = []
    for redacted in redacted_block.splitlines():
        ts: str | None = None
        msg = redacted
        ts_match = _ISO_TS_PREFIX_RE.match(redacted)
        if ts_match:
            ts = ts_match.group(1)
            msg = ts_match.group(2)
        entries.append(RemoteLogEntry(timestamp=ts, source=source, message=msg))
    return entries


def read_remote_logs(
    work_dir: Path,
    server_log_path: Path,
    *,
    max_lines: int = 200,
) -> list[RemoteLogEntry]:
    """Read redacted tails of Agent stdout/stderr logs and `llama-server.log`."""
    if max_lines <= 0:
        return []

    agent_entries: list[RemoteLogEntry] = []
    for filename in ("agent.stdout.log", "agent.stderr.log"):
        agent_entries.extend(
            _tail_entries_from_file(
                work_dir / filename,
                source="agent",
                max_lines=max_lines,
            )
        )

    server_entries = _tail_entries_from_file(
        server_log_path,
        source="llama-server",
        max_lines=max_lines,
    )

    combined = agent_entries + server_entries
    if len(combined) <= max_lines:
        return combined

    if agent_entries and server_entries:
        agent_budget = min(len(agent_entries), max(1, max_lines // 4))
        server_budget = max_lines - agent_budget
        return agent_entries[-agent_budget:] + server_entries[-server_budget:]

    return combined[-max_lines:]
