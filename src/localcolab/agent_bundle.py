"""Deterministic version-matched Agent artifact packaging and pre-execution verification."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import tempfile
import zipfile
from pathlib import Path

from localcolab import __version__
from localcolab.errors import AgentMismatchError
from localcolab.models import ColabAdapterProtocol
from localcolab.protocol import PROTOCOL_VERSION, AgentArtifactManifest

MANIFEST_ENTRY_NAME = "localcolab_agent_manifest.json"
COLD_KERNEL_EXEC_TIMEOUT_SECONDS: float = 150.0
_FIXED_ZIP_DATE_TIME = (2026, 1, 1, 0, 0, 0)
_CHUNK_SIZE = 65536
_SHA256_HEX_RE = re.compile(r"[0-9a-fA-F]{64}")

_CORE_PACKAGE_FILES = (
    "__init__.py",
    "errors.py",
    "models.py",
    "protocol.py",
)

_MAIN_ENTRY_SOURCE = (
    '"""Zipapp entrypoint for the bundled LocalColab Agent."""\n\n'
    "from localcolab.agent.main import main\n\n"
    'if __name__ == "__main__":\n'
    "    raise SystemExit(main())\n"
)


def _compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _write_deterministic_zip_entry(
    archive: zipfile.ZipFile,
    arcname: str,
    data: bytes,
) -> None:
    info = zipfile.ZipInfo(filename=arcname, date_time=_FIXED_ZIP_DATE_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)


def build_agent_bundle(
    output_dir: Path,
    *,
    package_root: Path | None = None,
) -> tuple[Path, AgentArtifactManifest]:
    """Deterministically build the version-matched LocalColab Agent `.pyz` artifact."""
    root = (package_root or Path(__file__).resolve().parent).resolve()
    entries: dict[str, bytes] = {}

    for rel_name in _CORE_PACKAGE_FILES:
        src_path = root / rel_name
        if not src_path.is_file():
            raise AgentMismatchError(
                summary=f"Required Agent core module '{rel_name}' is missing.",
                cause=f"Expected file at {src_path}",
                runtime_may_be_active=False,
            )
        entries[f"localcolab/{rel_name}"] = src_path.read_bytes()

    agent_dir = root / "agent"
    if not agent_dir.is_dir():
        raise AgentMismatchError(
            summary="LocalColab Agent package directory is missing.",
            cause=f"Expected directory at {agent_dir}",
            runtime_may_be_active=False,
        )

    agent_py_files = sorted(p for p in agent_dir.glob("*.py") if p.is_file())
    if not agent_py_files:
        raise AgentMismatchError(
            summary="No Python modules found in the LocalColab Agent package.",
            cause=f"Directory {agent_dir} contains no .py files",
            runtime_may_be_active=False,
        )

    for src_path in agent_py_files:
        entries[f"localcolab/agent/{src_path.name}"] = src_path.read_bytes()

    manifest_payload = (
        json.dumps(
            {
                "agent_version": __version__,
                "protocol_version": PROTOCOL_VERSION,
            },
            sort_keys=True,
            indent=2,
        )
        + "\n"
    ).encode("utf-8")

    entries["__main__.py"] = _MAIN_ENTRY_SOURCE.encode("utf-8")
    entries[MANIFEST_ENTRY_NAME] = manifest_payload

    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"localcolab-agent-{__version__}.pyz"
    bundle_path = output_dir / filename

    sorted_names = sorted(entries)
    with zipfile.ZipFile(bundle_path, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for arcname in sorted_names:
            _write_deterministic_zip_entry(archive, arcname, entries[arcname])

    sha256 = _compute_file_sha256(bundle_path)
    size_bytes = bundle_path.stat().st_size

    manifest = AgentArtifactManifest(
        agent_version=__version__,
        protocol_version=PROTOCOL_VERSION,
        filename=filename,
        sha256=sha256,
        size_bytes=size_bytes,
        files=sorted_names,
    )
    return bundle_path, manifest


def verify_agent_manifest_match(
    expected: AgentArtifactManifest,
    *,
    observed_version: str,
    observed_protocol: str,
    observed_sha256: str,
) -> None:
    """Verify remote Agent version, protocol version, and SHA-256 hash before execution."""
    mismatches: list[str] = []
    if observed_version != expected.agent_version:
        mismatches.append(
            f"agent_version expected '{expected.agent_version}', observed '{observed_version}'"
        )
    if observed_protocol != expected.protocol_version:
        mismatches.append(
            f"protocol_version expected '{expected.protocol_version}', "
            f"observed '{observed_protocol}'"
        )
    expected_valid = expected.sha256.isascii() and bool(_SHA256_HEX_RE.fullmatch(expected.sha256))
    observed_valid = observed_sha256.isascii() and bool(_SHA256_HEX_RE.fullmatch(observed_sha256))
    if (
        not expected_valid
        or not observed_valid
        or not hmac.compare_digest(
            observed_sha256.lower().encode("ascii"),
            expected.sha256.lower().encode("ascii"),
        )
    ):
        mismatches.append(f"sha256 expected '{expected.sha256}', observed '{observed_sha256}'")

    if mismatches:
        raise AgentMismatchError(
            summary="Uploaded LocalColab Agent artifact failed pre-execution verification.",
            cause="; ".join(mismatches),
        )


def _build_remote_mkdir_script(remote_dir: str) -> str:
    """Return a minimal stdlib-only snippet to ensure the remote Agent directory exists."""
    return f"from pathlib import Path\nPath({remote_dir!r}).mkdir(parents=True, exist_ok=True)\n"


def _build_remote_verification_script(remote_path: str) -> str:
    """Build a minimal stdlib-only snippet that verifies the remote zip without executing it."""
    return (
        "import hashlib, json, zipfile\n"
        f"p = {remote_path!r}\n"
        "h = hashlib.sha256()\n"
        "with open(p, 'rb') as f:\n"
        "    for chunk in iter(lambda: f.read(65536), b''):\n"
        "        h.update(chunk)\n"
        "with zipfile.ZipFile(p, 'r') as zf:\n"
        f"    m = json.loads(zf.read({MANIFEST_ENTRY_NAME!r}).decode('utf-8'))\n"
        "print(json.dumps({\n"
        "    'sha256': h.hexdigest(),\n"
        "    'agent_version': m.get('agent_version', ''),\n"
        "    'protocol_version': m.get('protocol_version', ''),\n"
        "}))\n"
    )


def _parse_verification_stdout(stdout: str) -> tuple[str, str, str]:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise AgentMismatchError(
            summary="Remote Agent verification produced no output.",
            cause="Empty stdout from verification command.",
        )
    raw = lines[-1]
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AgentMismatchError(
            summary="Remote Agent verification returned malformed JSON.",
            cause=str(exc),
        ) from exc

    if not isinstance(data, dict):
        raise AgentMismatchError(
            summary="Remote Agent verification output must be a JSON object.",
            cause=f"Received {type(data).__name__}",
        )

    observed_sha256 = data.get("sha256")
    observed_version = data.get("agent_version")
    observed_protocol = data.get("protocol_version")
    if (
        not isinstance(observed_sha256, str)
        or not isinstance(observed_version, str)
        or not isinstance(observed_protocol, str)
    ):
        raise AgentMismatchError(
            summary="Remote Agent verification output is missing required fields.",
            cause=f"Parsed payload: {data!r}",
        )
    return observed_version, observed_protocol, observed_sha256


class AgentDeployer:
    """Uploads and verifies the version-matched Agent artifact before execution."""

    def __init__(self, *, package_root: Path | None = None) -> None:
        self._package_root = package_root

    def deploy_and_verify(
        self,
        adapter: ColabAdapterProtocol,
        session_name: str,
        *,
        work_dir: Path | None = None,
        remote_dir: str = "/content/.localcolab/agent",
    ) -> AgentArtifactManifest:
        """Build, upload, and verify the Agent `.pyz` bundle inside Colab without executing it."""
        if work_dir is not None:
            return self._deploy_in_dir(
                adapter,
                session_name,
                bundle_dir=work_dir,
                remote_dir=remote_dir,
            )

        with tempfile.TemporaryDirectory(prefix="localcolab-agent-bundle-") as tmp_dir:
            return self._deploy_in_dir(
                adapter,
                session_name,
                bundle_dir=Path(tmp_dir),
                remote_dir=remote_dir,
            )

    def _deploy_in_dir(
        self,
        adapter: ColabAdapterProtocol,
        session_name: str,
        *,
        bundle_dir: Path,
        remote_dir: str,
    ) -> AgentArtifactManifest:
        bundle_path, manifest = build_agent_bundle(
            bundle_dir,
            package_root=self._package_root,
        )
        clean_remote_dir = remote_dir.rstrip("/") or "/"
        mkdir_result = adapter.exec_code(
            session_name,
            code=_build_remote_mkdir_script(clean_remote_dir),
            timeout=COLD_KERNEL_EXEC_TIMEOUT_SECONDS,
        )
        if mkdir_result.returncode != 0:
            raise AgentMismatchError(
                summary=f"Failed to prepare remote Agent directory '{clean_remote_dir}'.",
                cause=mkdir_result.stderr.strip() or f"exit code {mkdir_result.returncode}",
                runtime_may_be_active=True,
            )

        remote_path = f"{clean_remote_dir}/{manifest.filename}"
        adapter.upload_file(session_name, bundle_path, remote_path)

        verify_script = _build_remote_verification_script(remote_path)
        try:
            result = adapter.exec_code(session_name, code=verify_script)
            if result.returncode != 0:
                raise AgentMismatchError(
                    summary="Remote Agent verification command failed.",
                    cause=result.stderr.strip() or f"exit code {result.returncode}",
                )
            observed_version, observed_protocol, observed_sha256 = _parse_verification_stdout(
                result.stdout
            )
            verify_agent_manifest_match(
                manifest,
                observed_version=observed_version,
                observed_protocol=observed_protocol,
                observed_sha256=observed_sha256,
            )
        except Exception as exc:
            cleanup_note = self._cleanup_remote_artifact(adapter, session_name, remote_path)
            if isinstance(exc, AgentMismatchError):
                raise AgentMismatchError(
                    summary=exc.summary,
                    cause=exc.cause,
                    recovery_attempted=cleanup_note,
                    suggested_fix=exc.suggested_fix,
                    runtime_may_be_active=True,
                ) from exc
            raise AgentMismatchError(
                summary="Failed to verify uploaded LocalColab Agent artifact.",
                cause=str(exc),
                recovery_attempted=cleanup_note,
                runtime_may_be_active=True,
            ) from exc

        return manifest

    @staticmethod
    def _cleanup_remote_artifact(
        adapter: ColabAdapterProtocol,
        session_name: str,
        remote_path: str,
    ) -> str:
        try:
            adapter.remove_file(session_name, remote_path)
        except Exception as cleanup_exc:
            return f"Attempted to remove unverified remote artifact '{remote_path}': {cleanup_exc}"
        return f"Removed unverified remote artifact '{remote_path}'."
