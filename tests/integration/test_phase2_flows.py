"""End-to-end Phase 2 integration tests wiring real Agent, HTTPS, cache, orchestrator, and CLI."""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import shutil
import ssl
import stat
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from localcolab.agent.build_llama import (
    build_and_package_llama,
    package_llama_build,
    verify_and_smoke_test_archive,
)
from localcolab.agent.drive import copy_build_to_drive
from localcolab.agent.transfer_server import (
    AgentHttpsServer,
    generate_ephemeral_loopback_cert,
)
from localcolab.agent_bundle import AgentDeployer, build_agent_bundle
from localcolab.build_orchestrator import BuildCacheOrchestrator
from localcolab.cache import BuildCacheStore
from localcolab.cli import app
from localcolab.errors import AgentMismatchError, CacheCorruptError, DriveUploadError
from localcolab.models import ColabSessionInfo, CommandResult
from localcolab.protocol import (
    BUILD_PROFILE_VERSION,
    CONTROL_SECRET_HEADER,
    PINNED_LLAMA_CPP_COMMIT,
    PROTOCOL_VERSION,
    BuildProfile,
    CacheEntryMetadata,
    ControlAction,
    ControlRequest,
    ControlResponse,
    RuntimeEnvironmentInfo,
    generate_control_secret,
    parse_control_request,
    parse_control_response,
)
from localcolab.ssh_forward import AgentHttpsClient


def _make_runtime_info(
    *,
    gpu_name: str = "Tesla T4",
    gpu_compute_capability: str = "7.5",
    cuda_arch: str = "75",
    cuda_version: str = "12.4",
    driver_version: str = "550.54.15",
    glibc_version: str = "2.35",
) -> RuntimeEnvironmentInfo:
    return RuntimeEnvironmentInfo(
        gpu_name=gpu_name,
        gpu_compute_capability=gpu_compute_capability,
        cuda_arch=cuda_arch,
        vram_total_mib=15360,
        vram_free_mib=15000,
        driver_version=driver_version,
        cuda_version=cuda_version,
        compiler_version="g++ 11.4.0",
        cmake_version="3.28.3",
        os_info="Ubuntu 22.04",
        glibc_version=glibc_version,
        cpu_count=2,
        ram_total_mib=12800,
        ram_available_mib=10240,
        disk_total_mib=80000,
        disk_free_mib=50000,
    )


class FakeColabAdapter:
    """In-memory mock of `ColabAdapterProtocol` for Phase 2 integration tests."""

    def __init__(
        self,
        remote_root: Path,
        *,
        corrupt_upload_byte: bool = False,
        override_verify_stdout: str | None = None,
    ) -> None:
        self.remote_root = remote_root
        self.corrupt_upload_byte = corrupt_upload_byte
        self.override_verify_stdout = override_verify_stdout
        self.uploaded_files: list[tuple[str, str]] = []
        self.removed_files: list[tuple[str, str]] = []
        self.mounted_drives: list[tuple[str, str]] = []
        self.exec_calls: list[str] = []

    def _map_remote(self, remote_path: str) -> Path:
        rel = remote_path.lstrip("/")
        return self.remote_root / rel

    def check_installed(self) -> str:
        return "0.8.1"

    def list_sessions(self) -> list[ColabSessionInfo]:
        return []

    def get_session_status(self, session_name: str) -> ColabSessionInfo | None:
        return None

    def create_session(
        self,
        session_name: str,
        *,
        gpu: str | None = None,
        high_mem: bool = False,
    ) -> ColabSessionInfo:
        return ColabSessionInfo(name=session_name, endpoint="m-s-test")

    def stop_session(self, session_name: str) -> None:
        return None

    def exec_code(
        self,
        session_name: str,
        *,
        code: str | None = None,
        script_file: Path | None = None,
        timeout: int = 30,
        env: dict[str, str] | None = None,
    ) -> CommandResult:
        _ = (session_name, script_file, timeout, env)
        assert code is not None
        self.exec_calls.append(code)
        if self.override_verify_stdout is not None:
            return CommandResult(
                args=("fake-exec",),
                returncode=0,
                stdout=self.override_verify_stdout,
                stderr="",
            )

        # Execute the real stdlib-only verification snippet against the mapped fake remote path.
        rewritten = code.replace("/content/", str(self.remote_root / "content") + "/")
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(rewritten, {})  # noqa: S102
        except Exception as exc:
            return CommandResult(
                args=("fake-exec",),
                returncode=1,
                stdout=buf.getvalue(),
                stderr=str(exc),
            )
        return CommandResult(args=("fake-exec",), returncode=0, stdout=buf.getvalue(), stderr="")

    def upload_file(self, session_name: str, local_path: Path, remote_path: str) -> None:
        dest = self._map_remote(remote_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, dest)
        if self.corrupt_upload_byte:
            data = bytearray(dest.read_bytes())
            data[-1] ^= 0xFF
            dest.write_bytes(bytes(data))
        self.uploaded_files.append((session_name, remote_path))

    def download_file(self, session_name: str, remote_path: str, local_path: Path) -> None:
        src = self._map_remote(remote_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, local_path)

    def remove_file(self, session_name: str, remote_path: str) -> None:
        self.removed_files.append((session_name, remote_path))
        self._map_remote(remote_path).unlink(missing_ok=True)

    def build_ssh_proxy_command(
        self,
        session_name: str,
        *,
        identity: Path | None = None,
        force: bool = False,
    ) -> list[str]:
        _ = (identity, force)
        return ["fake-proxy", "-s", session_name]

    def mount_drive(self, session_name: str, *, mount_path: str = "/content/drive") -> None:
        self.mounted_drives.append((session_name, mount_path))


class FakeBuildCommandRunner:
    """Fake `CommandRunner` that produces a real `bin/llama-server` and `.so` for packaging."""

    def __init__(self, *, binary_payload: bytes = b"#!/bin/sh\necho llama-server v1.1.1\n") -> None:
        self.binary_payload = binary_payload
        self.commands: list[list[str]] = []

    def run(
        self,
        args: Sequence[str],
        *,
        input_text: str | None = None,
        timeout: float | None = None,
        env: dict[str, str] | None = None,
    ) -> CommandResult:
        _ = (input_text, timeout, env)
        cmd = list(args)
        self.commands.append(cmd)

        if cmd[0] == "cmake" and "--build" in cmd:
            build_dir = Path(cmd[cmd.index("--build") + 1])
            bin_dir = build_dir / "bin"
            bin_dir.mkdir(parents=True, exist_ok=True)
            binary = bin_dir / "llama-server"
            binary.write_bytes(self.binary_payload)
            binary.chmod(0o755)
            shared_lib = bin_dir / "libggml.so"
            shared_lib.write_bytes(b"fake-ggml-so-bytes")
            shared_lib.chmod(0o644)
            return CommandResult(
                args=tuple(cmd),
                returncode=0,
                stdout="Built target llama-server\n",
                stderr="",
            )

        if cmd[0] == "ldd":
            return CommandResult(
                args=tuple(cmd),
                returncode=0,
                stdout=(
                    "\tlinux-vdso.so.1 (0x00007fff)\n"
                    "\tlibggml.so => /tmp/bin/libggml.so (0x00007f01)\n"
                    "\tlibcudart.so.12 => /usr/local/cuda/lib64/libcudart.so.12 (0x00007f02)\n"
                    "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f03)\n"
                ),
                stderr="",
            )

        if len(cmd) >= 2 and cmd[1] == "--version":
            return CommandResult(
                args=tuple(cmd),
                returncode=0,
                stdout=f"version: v1.1.1 ({PINNED_LLAMA_CPP_COMMIT[:8]})\n",
                stderr="",
            )

        return CommandResult(args=tuple(cmd), returncode=0, stdout="ok\n", stderr="")


@dataclass
class IntegratedAgentHarness:
    """Live loopback `AgentHttpsServer` wired to real Phase 2 build/verify/drive functions."""

    server: AgentHttpsServer
    client: AgentHttpsClient
    cert_pem: str
    control_secret: str
    work_dir: Path
    builds_dir: Path
    runtime_info: RuntimeEnvironmentInfo
    build_calls: int = 0
    verify_cached_calls: int = 0
    drive_upload_calls: int = 0
    fake_runner: FakeBuildCommandRunner = field(default_factory=FakeBuildCommandRunner)


@contextlib.contextmanager
def _running_integrated_agent(
    tmp_path: Path,
    *,
    runtime_info: RuntimeEnvironmentInfo | None = None,
) -> Iterator[IntegratedAgentHarness]:
    work_dir = tmp_path / "agent_work"
    builds_dir = work_dir / "builds"
    cert_dir = work_dir / "certs"
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(cert_dir)
    secret = generate_control_secret()
    fake_runner = FakeBuildCommandRunner()
    shutdown_event = threading.Event()

    holder: dict[str, IntegratedAgentHarness] = {}

    def _control_handler(req: ControlRequest) -> ControlResponse:
        harness = holder["harness"]
        if req.action == ControlAction.INSPECT_RUNTIME:
            return ControlResponse(
                request_id=req.request_id,
                ok=True,
                data=harness.runtime_info.model_dump(mode="json"),
            )

        if req.action == ControlAction.BUILD_LLAMA:
            harness.build_calls += 1
            build_work = work_dir / f"build_{harness.build_calls}"
            archive_path, metadata = build_and_package_llama(
                harness.runtime_info,
                build_work,
                runner=harness.fake_runner,
                allow_non_colab_for_tests=True,
            )
            builds_dir.mkdir(parents=True, exist_ok=True)
            target_archive = builds_dir / f"{metadata.build_id}.tar.gz"
            shutil.copy2(archive_path, target_archive)
            meta_path = builds_dir / f"{metadata.build_id}.metadata.json"
            meta_path.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
            return ControlResponse(
                request_id=req.request_id,
                ok=True,
                data=metadata.model_dump(mode="json"),
            )

        if req.action == ControlAction.VERIFY_CACHED_BUILD:
            harness.verify_cached_calls += 1
            build_id = str(req.payload["build_id"])
            archive_path = builds_dir / f"{build_id}.tar.gz"
            extract_dir = work_dir / "verify" / f"{build_id}_{harness.verify_cached_calls}"
            smoke = verify_and_smoke_test_archive(
                archive_path,
                extract_dir,
                expected_archive_sha256=str(req.payload["expected_archive_sha256"]),
                expected_binary_sha256=str(req.payload["expected_binary_sha256"]),
                runner=harness.fake_runner,
            )
            return ControlResponse(
                request_id=req.request_id,
                ok=True,
                data=smoke.model_dump(mode="json"),
            )

        if req.action == ControlAction.UPLOAD_DRIVE:
            harness.drive_upload_calls += 1
            build_id = str(req.payload["build_id"])
            drive_mount_dir = Path(str(req.payload["drive_mount_dir"]))
            archive_path = builds_dir / f"{build_id}.tar.gz"
            meta_path = builds_dir / f"{build_id}.metadata.json"
            metadata = CacheEntryMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
            try:
                drive_res = copy_build_to_drive(
                    archive_path,
                    metadata,
                    drive_mount_dir=drive_mount_dir,
                )
            except DriveUploadError as exc:
                return ControlResponse(
                    request_id=req.request_id,
                    ok=False,
                    error_category=exc.category.value,
                    error_message=exc.summary,
                )
            return ControlResponse(
                request_id=req.request_id,
                ok=True,
                data=drive_res.model_dump(mode="json"),
            )

        if req.action == ControlAction.SHUTDOWN:
            shutdown_event.set()
            return ControlResponse(
                request_id=req.request_id,
                ok=True,
                data={"shutting_down": True},
            )

        return ControlResponse(
            request_id=req.request_id,
            ok=False,
            error_category="invalid_input",
            error_message=f"Unsupported action: {req.action}",
        )

    server = AgentHttpsServer(
        control_secret=secret,
        builds_dir=builds_dir,
        cert_path=cert_path,
        key_path=key_path,
        control_handler=_control_handler,
        host="127.0.0.1",
        port=0,
    )
    with server:
        client = AgentHttpsClient(
            port=server.port,
            control_secret=secret,
            server_cert_pem=cert_pem,
            host="127.0.0.1",
        )
        harness = IntegratedAgentHarness(
            server=server,
            client=client,
            cert_pem=cert_pem,
            control_secret=secret,
            work_dir=work_dir,
            builds_dir=builds_dir,
            runtime_info=runtime_info or _make_runtime_info(),
            fake_runner=fake_runner,
        )
        holder["harness"] = harness
        yield harness


# ---------------------------------------------------------------------------
# 1. Agent deployment & pre-execution hash/version gate
# ---------------------------------------------------------------------------


def test_agent_deployer_matching_sha256_and_versions_passes(tmp_path: Path) -> None:
    """Real `AgentDeployer` + `build_agent_bundle` passes when SHA-256 and versions match."""
    adapter = FakeColabAdapter(tmp_path / "remote")
    deployer = AgentDeployer()

    manifest = deployer.deploy_and_verify(
        adapter,
        "localcolab-t4",
        work_dir=tmp_path / "bundle_out",
    )

    _, expected = build_agent_bundle(tmp_path / "bundle_check")
    assert manifest.sha256 == expected.sha256
    assert manifest.agent_version == expected.agent_version
    assert manifest.protocol_version == PROTOCOL_VERSION
    assert len(adapter.uploaded_files) == 1
    assert len(adapter.exec_calls) == 2
    assert adapter.removed_files == []


def test_agent_deployer_mismatched_sha256_removes_remote_file_and_fails(tmp_path: Path) -> None:
    """Corrupted remote bundle fails SHA-256 gate, deletes remote file, and raises."""
    adapter = FakeColabAdapter(tmp_path / "remote", corrupt_upload_byte=True)
    deployer = AgentDeployer()

    with pytest.raises(AgentMismatchError) as exc_info:
        deployer.deploy_and_verify(
            adapter,
            "localcolab-t4",
            work_dir=tmp_path / "bundle_out",
        )

    assert len(adapter.removed_files) == 1
    remote_path = adapter.removed_files[0][1]
    assert not adapter._map_remote(remote_path).exists()
    assert "Removed unverified remote artifact" in (exc_info.value.recovery_attempted or "")


def test_agent_deployer_mismatched_agent_version_removes_remote_file_and_fails(
    tmp_path: Path,
) -> None:
    """Mismatched `agent_version` fails pre-execution gate, removes remote file, and raises."""
    _, expected = build_agent_bundle(tmp_path / "expected_bundle")
    bad_stdout = json.dumps(
        {
            "sha256": expected.sha256,
            "agent_version": "0.0.0-mismatched",
            "protocol_version": PROTOCOL_VERSION,
        }
    )
    adapter = FakeColabAdapter(tmp_path / "remote", override_verify_stdout=bad_stdout)
    deployer = AgentDeployer()

    with pytest.raises(AgentMismatchError) as exc_info:
        deployer.deploy_and_verify(
            adapter,
            "localcolab-t4",
            work_dir=tmp_path / "bundle_out",
        )

    assert "agent_version" in (exc_info.value.cause or "")
    assert len(adapter.removed_files) == 1
    remote_path = adapter.removed_files[0][1]
    assert not adapter._map_remote(remote_path).exists()


# ---------------------------------------------------------------------------
# 2. First-use build, streaming HTTPS, local cache, CLI verify, and reuse
# ---------------------------------------------------------------------------


def test_first_use_build_caching_cli_verify_and_cached_reuse_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full end-to-end flow: build -> HTTPS download -> cache -> CLI list/verify -> reuse."""
    cache_dir = tmp_path / "cache"
    staging_dir = tmp_path / "staging"
    cache_store = BuildCacheStore(cache_dir)
    orchestrator = BuildCacheOrchestrator(cache_store)
    adapter = FakeColabAdapter(tmp_path / "remote")
    deployer = AgentDeployer()

    monkeypatch.setenv("LOCALCOLAB_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("LOCALCOLAB_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("LOCALCOLAB_LOG_DIR", str(tmp_path / "logs"))
    cli_runner = CliRunner()

    with _running_integrated_agent(tmp_path) as harness:
        # Phase A: First-use build -> HTTPS download -> SHA-256 verification -> local cache storage.
        first = orchestrator.prepare_llama_build(
            "localcolab-t4",
            adapter=adapter,
            deployer=deployer,
            agent_client=harness.client,
            staging_dir=staging_dir,
        )
        assert first.reused_cache is False
        assert harness.build_calls == 1
        assert harness.verify_cached_calls == 0

        # Verify 0o700 directory and 0o600 file permissions on local cache.
        build_dir = cache_dir / "builds" / first.entry.build_id
        archive_path = cache_store.archive_path_for(first.entry)
        metadata_path = build_dir / "metadata.json"
        assert stat.S_IMODE(cache_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(build_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(archive_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(metadata_path.stat().st_mode) == 0o600

        # Verify real `localcolab cache list` and `localcolab cache verify` CLI commands pass.
        list_res = cli_runner.invoke(app, ["cache", "list"])
        assert list_res.exit_code == 0, list_res.output
        assert first.entry.build_id in list_res.output
        assert "Tesla T4" in list_res.output

        verify_res = cli_runner.invoke(app, ["cache", "verify"])
        assert verify_res.exit_code == 0, verify_res.output
        assert f"PASS  {first.entry.build_id}" in verify_res.output

        # Phase B: Second session on matching runtime reuses cached build without rebuild!
        # Remove the remote archive first to prove it is re-uploaded over HTTPS from local cache.
        (harness.builds_dir / f"{first.entry.build_id}.tar.gz").unlink()

        second = orchestrator.prepare_llama_build(
            "localcolab-t4-reuse",
            adapter=adapter,
            deployer=deployer,
            agent_client=harness.client,
            staging_dir=staging_dir,
        )
        assert second.reused_cache is True
        assert second.entry.build_id == first.entry.build_id
        assert harness.build_calls == 1  # No rebuild occurred
        assert harness.verify_cached_calls == 1  # Remote verify_and_smoke_test_archive passed


# ---------------------------------------------------------------------------
# 3. Corrupted local cache detection, refusal to execute, rebuild & CLI fail
# ---------------------------------------------------------------------------


def test_corrupted_local_cache_detected_never_executed_and_rebuilt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tampered cached archive fails CLI verify, is never executed, and triggers clean rebuild."""
    cache_dir = tmp_path / "cache"
    staging_dir = tmp_path / "staging"
    cache_store = BuildCacheStore(cache_dir)
    orchestrator = BuildCacheOrchestrator(cache_store)
    adapter = FakeColabAdapter(tmp_path / "remote")
    deployer = AgentDeployer()

    monkeypatch.setenv("LOCALCOLAB_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("LOCALCOLAB_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("LOCALCOLAB_LOG_DIR", str(tmp_path / "logs"))
    cli_runner = CliRunner()

    with _running_integrated_agent(tmp_path) as harness:
        initial = orchestrator.prepare_llama_build(
            "localcolab-t4",
            adapter=adapter,
            deployer=deployer,
            agent_client=harness.client,
            staging_dir=staging_dir,
        )
        assert harness.build_calls == 1

        # Tamper a byte inside the locally cached archive.
        cached_archive = cache_store.archive_path_for(initial.entry)
        tampered = bytearray(cached_archive.read_bytes())
        tampered[len(tampered) // 2] ^= 0xFF
        cached_archive.write_bytes(bytes(tampered))

        # `localcolab cache verify` must exit non-zero and explain the failure.
        verify_fail = cli_runner.invoke(app, ["cache", "verify"])
        assert verify_fail.exit_code != 0
        assert f"FAIL  {initial.entry.build_id}" in verify_fail.output
        assert "SHA-256 mismatch" in verify_fail.output

        # With allow_rebuild=False, orchestrator fails closed and NEVER executes the binary.
        with pytest.raises(CacheCorruptError) as exc_info:
            orchestrator.prepare_llama_build(
                "localcolab-t4-norebuild",
                adapter=adapter,
                deployer=deployer,
                agent_client=harness.client,
                staging_dir=staging_dir,
                allow_rebuild=False,
            )
        assert "corrupted" in (exc_info.value.cause or "").lower()
        assert harness.verify_cached_calls == 0

        # With allow_rebuild=True, orchestrator explains skip, never executes, and rebuilds cleanly.
        rebuilt = orchestrator.prepare_llama_build(
            "localcolab-t4-rebuild",
            adapter=adapter,
            deployer=deployer,
            agent_client=harness.client,
            staging_dir=staging_dir,
            allow_rebuild=True,
        )
        assert rebuilt.reused_cache is False
        assert harness.verify_cached_calls == 0
        assert harness.build_calls == 2
        assert any("corrupted" in note.lower() for note in rebuilt.notes)

        # After clean rebuild, `localcolab cache verify` passes again.
        verify_ok = cli_runner.invoke(app, ["cache", "verify"])
        assert verify_ok.exit_code == 0, verify_ok.output
        assert f"PASS  {rebuilt.entry.build_id}" in verify_ok.output


# ---------------------------------------------------------------------------
# 4. Incompatible GPU arch / CUDA / llama.cpp revision / build_profile_version
# ---------------------------------------------------------------------------


def _store_synthetic_build(
    cache_store: BuildCacheStore,
    tmp_path: Path,
    *,
    build_id: str,
    profile: BuildProfile,
    created_at: datetime,
    seed_on_disk: bool = False,
) -> CacheEntryMetadata:
    import shutil

    bin_dir = tmp_path / f"synth_{build_id}" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    binary = bin_dir / "llama-server"
    binary.write_bytes(f"#!/bin/sh\necho {build_id}\n".encode())
    binary.chmod(0o755)
    out_archive = tmp_path / f"synth_{build_id}" / "build.tar.gz"
    archive_path, meta = package_llama_build(
        bin_dir,
        out_archive,
        build_id=build_id,
        profile=profile,
        smoke_test_passed=True,
        created_at=created_at,
    )
    if seed_on_disk:
        build_dir = cache_store.builds_dir / build_id
        build_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(archive_path, build_dir / meta.archive_filename)
        (build_dir / "metadata.json").write_text(meta.model_dump_json(indent=2), encoding="utf-8")
        return meta
    return cache_store.store_build(archive_path, meta)


def test_incompatible_gpu_arch_and_cuda_triggers_rebuild(tmp_path: Path) -> None:
    """Cached T4/CUDA-12.4 build is NOT reused on L4 (`sm89`) or older CUDA (`12.2`)."""
    cache_store = BuildCacheStore(tmp_path / "cache")
    orchestrator = BuildCacheOrchestrator(cache_store)
    adapter = FakeColabAdapter(tmp_path / "remote")
    deployer = AgentDeployer()

    with _running_integrated_agent(tmp_path, runtime_info=_make_runtime_info()) as harness:
        # Build for T4 (sm75, CUDA 12.4)
        t4_res = orchestrator.prepare_llama_build(
            "localcolab-t4",
            adapter=adapter,
            deployer=deployer,
            agent_client=harness.client,
            staging_dir=tmp_path / "staging",
        )
        assert t4_res.reused_cache is False
        assert harness.build_calls == 1

        # Switch runtime to L4 (sm89, CC 8.9, CUDA 12.4) -> T4 build is incompatible, rebuilds.
        harness.runtime_info = _make_runtime_info(
            gpu_name="NVIDIA L4",
            gpu_compute_capability="8.9",
            cuda_arch="89",
            cuda_version="12.4",
        )
        l4_res = orchestrator.prepare_llama_build(
            "localcolab-l4",
            adapter=adapter,
            deployer=deployer,
            agent_client=harness.client,
            staging_dir=tmp_path / "staging",
        )
        assert l4_res.reused_cache is False
        assert harness.build_calls == 2
        assert harness.verify_cached_calls == 0
        assert any("cuda_arch mismatch" in note for note in l4_res.notes)

        # Switch runtime to T4 with older CUDA minor (12.2 < 12.4) -> incompatible, rebuilds.
        harness.runtime_info = _make_runtime_info(
            gpu_name="Tesla T4",
            gpu_compute_capability="7.5",
            cuda_arch="75",
            cuda_version="12.2",
        )
        cuda_res = orchestrator.prepare_llama_build(
            "localcolab-t4-cuda122",
            adapter=adapter,
            deployer=deployer,
            agent_client=harness.client,
            staging_dir=tmp_path / "staging",
        )
        assert cuda_res.reused_cache is False
        assert harness.build_calls == 3
        assert harness.verify_cached_calls == 0
        assert any("CUDA minor version" in note for note in cuda_res.notes)


def test_incompatible_commit_and_profile_version_falls_back_to_compatible_build(
    tmp_path: Path,
) -> None:
    """Stale llama.cpp commit or build_profile_version is skipped in favor of compatible build."""
    cache_store = BuildCacheStore(tmp_path / "cache")
    orchestrator = BuildCacheOrchestrator(cache_store)
    adapter = FakeColabAdapter(tmp_path / "remote")
    deployer = AgentDeployer()
    now = datetime.now(UTC)

    # Older compatible build
    compatible_entry = _store_synthetic_build(
        cache_store,
        tmp_path,
        build_id="llama-compatible-t4",
        profile=BuildProfile(
            build_profile_version=BUILD_PROFILE_VERSION,
            llama_cpp_commit=PINNED_LLAMA_CPP_COMMIT,
            gpu_name="Tesla T4",
            gpu_compute_capability="7.5",
            cuda_arch="75",
            cuda_version="12.4",
            driver_version="550.54.15",
            glibc_version="2.35",
        ),
        created_at=now - timedelta(hours=2),
    )

    # Newer build with wrong llama.cpp commit (seeded directly on disk as legacy/stale entry)
    _store_synthetic_build(
        cache_store,
        tmp_path,
        build_id="llama-wrong-commit",
        profile=BuildProfile(
            build_profile_version=BUILD_PROFILE_VERSION,
            llama_cpp_commit="0" * 40,
            gpu_name="Tesla T4",
            gpu_compute_capability="7.5",
            cuda_arch="75",
            cuda_version="12.4",
            driver_version="550.54.15",
            glibc_version="2.35",
        ),
        created_at=now - timedelta(hours=1),
        seed_on_disk=True,
    )

    # Newest build with wrong build_profile_version (seeded directly on disk as legacy/stale entry)
    _store_synthetic_build(
        cache_store,
        tmp_path,
        build_id="llama-wrong-profile-ver",
        profile=BuildProfile(
            build_profile_version=BUILD_PROFILE_VERSION + 99,
            llama_cpp_commit=PINNED_LLAMA_CPP_COMMIT,
            gpu_name="Tesla T4",
            gpu_compute_capability="7.5",
            cuda_arch="75",
            cuda_version="12.4",
            driver_version="550.54.15",
            glibc_version="2.35",
        ),
        created_at=now,
        seed_on_disk=True,
    )

    with _running_integrated_agent(tmp_path, runtime_info=_make_runtime_info()) as harness:
        res = orchestrator.prepare_llama_build(
            "localcolab-t4-fallback",
            adapter=adapter,
            deployer=deployer,
            agent_client=harness.client,
            staging_dir=tmp_path / "staging",
            allow_rebuild=False,
        )
        assert res.reused_cache is True
        assert res.entry.build_id == compatible_entry.build_id
        assert harness.build_calls == 0
        assert harness.verify_cached_calls == 1


# ---------------------------------------------------------------------------
# 5. Auth (HTTP 401) & unknown protocol version ("99.0") fail closed
# ---------------------------------------------------------------------------


def test_wrong_control_secret_returns_401_and_unknown_protocol_fails_closed(
    tmp_path: Path,
) -> None:
    """Wrong control secret raises 401 `AgentMismatchError`; protocol '99.0' fails closed."""
    with _running_integrated_agent(tmp_path) as harness:
        bad_client = AgentHttpsClient(
            port=harness.server.port,
            control_secret="wrong-secret-value",
            server_cert_pem=harness.cert_pem,
            host="127.0.0.1",
        )
        with pytest.raises(AgentMismatchError, match="401"):
            bad_client.health()

        with pytest.raises(AgentMismatchError, match="401"):
            bad_client.inspect_runtime()

        # Send raw HTTPS POST with unknown protocol_version="99.0" to /v1/control.
        ssl_ctx = ssl.create_default_context(cadata=harness.cert_pem)
        conn = http.client.HTTPSConnection("127.0.0.1", harness.server.port, context=ssl_ctx)
        try:
            payload = json.dumps(
                {
                    "protocol_version": "99.0",
                    "request_id": "req-99",
                    "action": "health",
                    "payload": {},
                }
            ).encode("utf-8")
            conn.request(
                "POST",
                "/v1/control",
                body=payload,
                headers={
                    CONTROL_SECRET_HEADER: harness.control_secret,
                    "Content-Type": "application/json",
                    "Content-Length": str(len(payload)),
                },
            )
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
        finally:
            conn.close()

        assert resp.status == 400
        assert body["error_category"] == "agent_mismatch"
        assert "99.0" in body["error_message"]

    # Direct protocol parsers also fail closed on unknown version "99.0".
    with pytest.raises(AgentMismatchError):
        parse_control_request(
            {"protocol_version": "99.0", "request_id": "r1", "action": "health", "payload": {}}
        )
    with pytest.raises(AgentMismatchError):
        parse_control_response({"protocol_version": "99.0", "request_id": "r1", "ok": True})


# ---------------------------------------------------------------------------
# 6. Optional Google Drive upload: explicit skip, verified copy, tampered copy
# ---------------------------------------------------------------------------


def test_optional_google_drive_skip_verified_upload_and_tampered_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drive skip succeeds cleanly; verified copy records metadata; tampered copy fails."""
    cache_dir = tmp_path / "cache"
    cache_store = BuildCacheStore(cache_dir)
    orchestrator = BuildCacheOrchestrator(cache_store)
    adapter = FakeColabAdapter(tmp_path / "remote")
    deployer = AgentDeployer()

    # A. Explicit skip via orchestrator and CLI never touches Drive.
    skip_res = orchestrator.upload_build_to_drive("any-build-id", skip=True)
    assert skip_res.skipped is True
    assert skip_res.uploaded is False
    assert adapter.mounted_drives == []

    monkeypatch.setenv("LOCALCOLAB_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("LOCALCOLAB_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("LOCALCOLAB_LOG_DIR", str(tmp_path / "logs"))
    cli_res = CliRunner().invoke(app, ["cache", "upload-drive", "--skip"])
    assert cli_res.exit_code == 0, cli_res.output
    assert "Skipped Google Drive upload" in cli_res.output

    # B. Verified Drive copy via orchestrator + real HTTPS + real copy_build_to_drive.
    fake_drive_mount = tmp_path / "fake_drive"
    (fake_drive_mount / "MyDrive").mkdir(parents=True, exist_ok=True)

    with _running_integrated_agent(tmp_path) as harness:
        built = orchestrator.prepare_llama_build(
            "localcolab-t4",
            adapter=adapter,
            deployer=deployer,
            agent_client=harness.client,
            staging_dir=tmp_path / "staging",
        )
        build_id = built.entry.build_id

        drive_res = orchestrator.upload_build_to_drive(
            build_id,
            confirmed=True,
            session_name="localcolab-t4",
            adapter=adapter,
            agent_client=harness.client,
            drive_mount_dir=str(fake_drive_mount),
        )
        assert drive_res.uploaded is True
        assert drive_res.verified is True
        assert drive_res.sha256 == built.entry.archive_sha256
        assert drive_res.remote_path is not None
        assert Path(drive_res.remote_path).is_file()
        assert (Path(drive_res.remote_path).parent / "metadata.json").is_file()
        assert adapter.mounted_drives == [("localcolab-t4", str(fake_drive_mount))]

        # Verify local cache metadata recorded the Drive path and SHA-256.
        updated = cache_store.get_build(build_id)
        assert updated is not None
        assert updated.drive_remote_path == drive_res.remote_path
        assert updated.drive_sha256 == built.entry.archive_sha256

        # C. Tampered Drive copy (mismatched expected SHA-256) raises DriveUploadError
        #    and removes the unverified destination file.
        tampered_drive_mount = tmp_path / "tampered_drive"
        (tampered_drive_mount / "MyDrive").mkdir(parents=True, exist_ok=True)
        bad_meta = built.entry.model_copy(update={"archive_sha256": "0" * 64})
        source_archive = cache_store.archive_path_for(built.entry)

        with pytest.raises(DriveUploadError, match="SHA-256"):
            copy_build_to_drive(
                source_archive,
                bad_meta,
                drive_mount_dir=tampered_drive_mount,
            )

        dest_archive = (
            tampered_drive_mount / "MyDrive" / "LocalColab" / "builds" / build_id / "build.tar.gz"
        )
        assert not dest_archive.exists()
