"""Unit tests for Phase 2 build/cache/Drive orchestration."""

from __future__ import annotations

import hashlib
import io
import shutil
import tarfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from localcolab.build_orchestrator import BuildCacheOrchestrator
from localcolab.cache import BuildCacheStore, compute_file_sha256
from localcolab.errors import AgentMismatchError, CacheCorruptError, DriveUploadError
from localcolab.protocol import (
    BUILD_PROFILE_VERSION,
    PINNED_LLAMA_CPP_COMMIT,
    AgentArtifactManifest,
    BuildProfile,
    CacheEntryMetadata,
    DriveTransferResult,
    RemoteSmokeTestResult,
    RuntimeEnvironmentInfo,
)


def _create_valid_build(
    tmp_path: Path,
    *,
    build_id: str,
    binary_bytes: bytes = b"llama-server-elf",
    created_at: datetime | None = None,
    profile_overrides: dict[str, object] | None = None,
    smoke_test_passed: bool = True,
) -> tuple[Path, CacheEntryMetadata]:
    archive_path = tmp_path / f"{build_id}.tar.gz"
    defaults: dict[str, object] = {
        "build_profile_version": BUILD_PROFILE_VERSION,
        "llama_cpp_commit": PINNED_LLAMA_CPP_COMMIT,
        "gpu_name": "Tesla T4",
        "gpu_compute_capability": "7.5",
        "cuda_arch": "75",
        "cuda_version": "12.2",
        "driver_version": "550.54.15",
        "glibc_version": "2.35",
    }
    defaults.update(profile_overrides or {})
    embedded = CacheEntryMetadata(
        build_id=build_id,
        created_at=created_at or datetime.now(UTC),
        archive_filename="build.tar.gz",
        archive_sha256="",
        archive_size_bytes=0,
        binary_sha256=hashlib.sha256(binary_bytes).hexdigest(),
        profile=BuildProfile.model_validate(defaults),
        smoke_test_passed=smoke_test_passed,
    )
    meta_bytes = embedded.model_dump_json(indent=2).encode("utf-8")
    with tarfile.open(archive_path, "w:gz") as tar:
        info = tarfile.TarInfo(name="bin/llama-server")
        info.size = len(binary_bytes)
        info.mode = 0o755
        tar.addfile(info, io.BytesIO(binary_bytes))
        meta_info = tarfile.TarInfo(name="metadata.json")
        meta_info.size = len(meta_bytes)
        meta_info.mode = 0o644
        tar.addfile(meta_info, io.BytesIO(meta_bytes))
    meta = embedded.model_copy(
        update={
            "archive_sha256": compute_file_sha256(archive_path),
            "archive_size_bytes": archive_path.stat().st_size,
        }
    )
    return archive_path, meta


def _make_runtime() -> RuntimeEnvironmentInfo:
    return RuntimeEnvironmentInfo(
        gpu_name="Tesla T4",
        gpu_compute_capability="7.5",
        cuda_arch="75",
        vram_total_mib=15360,
        vram_free_mib=15000,
        driver_version="550.54.15",
        cuda_version="12.4",
        glibc_version="2.35",
    )


def _make_manifest() -> AgentArtifactManifest:
    return AgentArtifactManifest(
        agent_version="0.1.0",
        filename="localcolab-agent-0.1.0.tar.gz",
        sha256="a" * 64,
        size_bytes=1024,
        files=["agent.py"],
    )


class FakeAdapter:
    def __init__(self) -> None:
        self.mounted_drives: list[tuple[str, str]] = []

    def mount_drive(
        self,
        session_name: str,
        mount_path: str = "/content/drive",
        *,
        timeout: float = 600.0,
    ) -> None:
        self.mounted_drives.append((session_name, mount_path))


class FakeDeployer:
    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[str] = []

    def deploy_and_verify(
        self,
        adapter: Any,
        session_name: str,
    ) -> AgentArtifactManifest:
        self.calls.append(session_name)
        if self.error is not None:
            raise self.error
        return _make_manifest()


class FakeAgentClient:
    def __init__(
        self,
        *,
        runtime_info: RuntimeEnvironmentInfo | None = None,
        smoke_results: dict[str, RemoteSmokeTestResult] | None = None,
        built_archive: tuple[Path, CacheEntryMetadata] | None = None,
        drive_result: DriveTransferResult | None = None,
    ) -> None:
        self.runtime_info = runtime_info or _make_runtime()
        self.smoke_results = smoke_results or {}
        self.built_archive = built_archive
        self.drive_result = drive_result

        self.uploaded_builds: list[str] = []
        self.verified_builds: list[str] = []
        self.build_llama_calls = 0
        self.downloaded_builds: list[str] = []
        self.drive_upload_calls: list[tuple[str, str, str]] = []

    def health(self) -> dict[str, Any]:
        return {"ok": True}

    def inspect_runtime(self) -> RuntimeEnvironmentInfo:
        return self.runtime_info

    def build_llama(self, *, work_dir: str | None = None) -> CacheEntryMetadata:
        self.build_llama_calls += 1
        assert self.built_archive is not None
        return self.built_archive[1]

    def verify_cached_build(
        self,
        build_id: str,
        *,
        expected_archive_sha256: str,
        expected_binary_sha256: str,
    ) -> RemoteSmokeTestResult:
        self.verified_builds.append(build_id)
        if build_id in self.smoke_results:
            return self.smoke_results[build_id]
        return RemoteSmokeTestResult(
            passed=True,
            binary_sha256=expected_binary_sha256,
            version_output="llama-server v1.1.1",
        )

    def download_build(
        self,
        build_id: str,
        dest_path: Path,
        *,
        expected_sha256: str,
    ) -> Path:
        self.downloaded_builds.append(build_id)
        assert self.built_archive is not None
        shutil.copyfile(self.built_archive[0], dest_path)
        return dest_path

    def upload_build(
        self,
        build_id: str,
        archive_path: Path,
        *,
        expected_sha256: str,
    ) -> None:
        self.uploaded_builds.append(build_id)

    def upload_to_drive(
        self,
        build_id: str,
        *,
        expected_sha256: str,
        drive_mount_dir: str = "/content/drive",
    ) -> DriveTransferResult:
        self.drive_upload_calls.append((build_id, expected_sha256, drive_mount_dir))
        if self.drive_result is not None:
            return self.drive_result
        return DriveTransferResult(
            build_id=build_id,
            skipped=False,
            uploaded=True,
            remote_path=f"{drive_mount_dir}/MyDrive/localcolab/{build_id}.tar.gz",
            sha256=expected_sha256,
            verified=True,
            message="Uploaded and verified.",
        )

    def shutdown(self) -> None:
        pass


class TestBuildCacheOrchestratorPrepare:
    def test_agent_mismatch_stops_immediately(self, tmp_path: Path) -> None:
        store = BuildCacheStore(tmp_path / "cache")
        orch = BuildCacheOrchestrator(store)
        adapter = FakeAdapter()
        deployer = FakeDeployer(error=AgentMismatchError("Agent hash mismatch"))
        client = FakeAgentClient()

        with pytest.raises(AgentMismatchError):
            orch.prepare_llama_build(
                "lc-test",
                adapter=adapter,  # type: ignore[arg-type]
                deployer=deployer,
                agent_client=client,
                staging_dir=tmp_path / "staging",
            )
        assert client.uploaded_builds == []
        assert client.build_llama_calls == 0

    def test_reuses_verified_compatible_cached_build(self, tmp_path: Path) -> None:
        store = BuildCacheStore(tmp_path / "cache")
        archive, meta = _create_valid_build(tmp_path, build_id="t4-good")
        store.store_build(archive, meta)

        orch = BuildCacheOrchestrator(store)
        client = FakeAgentClient()
        res = orch.prepare_llama_build(
            "lc-test",
            adapter=FakeAdapter(),  # type: ignore[arg-type]
            deployer=FakeDeployer(),
            agent_client=client,
            staging_dir=tmp_path / "staging",
        )
        assert res.reused_cache is True
        assert res.entry.build_id == "t4-good"
        assert client.uploaded_builds == ["t4-good"]
        assert client.verified_builds == ["t4-good"]
        assert client.build_llama_calls == 0

    def test_skips_incompatible_and_corrupted_builds_and_uses_second_compatible(
        self, tmp_path: Path
    ) -> None:
        store = BuildCacheStore(tmp_path / "cache")
        now = datetime.now(UTC)

        # Incompatible build (wrong GPU)
        a_incompat, m_incompat = _create_valid_build(
            tmp_path,
            build_id="a100-build",
            created_at=now,
            profile_overrides={"cuda_arch": "80", "gpu_compute_capability": "8.0"},
        )
        # Newest compatible build — will be tampered on disk locally
        a_corrupt, m_corrupt = _create_valid_build(
            tmp_path,
            build_id="t4-corrupt",
            created_at=now - timedelta(minutes=5),
        )
        # Second compatible build — fails remote smoke test (missing shared lib)
        a_remote_fail, m_remote_fail = _create_valid_build(
            tmp_path,
            build_id="t4-missing-lib",
            created_at=now - timedelta(minutes=10),
        )
        # Third compatible build — completely valid
        a_good, m_good = _create_valid_build(
            tmp_path,
            build_id="t4-fallback-good",
            created_at=now - timedelta(minutes=15),
        )

        store.store_build(a_incompat, m_incompat)
        store.store_build(a_corrupt, m_corrupt)
        store.store_build(a_remote_fail, m_remote_fail)
        store.store_build(a_good, m_good)

        # Tamper with t4-corrupt archive on disk after storing
        (store.builds_dir / "t4-corrupt" / "build.tar.gz").write_bytes(b"tampered")

        client = FakeAgentClient(
            smoke_results={
                "t4-missing-lib": RemoteSmokeTestResult(
                    passed=False,
                    missing_shared_libs=["libcublas.so.12"],
                    error="ldd check failed",
                ),
            }
        )

        orch = BuildCacheOrchestrator(store)
        res = orch.prepare_llama_build(
            "lc-test",
            adapter=FakeAdapter(),  # type: ignore[arg-type]
            deployer=FakeDeployer(),
            agent_client=client,
            staging_dir=tmp_path / "staging",
        )

        assert res.reused_cache is True
        assert res.entry.build_id == "t4-fallback-good"
        # Incompatible and locally corrupt builds were NEVER uploaded or executed
        assert "a100-build" not in client.uploaded_builds
        assert "t4-corrupt" not in client.uploaded_builds
        assert client.uploaded_builds == ["t4-missing-lib", "t4-fallback-good"]
        assert any("t4-corrupt" in note and "corrupted" in note for note in res.notes)
        assert any("libcublas.so.12" in note for note in res.notes)

    def test_falls_back_to_colab_rebuild_and_cleans_staging(self, tmp_path: Path) -> None:
        store = BuildCacheStore(tmp_path / "cache")
        built_archive, built_meta = _create_valid_build(tmp_path, build_id="t4-fresh-build")

        client = FakeAgentClient(built_archive=(built_archive, built_meta))
        staging_dir = tmp_path / "staging"
        orch = BuildCacheOrchestrator(store)

        res = orch.prepare_llama_build(
            "lc-test",
            adapter=FakeAdapter(),  # type: ignore[arg-type]
            deployer=FakeDeployer(),
            agent_client=client,
            staging_dir=staging_dir,
        )

        assert res.reused_cache is False
        assert res.entry.build_id == "t4-fresh-build"
        assert res.entry.verified_at is not None
        assert client.build_llama_calls == 1
        assert client.downloaded_builds == ["t4-fresh-build"]
        assert store.verify_build("t4-fresh-build").valid is True
        # Staged file must be cleaned up
        assert list(staging_dir.iterdir()) == []

    def test_raises_when_no_cache_and_rebuild_disabled(self, tmp_path: Path) -> None:
        store = BuildCacheStore(tmp_path / "cache")
        orch = BuildCacheOrchestrator(store)
        with pytest.raises(CacheCorruptError):
            orch.prepare_llama_build(
                "lc-test",
                adapter=FakeAdapter(),  # type: ignore[arg-type]
                deployer=FakeDeployer(),
                agent_client=FakeAgentClient(),
                staging_dir=tmp_path / "staging",
                allow_rebuild=False,
            )


class TestBuildCacheOrchestratorDriveUpload:
    def test_skip_path_returns_immediately_without_touching_drive(self, tmp_path: Path) -> None:
        store = BuildCacheStore(tmp_path / "cache")
        orch = BuildCacheOrchestrator(store)
        adapter = FakeAdapter()
        client = FakeAgentClient()

        result = orch.upload_build_to_drive(
            "any-build",
            skip=True,
            adapter=adapter,  # type: ignore[arg-type]
            agent_client=client,
        )
        assert result.skipped is True
        assert result.uploaded is False
        assert result.verified is False
        assert adapter.mounted_drives == []
        assert client.drive_upload_calls == []

    def test_unconfirmed_upload_refused(self, tmp_path: Path) -> None:
        store = BuildCacheStore(tmp_path / "cache")
        orch = BuildCacheOrchestrator(store)
        with pytest.raises(DriveUploadError, match="confirmation"):
            orch.upload_build_to_drive("any-build", skip=False, confirmed=False)

    def test_corrupt_or_missing_local_build_refused(self, tmp_path: Path) -> None:
        store = BuildCacheStore(tmp_path / "cache")
        orch = BuildCacheOrchestrator(store)
        with pytest.raises(CacheCorruptError):
            orch.upload_build_to_drive(
                "missing-build",
                confirmed=True,
                session_name="lc-test",
                adapter=FakeAdapter(),  # type: ignore[arg-type]
                agent_client=FakeAgentClient(),
            )

    def test_missing_active_session_refused(self, tmp_path: Path) -> None:
        store = BuildCacheStore(tmp_path / "cache")
        archive, meta = _create_valid_build(tmp_path, build_id="drive-ok")
        store.store_build(archive, meta)
        orch = BuildCacheOrchestrator(store)

        with pytest.raises(DriveUploadError, match="active Colab session"):
            orch.upload_build_to_drive("drive-ok", confirmed=True)

    def test_drive_upload_verified_and_recorded(self, tmp_path: Path) -> None:
        store = BuildCacheStore(tmp_path / "cache")
        archive, meta = _create_valid_build(tmp_path, build_id="drive-ok")
        store.store_build(archive, meta)

        adapter = FakeAdapter()
        client = FakeAgentClient()
        orch = BuildCacheOrchestrator(store)

        result = orch.upload_build_to_drive(
            "drive-ok",
            confirmed=True,
            session_name="lc-test",
            adapter=adapter,  # type: ignore[arg-type]
            agent_client=client,
        )
        assert result.uploaded is True
        assert result.verified is True
        assert result.sha256 == meta.archive_sha256
        assert adapter.mounted_drives == [("lc-test", "/content/drive")]
        assert client.uploaded_builds == ["drive-ok"]

        stored = store.get_build("drive-ok")
        assert stored is not None
        assert stored.drive_remote_path == result.remote_path
        assert stored.drive_sha256 == meta.archive_sha256

    def test_drive_upload_hash_mismatch_rejected(self, tmp_path: Path) -> None:
        store = BuildCacheStore(tmp_path / "cache")
        archive, meta = _create_valid_build(tmp_path, build_id="drive-bad-hash")
        store.store_build(archive, meta)

        bad_drive_result = DriveTransferResult(
            build_id="drive-bad-hash",
            skipped=False,
            uploaded=True,
            remote_path="/content/drive/MyDrive/localcolab/drive-bad-hash.tar.gz",
            sha256="0" * 64,
            verified=True,
            message="Mismatch",
        )
        orch = BuildCacheOrchestrator(store)
        with pytest.raises(DriveUploadError, match="SHA-256 verification failed"):
            orch.upload_build_to_drive(
                "drive-bad-hash",
                confirmed=True,
                session_name="lc-test",
                adapter=FakeAdapter(),  # type: ignore[arg-type]
                agent_client=FakeAgentClient(drive_result=bad_drive_result),
            )

        stored = store.get_build("drive-bad-hash")
        assert stored is not None
        assert stored.drive_remote_path is None
        assert stored.drive_sha256 is None
