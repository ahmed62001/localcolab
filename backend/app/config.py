from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    app_name: str = "LocalColab"
    host: str = os.getenv("LOCALCOLAB_HOST", "127.0.0.1")
    port: int = 8765
    public_port: int = int(os.getenv("LOCALCOLAB_PUBLIC_PORT", "8765"))
    data_dir: Path = Path(os.getenv("LOCALCOLAB_DATA_DIR", "/data"))
    cache_dir: Path = Path(os.getenv("LOCALCOLAB_CACHE_DIR", "/cache"))
    home_dir: Path = Path(os.getenv("HOME", "/home/localcolab"))
    colab_config: Path = Path(
        os.getenv("COLAB_CONFIG_PATH", "/home/localcolab/.config/colab-cli/sessions.json")
    )
    local_api_host: str = "127.0.0.1"
    local_api_port: int = int(os.getenv("LOCALCOLAB_API_PORT", "18650"))
    remote_api_host: str = "127.0.0.1"
    remote_api_port: int = 8000
    request_timeout_seconds: float = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "600"))
    max_request_bytes: int = int(os.getenv("MAX_REQUEST_BYTES", str(20 * 1024 * 1024)))
    max_image_bytes: int = int(os.getenv("MAX_IMAGE_BYTES", str(8 * 1024 * 1024)))
    max_images_per_request: int = int(os.getenv("MAX_IMAGES_PER_REQUEST", "8"))
    idle_warning_minutes: int = int(os.getenv("IDLE_WARNING_MINUTES", "20"))
    cli_binary: str = os.getenv("COLAB_CLI_BINARY", "colab")
    gpu_tier_attempts: str = os.getenv("LOCALCOLAB_GPU_TRIES", "A100,L4,T4")

    @property
    def state_file(self) -> Path:
        return self.data_dir / "state.json"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def build_cache(self) -> Path:
        return self.cache_dir / "llama-build.tar.gz"

    @property
    def build_cache_metadata(self) -> Path:
        return self.cache_dir / "llama-build.metadata.json"

    @property
    def ssh_dir(self) -> Path:
        return self.data_dir / "ssh"


settings = Settings()


def ensure_directories() -> None:
    for path in (settings.data_dir, settings.cache_dir, settings.home_dir,
                 settings.colab_config.parent, settings.home_dir / ".config" / "localcolab",
                 settings.jobs_dir, settings.ssh_dir):
        try:
            path.mkdir(parents=True, exist_ok=True, mode=0o700)
        except OSError:
            pass
        try:
            path.chmod(0o700)
        except OSError:
            pass
