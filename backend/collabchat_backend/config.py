"""Application configuration for CollabChat backend."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the local CollabChat sidecar."""

    model_config = SettingsConfigDict(env_prefix="COLLABCHAT_", extra="ignore")

    host: str = "127.0.0.1"
    port: int = 8765
    # Set by the desktop app, so that this process ends when the app is gone.
    parent_pid: int | None = None
    openai_default_port: int = 1234
    tunnel_local_port: int = 18080
    # Not 8080: Colab itself listens there on every VM.
    remote_engine_port: int = 28080
    data_dir: Path = Path.home() / ".collabchat"
    drive_mount_path: str = "/content/drive"
    drive_models_subpath: str = "MyDrive/CollabChat/models"
    drive_bin_subpath: str = "MyDrive/CollabChat/bin"
    default_session_prefix: str = "collabchat"
    default_idle_timeout_min: int = 45
    colab_binary: str = "colab"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "collabchat.sqlite3"

    @property
    def address_file(self) -> Path:
        """Where the running app tells agents' bridges how to reach it."""
        return self.data_dir / "address.json"

    @property
    def attachments_dir(self) -> Path:
        return self.data_dir / "attachments"

    @property
    def drive_models_full_path(self) -> str:
        return f"{self.drive_mount_path.rstrip('/')}/{self.drive_models_subpath.lstrip('/')}"

    @property
    def drive_bin_full_path(self) -> str:
        return f"{self.drive_mount_path.rstrip('/')}/{self.drive_bin_subpath.lstrip('/')}"


settings = Settings()
