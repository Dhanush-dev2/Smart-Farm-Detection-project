"""Environment-driven configuration for the SFIDS backend service.

All defaults work offline for $0 with zero external cloud services.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from utils.config import DATABASE_PATH


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _parse_origins(value: str | None) -> list[str]:
    if not value or not value.strip():
        return ["*"]
    items = [item.strip() for item in value.split(",") if item.strip()]
    return items or ["*"]


@dataclass(frozen=True)
class BackendConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    api_key: str = ""
    cors_origins: tuple[str, ...] = ("*",)
    db_path: Path = DATABASE_PATH
    max_upload_bytes: int = 10 * 1024 * 1024  # 10 MB
    auto_load_model: bool = True
    trigger_local_sound: bool = False
    device_online_timeout_s: float = 120.0
    version: str = "1.0.0"

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_key)

    @classmethod
    def from_env(cls) -> "BackendConfig":
        raw_db = os.getenv("SFIDS_DB_PATH", "").strip()
        db_path = Path(raw_db).resolve() if raw_db else DATABASE_PATH

        try:
            port = int(os.getenv("PORT") or os.getenv("SFIDS_PORT") or "8000")
        except ValueError:
            port = 8000

        try:
            max_mb = float(os.getenv("SFIDS_MAX_UPLOAD_MB", "10"))
            max_bytes = max(1, int(max_mb * 1024 * 1024))
        except ValueError:
            max_bytes = 10 * 1024 * 1024

        try:
            timeout_s = max(10.0, float(os.getenv("SFIDS_DEVICE_TIMEOUT_S", "120")))
        except ValueError:
            timeout_s = 120.0

        return cls(
            host=os.getenv("SFIDS_HOST", "0.0.0.0").strip() or "0.0.0.0",
            port=port,
            api_key=os.getenv("SFIDS_API_KEY", "").strip(),
            cors_origins=tuple(_parse_origins(os.getenv("SFIDS_CORS_ORIGINS"))),
            db_path=db_path,
            max_upload_bytes=max_bytes,
            auto_load_model=_parse_bool(os.getenv("SFIDS_AUTO_LOAD_MODEL"), default=True),
            trigger_local_sound=_parse_bool(
                os.getenv("SFIDS_TRIGGER_LOCAL_SOUND"), default=False
            ),
            device_online_timeout_s=timeout_s,
        )
