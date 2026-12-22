"""Backend configuration loaded from environment variables and .env files."""
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import tempfile
from typing import Optional

from dotenv import dotenv_values, load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BACKEND_DIR.parent

for _dotenv_path in (BACKEND_DIR / ".env", PROJECT_DIR / ".env"):
    if _dotenv_path.exists():
        _values = dotenv_values(_dotenv_path)
        # The host shell may predefine generic names like PORT for its own services;
        # explicit project .env values for the listening address take precedence.
        for _key in ("HOST", "PORT"):
            if _values.get(_key):
                os.environ[_key] = str(_values[_key])
        load_dotenv(_dotenv_path)


def _env_str(name: str, default: str = "") -> str:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return value


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    if not value:
        return default
    return Path(value).expanduser().resolve()


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    idle_timeout_seconds: int
    session_dir: Path
    frontend_dist_dir: Path

    sam2_code_dir: Optional[str]
    sam2_tiny_config: str
    sam2_tiny_ckpt: str
    sam2_base_config: str
    sam2_base_ckpt: str
    sam2_small_config: str
    sam2_small_ckpt: str
    sam2_large_config: str
    sam2_large_ckpt: str
    sam2_rcms_config: str
    sam2_rcms_ckpt: str
    sam2_rcms_promote: int
    sam2_rcms_quality_threshold: float

    sam3_code_dir: str
    sam3_ckpt: str


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    session_default = Path(tempfile.gettempdir()) / "vos-demo-sessions"
    vendor_dir = BACKEND_DIR / "vendor"
    return Settings(
        host=_env_str("HOST", "0.0.0.0"),
        port=_env_int("PORT", 2026),
        idle_timeout_seconds=_env_int(
            "MODEL_IDLE_TIMEOUT_SECONDS", _env_int("MODEL_IDLE_TIMEOUT", 180)
        ),
        session_dir=_env_path("SESSION_DIR", session_default),
        frontend_dist_dir=_env_path("FRONTEND_DIST_DIR", PROJECT_DIR / "frontend" / "dist"),
        sam2_code_dir=_env_str("SAM2_CODE_DIR") or None,
        sam2_tiny_config=_env_str("SAM2_TINY_CONFIG", "configs/sam2.1/sam2.1_hiera_t.yaml"),
        sam2_tiny_ckpt=_env_str("SAM2_TINY_CKPT"),
        sam2_base_config=_env_str("SAM2_BASE_CONFIG", "configs/sam2.1/sam2.1_hiera_b+.yaml"),
        sam2_base_ckpt=_env_str("SAM2_BASE_CKPT"),
        sam2_small_config=_env_str("SAM2_SMALL_CONFIG", "configs/sam2.1/sam2.1_hiera_s.yaml"),
        sam2_small_ckpt=_env_str("SAM2_SMALL_CKPT"),
        sam2_large_config=_env_str("SAM2_LARGE_CONFIG", "configs/sam2.1/sam2.1_hiera_l.yaml"),
        sam2_large_ckpt=_env_str("SAM2_LARGE_CKPT"),
        sam2_rcms_config=_env_str("SAM2_RCMS_CONFIG", "configs/sam2.1/sam2.1_hiera_l.yaml"),
        sam2_rcms_ckpt=_env_str("SAM2_RCMS_CKPT"),
        sam2_rcms_promote=_env_int("SAM2_RCMS_PROMOTE", 4),
        sam2_rcms_quality_threshold=_env_float("SAM2_RCMS_QUALITY_THRESHOLD", 0.6),
        sam3_code_dir=_env_str("SAM3_CODE_DIR", str(vendor_dir)),
        sam3_ckpt=_env_str("SAM3_CKPT"),
    )
