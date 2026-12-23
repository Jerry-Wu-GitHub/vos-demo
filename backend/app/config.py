"""Backend configuration loaded from environment variables and .env files."""
from functools import lru_cache
import os
from pathlib import Path
import tempfile
from typing import Optional

from dotenv import dotenv_values, load_dotenv
from pydantic import BaseModel, ConfigDict, Field

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BACKEND_DIR.parent


def load_dotenv_files() -> None:
    """Load project .env files, letting explicit HOST and PORT values win."""
    for dotenv_path in (BACKEND_DIR / ".env", PROJECT_DIR / ".env"):
        if not dotenv_path.exists():
            continue
        values = dotenv_values(dotenv_path)
        for key in ("HOST", "PORT"):
            if values.get(key):
                os.environ[key] = str(values[key])
        load_dotenv(dotenv_path)


load_dotenv_files()


def read_environment_string(name: str, default: str = "") -> str:
    """Read a string environment variable with a default fallback."""
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return value


def read_environment_integer(name: str, default: int) -> int:
    """Read an integer environment variable, falling back on invalid input."""
    value = os.getenv(name)
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def read_environment_float(name: str, default: float) -> float:
    """Read a float environment variable, falling back on invalid input."""
    value = os.getenv(name)
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def read_environment_path(name: str, default: Path) -> Path:
    """Read a filesystem path environment variable and resolve it."""
    value = os.getenv(name)
    if not value:
        return default
    return Path(value).expanduser().resolve()


class Settings(BaseModel):
    """Application settings resolved from environment variables."""

    model_config = ConfigDict(frozen=True)

    host: str = Field(description="后端监听地址")
    port: int = Field(description="后端监听端口")
    idle_timeout_seconds: int = Field(description="模型空闲释放时间（秒）")
    session_dir: Path = Field(description="会话帧缓存目录")
    frontend_dist_dir: Path = Field(description="前端构建产物目录")

    sam2_code_dir: Optional[str] = Field(description="官方 SAM 2 源码根目录")
    sam2_tiny_config: str = Field(description="SAM2.1-Tiny 配置文件路径")
    sam2_tiny_ckpt: str = Field(description="SAM2.1-Tiny 权重文件路径")
    sam2_base_config: str = Field(description="SAM2.1-Base 配置文件路径")
    sam2_base_ckpt: str = Field(description="SAM2.1-Base 权重文件路径")
    sam2_small_config: str = Field(description="SAM2.1-Small 配置文件路径")
    sam2_small_ckpt: str = Field(description="SAM2.1-Small 权重文件路径")
    sam2_large_config: str = Field(description="SAM2.1-Large 配置文件路径")
    sam2_large_ckpt: str = Field(description="SAM2.1-Large 权重文件路径")
    sam2_rcms_config: str = Field(description="SAM2.1-Large + RCMS 配置文件路径")
    sam2_rcms_ckpt: str = Field(description="SAM2.1-Large + RCMS 权重文件路径")
    sam2_rcms_promote: int = Field(description="RCMS 消失时提升的历史帧数量")
    sam2_rcms_quality_threshold: float = Field(description="RCMS 提升帧质量阈值")

    sam3_code_dir: str = Field(description="SAM3 源码目录")
    sam3_ckpt: str = Field(description="SAM3 权重文件路径")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings loaded from the environment."""
    session_default = Path(tempfile.gettempdir()) / "vos-demo-sessions"
    vendor_directory = BACKEND_DIR / "vendor"
    return Settings(
        host=read_environment_string("HOST", "0.0.0.0"),
        port=read_environment_integer("PORT", 2026),
        idle_timeout_seconds=read_environment_integer(
            "MODEL_IDLE_TIMEOUT_SECONDS",
            read_environment_integer("MODEL_IDLE_TIMEOUT", 180),
        ),
        session_dir=read_environment_path("SESSION_DIR", session_default),
        frontend_dist_dir=read_environment_path(
            "FRONTEND_DIST_DIR",
            PROJECT_DIR / "frontend" / "dist",
        ),
        sam2_code_dir=read_environment_string("SAM2_CODE_DIR") or None,
        sam2_tiny_config=read_environment_string(
            "SAM2_TINY_CONFIG",
            "configs/sam2.1/sam2.1_hiera_t.yaml",
        ),
        sam2_tiny_ckpt=read_environment_string("SAM2_TINY_CKPT"),
        sam2_base_config=read_environment_string(
            "SAM2_BASE_CONFIG",
            "configs/sam2.1/sam2.1_hiera_b+.yaml",
        ),
        sam2_base_ckpt=read_environment_string("SAM2_BASE_CKPT"),
        sam2_small_config=read_environment_string(
            "SAM2_SMALL_CONFIG",
            "configs/sam2.1/sam2.1_hiera_s.yaml",
        ),
        sam2_small_ckpt=read_environment_string("SAM2_SMALL_CKPT"),
        sam2_large_config=read_environment_string(
            "SAM2_LARGE_CONFIG",
            "configs/sam2.1/sam2.1_hiera_l.yaml",
        ),
        sam2_large_ckpt=read_environment_string("SAM2_LARGE_CKPT"),
        sam2_rcms_config=read_environment_string(
            "SAM2_RCMS_CONFIG",
            "configs/sam2.1/sam2.1_hiera_l.yaml",
        ),
        sam2_rcms_ckpt=read_environment_string("SAM2_RCMS_CKPT"),
        sam2_rcms_promote=read_environment_integer("SAM2_RCMS_PROMOTE", 4),
        sam2_rcms_quality_threshold=read_environment_float(
            "SAM2_RCMS_QUALITY_THRESHOLD",
            0.6,
        ),
        sam3_code_dir=read_environment_string("SAM3_CODE_DIR", str(vendor_directory)),
        sam3_ckpt=read_environment_string("SAM3_CKPT"),
    )
