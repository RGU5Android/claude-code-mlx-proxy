import logging
import os
import sys
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


def _parse_int_env(name: str, default: str) -> int:
    raw = os.getenv(name, default)
    try:
        return int(raw)
    except ValueError:
        raise ValueError(
            f"Invalid value for {name}: {raw!r} — expected an integer"
        )


def _parse_float_env(name: str, default: str) -> float:
    raw = os.getenv(name, default)
    try:
        return float(raw)
    except ValueError:
        raise ValueError(
            f"Invalid value for {name}: {raw!r} — expected a number"
        )


class Config:
    """Configuration for the Claude Code MLX Proxy"""

    # Server settings
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = _parse_int_env("PORT", "8888")

    # Model settings
    MODEL_NAME: str = os.getenv("MODEL_NAME", "mlx-community/GLM-4.5-Air-3bit")
    TRUST_REMOTE_CODE: bool = os.getenv("TRUST_REMOTE_CODE", "false").lower() == "true"
    EOS_TOKEN: Optional[str] = os.getenv("EOS_TOKEN")

    # Generation settings
    DEFAULT_MAX_TOKENS: int = _parse_int_env("DEFAULT_MAX_TOKENS", "4096")
    DEFAULT_TEMPERATURE: float = _parse_float_env("DEFAULT_TEMPERATURE", "1.0")
    DEFAULT_TOP_P: float = _parse_float_env("DEFAULT_TOP_P", "1.0")

    # API settings
    API_MODEL_NAME: str = os.getenv("API_MODEL_NAME", "claude-4-sonnet-20250514")

    # Logging
    VERBOSE: bool = os.getenv("VERBOSE", "false").lower() == "true"


try:
    config = Config()
except ValueError as exc:
    logger.critical("Configuration error: %s", exc)
    sys.exit(1)

if config.PORT < 1 or config.PORT > 65535:
    logger.critical("PORT must be between 1 and 65535, got %d", config.PORT)
    sys.exit(1)

if not config.MODEL_NAME:
    logger.critical("MODEL_NAME must not be empty")
    sys.exit(1)
