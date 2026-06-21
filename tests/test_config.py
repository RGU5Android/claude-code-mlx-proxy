"""Tests for config.py — environment variable parsing, defaults, and type coercion."""

import importlib
import os
from unittest.mock import patch

import pytest


def _reload_config(env_overrides: dict | None = None):
    """Reload the config module with optional env var overrides.

    The Config class reads os.getenv at class-definition time, so we need to
    reload the module for new env values to take effect.
    """
    env = env_overrides or {}
    # Clear all config-related env vars so defaults are tested cleanly
    config_keys = [
        "HOST",
        "PORT",
        "MODEL_NAME",
        "TRUST_REMOTE_CODE",
        "EOS_TOKEN",
        "DEFAULT_MAX_TOKENS",
        "DEFAULT_TEMPERATURE",
        "DEFAULT_TOP_P",
        "API_MODEL_NAME",
        "VERBOSE",
    ]
    clean_env = {k: v for k, v in os.environ.items() if k not in config_keys}
    clean_env.update(env)
    with patch.dict(os.environ, clean_env, clear=True):
        import config as config_mod

        importlib.reload(config_mod)
        return config_mod.config


# ---------------------------------------------------------------------------
# Default values
# ---------------------------------------------------------------------------

class TestConfigDefaults:
    def test_default_host(self):
        cfg = _reload_config()
        assert cfg.HOST == "0.0.0.0"

    def test_default_port(self):
        cfg = _reload_config()
        assert cfg.PORT == 8888

    def test_default_model_name(self):
        cfg = _reload_config()
        assert cfg.MODEL_NAME == "mlx-community/GLM-4.5-Air-3bit"

    def test_default_trust_remote_code(self):
        cfg = _reload_config()
        assert cfg.TRUST_REMOTE_CODE is False

    def test_default_eos_token(self):
        cfg = _reload_config()
        assert cfg.EOS_TOKEN is None

    def test_default_max_tokens(self):
        cfg = _reload_config()
        assert cfg.DEFAULT_MAX_TOKENS == 4096

    def test_default_temperature(self):
        cfg = _reload_config()
        assert cfg.DEFAULT_TEMPERATURE == 1.0

    def test_default_top_p(self):
        cfg = _reload_config()
        assert cfg.DEFAULT_TOP_P == 1.0

    def test_default_api_model_name(self):
        cfg = _reload_config()
        assert cfg.API_MODEL_NAME == "claude-4-sonnet-20250514"

    def test_default_verbose(self):
        cfg = _reload_config()
        assert cfg.VERBOSE is False


# ---------------------------------------------------------------------------
# Custom env var values
# ---------------------------------------------------------------------------

class TestConfigOverrides:
    def test_custom_host(self):
        cfg = _reload_config({"HOST": "127.0.0.1"})
        assert cfg.HOST == "127.0.0.1"

    def test_custom_port(self):
        cfg = _reload_config({"PORT": "9999"})
        assert cfg.PORT == 9999

    def test_custom_model_name(self):
        cfg = _reload_config({"MODEL_NAME": "mlx-community/Llama-3-8b"})
        assert cfg.MODEL_NAME == "mlx-community/Llama-3-8b"

    def test_trust_remote_code_true(self):
        cfg = _reload_config({"TRUST_REMOTE_CODE": "true"})
        assert cfg.TRUST_REMOTE_CODE is True

    def test_trust_remote_code_True_mixed_case(self):
        cfg = _reload_config({"TRUST_REMOTE_CODE": "True"})
        assert cfg.TRUST_REMOTE_CODE is True

    def test_trust_remote_code_TRUE_upper(self):
        cfg = _reload_config({"TRUST_REMOTE_CODE": "TRUE"})
        assert cfg.TRUST_REMOTE_CODE is True

    def test_trust_remote_code_false(self):
        cfg = _reload_config({"TRUST_REMOTE_CODE": "false"})
        assert cfg.TRUST_REMOTE_CODE is False

    def test_trust_remote_code_arbitrary_string(self):
        cfg = _reload_config({"TRUST_REMOTE_CODE": "yes"})
        assert cfg.TRUST_REMOTE_CODE is False

    def test_eos_token_set(self):
        cfg = _reload_config({"EOS_TOKEN": "<|endoftext|>"})
        assert cfg.EOS_TOKEN == "<|endoftext|>"

    def test_custom_max_tokens(self):
        cfg = _reload_config({"DEFAULT_MAX_TOKENS": "8192"})
        assert cfg.DEFAULT_MAX_TOKENS == 8192

    def test_custom_temperature(self):
        cfg = _reload_config({"DEFAULT_TEMPERATURE": "0.7"})
        assert cfg.DEFAULT_TEMPERATURE == pytest.approx(0.7)

    def test_custom_top_p(self):
        cfg = _reload_config({"DEFAULT_TOP_P": "0.9"})
        assert cfg.DEFAULT_TOP_P == pytest.approx(0.9)

    def test_custom_api_model_name(self):
        cfg = _reload_config({"API_MODEL_NAME": "claude-3-opus-20240229"})
        assert cfg.API_MODEL_NAME == "claude-3-opus-20240229"

    def test_verbose_true(self):
        cfg = _reload_config({"VERBOSE": "true"})
        assert cfg.VERBOSE is True

    def test_verbose_True_mixed_case(self):
        cfg = _reload_config({"VERBOSE": "True"})
        assert cfg.VERBOSE is True

    def test_verbose_false(self):
        cfg = _reload_config({"VERBOSE": "false"})
        assert cfg.VERBOSE is False


# ---------------------------------------------------------------------------
# Type coercion edge cases
# ---------------------------------------------------------------------------

class TestConfigTypeSafety:
    def test_port_is_int(self):
        cfg = _reload_config({"PORT": "3000"})
        assert isinstance(cfg.PORT, int)

    def test_max_tokens_is_int(self):
        cfg = _reload_config({"DEFAULT_MAX_TOKENS": "512"})
        assert isinstance(cfg.DEFAULT_MAX_TOKENS, int)

    def test_temperature_is_float(self):
        cfg = _reload_config({"DEFAULT_TEMPERATURE": "0.5"})
        assert isinstance(cfg.DEFAULT_TEMPERATURE, float)

    def test_top_p_is_float(self):
        cfg = _reload_config({"DEFAULT_TOP_P": "0.95"})
        assert isinstance(cfg.DEFAULT_TOP_P, float)

    def test_invalid_port_raises(self):
        with pytest.raises(ValueError):
            _reload_config({"PORT": "not_a_number"})

    def test_invalid_temperature_raises(self):
        with pytest.raises(ValueError):
            _reload_config({"DEFAULT_TEMPERATURE": "hot"})
