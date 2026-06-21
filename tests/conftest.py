"""Conftest that mocks mlx_lm and its transitive deps before any test imports main.py.

mlx_lm depends on the MLX native library (Apple Silicon only), so we replace it
with a lightweight mock so the test suite can run on any platform.
"""

import importlib.machinery
import sys
from types import ModuleType
from unittest.mock import MagicMock


def _install_mock_modules():
    """Insert mock modules into sys.modules for mlx and mlx_lm packages."""
    mock_names = [
        "mlx",
        "mlx.core",
        "mlx.nn",
        "mlx_lm",
        "mlx_lm.utils",
        "mlx_lm.convert",
        "mlx_lm.tokenizer_utils",
    ]
    for name in mock_names:
        if name not in sys.modules:
            mod = ModuleType(name)
            # Give each mock module a __path__ and __spec__ so sub-imports
            # and importlib.util.find_spec resolve correctly.
            mod.__path__ = []
            mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
            sys.modules[name] = mod
        else:
            # Module already exists but may lack __spec__
            existing = sys.modules[name]
            if getattr(existing, "__spec__", None) is None:
                existing.__spec__ = importlib.machinery.ModuleSpec(name, None)

    # Provide the specific names that main.py imports
    mlx_lm = sys.modules["mlx_lm"]
    mlx_lm.load = MagicMock(name="mlx_lm.load")
    mlx_lm.generate = MagicMock(name="mlx_lm.generate")
    mlx_lm.stream_generate = MagicMock(name="mlx_lm.stream_generate")

    mlx_lm_utils = sys.modules["mlx_lm.utils"]
    mlx_lm_utils.load_model = MagicMock(name="mlx_lm.utils.load_model")
    mlx_lm_utils._download = MagicMock(name="mlx_lm.utils._download")

    mlx_lm_tok = sys.modules["mlx_lm.tokenizer_utils"]
    mlx_lm_tok.TokenizerWrapper = MagicMock(name="TokenizerWrapper")


# Run before pytest collects any test modules
_install_mock_modules()
