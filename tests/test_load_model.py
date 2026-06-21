"""Tests for _load_model_with_fallback in main.py."""

from unittest.mock import MagicMock, patch, call

import pytest

from main import _load_model_with_fallback


class TestLoadModelWithFallback:
    def test_success_on_first_try(self):
        mock_model = MagicMock()
        mock_tok = MagicMock()
        with patch("main.load", return_value=(mock_model, mock_tok)) as mock_load:
            model, tokenizer = _load_model_with_fallback("test-model", {})
        mock_load.assert_called_once_with("test-model", tokenizer_config={})
        assert model is mock_model
        assert tokenizer is mock_tok

    def test_passes_tokenizer_config(self):
        mock_model = MagicMock()
        mock_tok = MagicMock()
        cfg = {"trust_remote_code": True, "eos_token": "<|end|>"}
        with patch("main.load", return_value=(mock_model, mock_tok)):
            _load_model_with_fallback("m", cfg)

    def test_non_tokenizers_backend_error_propagates(self):
        with patch("main.load", side_effect=ValueError("some other error")):
            with pytest.raises(ValueError, match="some other error"):
                _load_model_with_fallback("m", {})

    def test_fallback_on_tokenizers_backend_error(self):
        mock_model = MagicMock()
        mock_config = {"eos_token_id": [1, 2]}
        mock_hf_tok = MagicMock()
        mock_wrapper = MagicMock()

        with (
            patch(
                "main.load",
                side_effect=ValueError("TokenizersBackend not found"),
            ),
            patch("main._download", return_value="/fake/path") as mock_dl,
            patch(
                "main.load_model", return_value=(mock_model, mock_config)
            ) as mock_lm,
            patch(
                "main.PreTrainedTokenizerFast.from_pretrained",
                return_value=mock_hf_tok,
            ) as mock_pt,
            patch("main.TokenizerWrapper", return_value=mock_wrapper) as mock_tw,
        ):
            model, tokenizer = _load_model_with_fallback("broken-model", {"k": "v"})

        mock_dl.assert_called_once_with("broken-model")
        mock_lm.assert_called_once_with("/fake/path")
        mock_pt.assert_called_once_with("/fake/path", k="v")
        mock_tw.assert_called_once_with(mock_hf_tok, eos_token_ids=[1, 2])
        assert model is mock_model
        assert tokenizer is mock_wrapper

    def test_fallback_eos_token_id_none(self):
        mock_model = MagicMock()
        mock_config = {}  # no eos_token_id
        mock_hf_tok = MagicMock()
        mock_wrapper = MagicMock()

        with (
            patch(
                "main.load",
                side_effect=ValueError("TokenizersBackend error"),
            ),
            patch("main._download", return_value="/p"),
            patch("main.load_model", return_value=(mock_model, mock_config)),
            patch(
                "main.PreTrainedTokenizerFast.from_pretrained",
                return_value=mock_hf_tok,
            ),
            patch("main.TokenizerWrapper", return_value=mock_wrapper) as mock_tw,
        ):
            _load_model_with_fallback("m", {})

        mock_tw.assert_called_once_with(mock_hf_tok, eos_token_ids=None)
