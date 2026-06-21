"""Tests for helper functions in main.py.

Covers extract_text_from_content, extract_system_text,
format_messages_for_llama, and count_tokens.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from main import (
    ContentBlockImage,
    ContentBlockText,
    ContentBlockToolResult,
    ContentBlockToolUse,
    Message,
    SystemContent,
    extract_system_text,
    extract_text_from_content,
    format_messages_for_llama,
    count_tokens,
)


# ---------------------------------------------------------------------------
# extract_text_from_content
# ---------------------------------------------------------------------------

class TestExtractTextFromContent:
    def test_plain_string(self):
        assert extract_text_from_content("hello world") == "hello world"

    def test_empty_string(self):
        assert extract_text_from_content("") == ""

    def test_single_text_block(self):
        blocks = [ContentBlockText(text="foo")]
        assert extract_text_from_content(blocks) == "foo"

    def test_multiple_text_blocks(self):
        blocks = [ContentBlockText(text="a"), ContentBlockText(text="b")]
        assert extract_text_from_content(blocks) == "a b"

    def test_ignores_image_blocks(self):
        blocks = [
            ContentBlockText(text="look"),
            ContentBlockImage(
                source={"type": "base64", "media_type": "image/png", "data": "x"}
            ),
        ]
        assert extract_text_from_content(blocks) == "look"

    def test_ignores_tool_use_blocks(self):
        blocks = [
            ContentBlockToolUse(id="tu1", name="calc", input={"x": 1}),
            ContentBlockText(text="result"),
        ]
        assert extract_text_from_content(blocks) == "result"

    def test_ignores_tool_result_blocks(self):
        blocks = [
            ContentBlockToolResult(tool_use_id="tu1", content="42"),
            ContentBlockText(text="done"),
        ]
        assert extract_text_from_content(blocks) == "done"

    def test_empty_list(self):
        assert extract_text_from_content([]) == ""

    def test_dict_text_block(self):
        """The function also handles raw dicts with type='text'."""
        blocks = [{"type": "text", "text": "raw dict"}]
        assert extract_text_from_content(blocks) == "raw dict"

    def test_dict_non_text_block(self):
        blocks = [{"type": "image", "data": "abc"}]
        assert extract_text_from_content(blocks) == ""


# ---------------------------------------------------------------------------
# extract_system_text
# ---------------------------------------------------------------------------

class TestExtractSystemText:
    def test_none(self):
        assert extract_system_text(None) is None

    def test_string(self):
        assert extract_system_text("Be brief.") == "Be brief."

    def test_empty_string(self):
        assert extract_system_text("") == ""

    def test_single_item_list(self):
        items = [SystemContent(text="System prompt")]
        assert extract_system_text(items) == "System prompt"

    def test_multiple_items_joined(self):
        items = [SystemContent(text="Be helpful."), SystemContent(text="Be concise.")]
        assert extract_system_text(items) == "Be helpful. Be concise."

    def test_empty_list(self):
        assert extract_system_text([]) == ""


# ---------------------------------------------------------------------------
# format_messages_for_llama
# ---------------------------------------------------------------------------

class TestFormatMessagesForLlama:
    """Tests that require a tokenizer mock patched into main.tokenizer."""

    def _make_tokenizer(self, *, has_template: bool = True, template_result: str = ""):
        tok = MagicMock()
        if has_template:
            tok.chat_template = "dummy"
            tok.apply_chat_template.return_value = template_result
        else:
            tok.chat_template = None
        return tok

    def test_with_chat_template(self):
        tok = self._make_tokenizer(
            has_template=True, template_result="<|begin|>Hello<|end|>"
        )
        with patch("main.tokenizer", tok):
            msgs = [Message(role="user", content="Hello")]
            result = format_messages_for_llama(msgs)
        assert result == "<|begin|>Hello<|end|>"
        tok.apply_chat_template.assert_called_once()

    def test_with_system_and_chat_template(self):
        tok = self._make_tokenizer(has_template=True, template_result="formatted")
        with patch("main.tokenizer", tok):
            msgs = [Message(role="user", content="Hi")]
            result = format_messages_for_llama(msgs, system="Be brief.")
        assert result == "formatted"
        call_args = tok.apply_chat_template.call_args[0][0]
        assert call_args[0] == {"role": "system", "content": "Be brief."}

    def test_fallback_formatting_no_template(self):
        tok = self._make_tokenizer(has_template=False)
        with patch("main.tokenizer", tok):
            msgs = [Message(role="user", content="Hello")]
            result = format_messages_for_llama(msgs)
        assert "<|user|>" in result
        assert "Hello" in result
        assert result.endswith("<|assistant|>\n")

    def test_fallback_with_system(self):
        tok = self._make_tokenizer(has_template=False)
        with patch("main.tokenizer", tok):
            msgs = [Message(role="user", content="Hi")]
            result = format_messages_for_llama(msgs, system="System text")
        assert "<|system|>" in result
        assert "System text" in result

    def test_fallback_with_assistant_message(self):
        tok = self._make_tokenizer(has_template=False)
        with patch("main.tokenizer", tok):
            msgs = [
                Message(role="user", content="Hi"),
                Message(role="assistant", content="Hello!"),
                Message(role="user", content="Thanks"),
            ]
            result = format_messages_for_llama(msgs)
        assert "<|assistant|>\nHello!" in result

    def test_template_raises_falls_through(self):
        tok = self._make_tokenizer(has_template=True)
        tok.apply_chat_template.side_effect = RuntimeError("template broken")
        with patch("main.tokenizer", tok):
            msgs = [Message(role="user", content="Hi")]
            result = format_messages_for_llama(msgs)
        # Should fall through to manual formatting
        assert "<|user|>" in result

    def test_template_returns_non_string(self):
        """When apply_chat_template returns tokens (list), fall through."""
        tok = self._make_tokenizer(has_template=True)
        tok.apply_chat_template.return_value = [1, 2, 3]  # token ids, not str
        with patch("main.tokenizer", tok):
            msgs = [Message(role="user", content="Hi")]
            result = format_messages_for_llama(msgs)
        assert "<|user|>" in result

    def test_system_list(self):
        tok = self._make_tokenizer(has_template=True, template_result="ok")
        with patch("main.tokenizer", tok):
            sys = [SystemContent(text="A"), SystemContent(text="B")]
            msgs = [Message(role="user", content="Hi")]
            result = format_messages_for_llama(msgs, system=sys)
        call_args = tok.apply_chat_template.call_args[0][0]
        assert call_args[0]["content"] == "A B"

    def test_content_blocks_extracted(self):
        tok = self._make_tokenizer(has_template=True, template_result="done")
        with patch("main.tokenizer", tok):
            msgs = [
                Message(
                    role="user",
                    content=[
                        ContentBlockText(text="part1"),
                        ContentBlockText(text="part2"),
                    ],
                )
            ]
            format_messages_for_llama(msgs)
        call_args = tok.apply_chat_template.call_args[0][0]
        assert call_args[0]["content"] == "part1 part2"


# ---------------------------------------------------------------------------
# count_tokens
# ---------------------------------------------------------------------------

class TestCountTokens:
    def _make_tokenizer(self, *, call_result=None, encode_result=None):
        tok = MagicMock()
        if call_result is not None:
            tok.return_value = call_result
        else:
            tok.side_effect = AttributeError
        if encode_result is not None:
            tok.encode.return_value = encode_result
        else:
            tok.encode.side_effect = AttributeError
        return tok

    def test_tokenizer_call_dict_result(self):
        tok = self._make_tokenizer(call_result={"input_ids": [1, 2, 3]})
        with patch("main.tokenizer", tok):
            assert count_tokens("hello world") == 3

    def test_tokenizer_call_list_result(self):
        tok = self._make_tokenizer(call_result=[1, 2, 3, 4])
        with patch("main.tokenizer", tok):
            assert count_tokens("hello world") == 4

    def test_encode_fallback(self):
        tok = MagicMock()
        tok.side_effect = AttributeError  # __call__ fails
        tok.encode.return_value = [10, 20, 30]
        with patch("main.tokenizer", tok):
            assert count_tokens("hello") == 3

    def test_char_based_fallback(self):
        tok = MagicMock()
        tok.side_effect = AttributeError
        tok.encode.side_effect = AttributeError
        with patch("main.tokenizer", tok):
            result = count_tokens("a" * 20)
        assert result == 5  # 20 // 4

    def test_empty_string_fallback(self):
        tok = MagicMock()
        tok.side_effect = AttributeError
        tok.encode.side_effect = AttributeError
        with patch("main.tokenizer", tok):
            result = count_tokens("")
        # empty/whitespace-only -> fallback: max(1, 0//4) = 1 — but the
        # function checks `text.strip()` first, so it goes straight to
        # the final fallback.
        assert result >= 1

    def test_minimum_one_token(self):
        tok = MagicMock()
        tok.side_effect = AttributeError
        tok.encode.side_effect = AttributeError
        with patch("main.tokenizer", tok):
            result = count_tokens("ab")
        assert result == 1  # max(1, 2//4)

    def test_exception_in_everything(self):
        tok = MagicMock()
        tok.side_effect = Exception("boom")
        tok.encode.side_effect = Exception("boom")
        with patch("main.tokenizer", tok):
            result = count_tokens("some text")
        assert result >= 1
