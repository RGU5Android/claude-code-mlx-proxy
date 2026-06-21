"""Tests for Pydantic models defined in main.py."""

import pytest
from pydantic import ValidationError

from main import (
    ContentBlockImage,
    ContentBlockText,
    ContentBlockToolResult,
    ContentBlockToolUse,
    Message,
    MessageResponse,
    MessagesRequest,
    SystemContent,
    ThinkingConfig,
    TokenCountRequest,
    Tool,
    Usage,
)


# ---------------------------------------------------------------------------
# Content block models
# ---------------------------------------------------------------------------

class TestContentBlockText:
    def test_create(self):
        block = ContentBlockText(text="hello")
        assert block.type == "text"
        assert block.text == "hello"

    def test_empty_text(self):
        block = ContentBlockText(text="")
        assert block.text == ""


class TestContentBlockImage:
    def test_create(self):
        block = ContentBlockImage(
            source={"type": "base64", "media_type": "image/png", "data": "abc"}
        )
        assert block.type == "image"
        assert block.source["media_type"] == "image/png"


class TestContentBlockToolUse:
    def test_create(self):
        block = ContentBlockToolUse(
            id="tu_1", name="calculator", input={"expr": "1+1"}
        )
        assert block.type == "tool_use"
        assert block.name == "calculator"

    def test_missing_required_fields(self):
        with pytest.raises(ValidationError):
            ContentBlockToolUse(name="calc", input={})  # missing id


class TestContentBlockToolResult:
    def test_string_content(self):
        block = ContentBlockToolResult(tool_use_id="tu_1", content="result")
        assert block.type == "tool_result"
        assert block.content == "result"

    def test_list_content(self):
        block = ContentBlockToolResult(
            tool_use_id="tu_1",
            content=[{"type": "text", "text": "output"}],
        )
        assert isinstance(block.content, list)


# ---------------------------------------------------------------------------
# SystemContent / ThinkingConfig / Tool
# ---------------------------------------------------------------------------

class TestSystemContent:
    def test_create(self):
        sc = SystemContent(text="You are a helpful assistant.")
        assert sc.type == "text"
        assert sc.text == "You are a helpful assistant."


class TestThinkingConfig:
    def test_enabled_with_budget(self):
        tc = ThinkingConfig(type="enabled", budget_tokens=1024)
        assert tc.type == "enabled"
        assert tc.budget_tokens == 1024

    def test_disabled(self):
        tc = ThinkingConfig(type="disabled")
        assert tc.budget_tokens is None

    def test_invalid_type(self):
        with pytest.raises(ValidationError):
            ThinkingConfig(type="maybe")


class TestTool:
    def test_create(self):
        tool = Tool(
            name="get_weather",
            description="Get weather info",
            input_schema={"type": "object", "properties": {"city": {"type": "string"}}},
        )
        assert tool.name == "get_weather"

    def test_no_description(self):
        tool = Tool(name="ping", input_schema={"type": "object"})
        assert tool.description is None


# ---------------------------------------------------------------------------
# Message
# ---------------------------------------------------------------------------

class TestMessage:
    def test_string_content(self):
        msg = Message(role="user", content="Hello!")
        assert msg.role == "user"
        assert msg.content == "Hello!"

    def test_list_content(self):
        msg = Message(
            role="assistant",
            content=[ContentBlockText(text="Sure thing")],
        )
        assert len(msg.content) == 1

    def test_invalid_role(self):
        with pytest.raises(ValidationError):
            Message(role="system", content="not allowed")

    def test_mixed_content_blocks(self):
        msg = Message(
            role="user",
            content=[
                ContentBlockText(text="Look at this"),
                ContentBlockImage(
                    source={"type": "base64", "media_type": "image/png", "data": "x"}
                ),
            ],
        )
        assert len(msg.content) == 2


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class TestMessagesRequest:
    def test_minimal(self):
        req = MessagesRequest(
            model="claude-4-sonnet-20250514",
            max_tokens=100,
            messages=[Message(role="user", content="Hi")],
        )
        assert req.stream is False
        assert req.temperature == 1.0

    def test_with_system_string(self):
        req = MessagesRequest(
            model="model",
            max_tokens=50,
            messages=[Message(role="user", content="test")],
            system="Be concise.",
        )
        assert req.system == "Be concise."

    def test_with_system_list(self):
        req = MessagesRequest(
            model="model",
            max_tokens=50,
            messages=[Message(role="user", content="test")],
            system=[SystemContent(text="Be concise.")],
        )
        assert isinstance(req.system, list)

    def test_stream_true(self):
        req = MessagesRequest(
            model="model",
            max_tokens=50,
            messages=[Message(role="user", content="test")],
            stream=True,
        )
        assert req.stream is True

    def test_with_tools(self):
        req = MessagesRequest(
            model="model",
            max_tokens=50,
            messages=[Message(role="user", content="test")],
            tools=[Tool(name="t", input_schema={"type": "object"})],
        )
        assert len(req.tools) == 1


class TestTokenCountRequest:
    def test_minimal(self):
        req = TokenCountRequest(
            model="model",
            messages=[Message(role="user", content="count me")],
        )
        assert req.system is None
        assert req.tools is None


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------

class TestUsage:
    def test_create(self):
        u = Usage(input_tokens=10, output_tokens=5)
        assert u.input_tokens == 10

    def test_missing_field(self):
        with pytest.raises(ValidationError):
            Usage(input_tokens=10)


class TestMessageResponse:
    def test_create(self):
        resp = MessageResponse(
            id="msg_1234",
            content=[ContentBlockText(text="hi")],
            model="claude-4-sonnet-20250514",
            usage=Usage(input_tokens=5, output_tokens=2),
        )
        assert resp.type == "message"
        assert resp.role == "assistant"
        assert resp.stop_reason == "end_turn"
        assert resp.stop_sequence is None
