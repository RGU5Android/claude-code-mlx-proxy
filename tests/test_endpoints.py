"""Tests for FastAPI endpoints in main.py with mocked model/tokenizer."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from main import app

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _mock_tokenizer():
    tok = MagicMock()
    tok.chat_template = "dummy"
    tok.apply_chat_template.return_value = "formatted prompt"
    tok.return_value = {"input_ids": list(range(10))}
    tok.encode.return_value = list(range(5))
    return tok


@pytest.fixture(autouse=True)
def _patch_globals():
    """Patch model and tokenizer globals so endpoints don't need a real model."""
    mock_model = MagicMock()
    mock_tok = _mock_tokenizer()
    with patch("main.model", mock_model), patch("main.tokenizer", mock_tok):
        yield mock_model, mock_tok


@pytest.fixture
def anyio_backend():
    return "asyncio"


# ---------------------------------------------------------------------------
# GET endpoints
# ---------------------------------------------------------------------------

class TestRootEndpoint:
    async def test_root(self):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/")
        assert resp.status_code == 200
        data = resp.json()
        assert data["message"] == "Claude Code MLX Proxy"
        assert data["status"] == "running"
        assert "model_loaded" in data


class TestHealthEndpoint:
    async def test_health(self):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert "model_loaded" in data


# ---------------------------------------------------------------------------
# POST /v1/messages  (non-streaming)
# ---------------------------------------------------------------------------

class TestCreateMessageNonStreaming:
    async def test_basic_message(self, _patch_globals):
        mock_model, mock_tok = _patch_globals
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            with patch("main.generate", return_value="Generated text"):
                resp = await client.post(
                    "/v1/messages",
                    json={
                        "model": "claude-4-sonnet-20250514",
                        "max_tokens": 100,
                        "messages": [{"role": "user", "content": "Hello"}],
                    },
                )
        assert resp.status_code == 200
        data = resp.json()
        assert data["type"] == "message"
        assert data["role"] == "assistant"
        assert len(data["content"]) == 1
        assert data["content"][0]["type"] == "text"
        assert data["content"][0]["text"] == "Generated text"
        assert "usage" in data
        assert data["usage"]["input_tokens"] > 0
        assert data["usage"]["output_tokens"] > 0

    async def test_with_system_prompt(self):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            with patch("main.generate", return_value="Reply"):
                resp = await client.post(
                    "/v1/messages",
                    json={
                        "model": "model",
                        "max_tokens": 50,
                        "messages": [{"role": "user", "content": "Hi"}],
                        "system": "Be concise.",
                    },
                )
        assert resp.status_code == 200

    async def test_with_system_list(self):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            with patch("main.generate", return_value="Reply"):
                resp = await client.post(
                    "/v1/messages",
                    json={
                        "model": "model",
                        "max_tokens": 50,
                        "messages": [{"role": "user", "content": "Hi"}],
                        "system": [{"type": "text", "text": "Be concise."}],
                    },
                )
        assert resp.status_code == 200

    async def test_multi_turn(self):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            with patch("main.generate", return_value="Sure"):
                resp = await client.post(
                    "/v1/messages",
                    json={
                        "model": "model",
                        "max_tokens": 50,
                        "messages": [
                            {"role": "user", "content": "Hello"},
                            {"role": "assistant", "content": "Hi there!"},
                            {"role": "user", "content": "How are you?"},
                        ],
                    },
                )
        assert resp.status_code == 200

    async def test_response_has_id(self):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            with patch("main.generate", return_value="text"):
                resp = await client.post(
                    "/v1/messages",
                    json={
                        "model": "model",
                        "max_tokens": 50,
                        "messages": [{"role": "user", "content": "test"}],
                    },
                )
        data = resp.json()
        assert data["id"].startswith("msg_")

    async def test_returns_request_model_name(self):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            with patch("main.generate", return_value="text"):
                resp = await client.post(
                    "/v1/messages",
                    json={
                        "model": "custom-model-name",
                        "max_tokens": 50,
                        "messages": [{"role": "user", "content": "test"}],
                    },
                )
        assert resp.json()["model"] == "custom-model-name"


# ---------------------------------------------------------------------------
# POST /v1/messages  (streaming)
# ---------------------------------------------------------------------------

class TestCreateMessageStreaming:
    async def test_stream_response_format(self):
        chunks = [
            SimpleNamespace(text="Hello"),
            SimpleNamespace(text=" world"),
        ]
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            with patch("main.stream_generate", return_value=iter(chunks)):
                resp = await client.post(
                    "/v1/messages",
                    json={
                        "model": "model",
                        "max_tokens": 50,
                        "messages": [{"role": "user", "content": "Hi"}],
                        "stream": True,
                    },
                )
        assert resp.status_code == 200
        text = resp.text
        assert "event: message_start" in text
        assert "event: content_block_start" in text
        assert "event: content_block_delta" in text
        assert "event: content_block_stop" in text
        assert "event: message_delta" in text
        assert "event: message_stop" in text

    async def test_stream_contains_text(self):
        chunks = [SimpleNamespace(text="Generated")]
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            with patch("main.stream_generate", return_value=iter(chunks)):
                resp = await client.post(
                    "/v1/messages",
                    json={
                        "model": "model",
                        "max_tokens": 50,
                        "messages": [{"role": "user", "content": "Hi"}],
                        "stream": True,
                    },
                )
        assert "Generated" in resp.text

    async def test_stream_message_start_structure(self):
        chunks = [SimpleNamespace(text="Hi")]
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            with patch("main.stream_generate", return_value=iter(chunks)):
                resp = await client.post(
                    "/v1/messages",
                    json={
                        "model": "model",
                        "max_tokens": 50,
                        "messages": [{"role": "user", "content": "Hi"}],
                        "stream": True,
                    },
                )
        lines = resp.text.strip().split("\n")
        for i, line in enumerate(lines):
            if line.startswith("event: message_start"):
                data_line = lines[i + 1]
                data = json.loads(data_line.replace("data: ", ""))
                assert data["type"] == "message_start"
                assert data["message"]["role"] == "assistant"
                assert data["message"]["usage"]["input_tokens"] > 0
                break
        else:
            pytest.fail("message_start event not found")

    async def test_stream_delta_stop_reason(self):
        chunks = [SimpleNamespace(text="done")]
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            with patch("main.stream_generate", return_value=iter(chunks)):
                resp = await client.post(
                    "/v1/messages",
                    json={
                        "model": "model",
                        "max_tokens": 50,
                        "messages": [{"role": "user", "content": "Hi"}],
                        "stream": True,
                    },
                )
        lines = resp.text.strip().split("\n")
        for i, line in enumerate(lines):
            if line.startswith("event: message_delta"):
                data_line = lines[i + 1]
                data = json.loads(data_line.replace("data: ", ""))
                assert data["delta"]["stop_reason"] == "end_turn"
                break


# ---------------------------------------------------------------------------
# POST /v1/messages/count_tokens
# ---------------------------------------------------------------------------

class TestCountTokensEndpoint:
    async def test_count_tokens(self):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/messages/count_tokens",
                json={
                    "model": "model",
                    "messages": [{"role": "user", "content": "Count my tokens"}],
                },
            )
        assert resp.status_code == 200
        data = resp.json()
        assert "input_tokens" in data
        assert isinstance(data["input_tokens"], int)
        assert data["input_tokens"] > 0

    async def test_count_tokens_with_system(self):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/messages/count_tokens",
                json={
                    "model": "model",
                    "messages": [{"role": "user", "content": "Hi"}],
                    "system": "Be helpful.",
                },
            )
        assert resp.status_code == 200
        assert resp.json()["input_tokens"] > 0


# ---------------------------------------------------------------------------
# Error scenarios
# ---------------------------------------------------------------------------

class TestErrorScenarios:
    async def test_model_not_loaded_messages(self):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            with patch("main.model", None), patch("main.tokenizer", None):
                resp = await client.post(
                    "/v1/messages",
                    json={
                        "model": "model",
                        "max_tokens": 50,
                        "messages": [{"role": "user", "content": "Hi"}],
                    },
                )
        assert resp.status_code == 503

    async def test_tokenizer_not_loaded_count(self):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            with patch("main.tokenizer", None):
                resp = await client.post(
                    "/v1/messages/count_tokens",
                    json={
                        "model": "model",
                        "messages": [{"role": "user", "content": "Hi"}],
                    },
                )
        assert resp.status_code == 503

    async def test_generate_raises_500(self):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            with patch("main.generate", side_effect=RuntimeError("model error")):
                resp = await client.post(
                    "/v1/messages",
                    json={
                        "model": "model",
                        "max_tokens": 50,
                        "messages": [{"role": "user", "content": "Hi"}],
                    },
                )
        assert resp.status_code == 500

    async def test_invalid_request_body(self):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/messages",
                json={"bad": "data"},
            )
        assert resp.status_code == 422
