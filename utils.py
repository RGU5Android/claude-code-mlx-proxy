from __future__ import annotations

import json
from typing import TYPE_CHECKING, List, Optional, Union

from models import ContentBlock, SystemParam

if TYPE_CHECKING:
    from models import Message

# Approximate characters-per-token used when tokenizer methods fail
_CHARS_PER_TOKEN_ESTIMATE = 4


def generate_response_id(prompt: str) -> str:
    """Create a deterministic message ID from a prompt string."""
    return "msg_" + str(abs(hash(prompt)))[:8]


def format_sse_event(event_type: str, data: dict) -> str:
    """Format a dict as a Server-Sent Event string."""
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"


def estimate_token_count(text: str) -> int:
    """Rough token estimate when the tokenizer is unavailable."""
    return max(1, len(str(text)) // _CHARS_PER_TOKEN_ESTIMATE)


def extract_text_from_content(content: Union[str, List[ContentBlock]]) -> str:
    """Extract text content from Claude-style content blocks."""
    if isinstance(content, str):
        return content

    text_parts = []
    for block in content:
        if hasattr(block, "type") and block.type == "text":
            text_parts.append(block.text)
        elif isinstance(block, dict) and block.get("type") == "text":
            text_parts.append(block.get("text", ""))

    return " ".join(text_parts)


def extract_system_text(system: SystemParam) -> Optional[str]:
    """Extract system text from system parameter."""
    if isinstance(system, str):
        return system
    elif isinstance(system, list):
        return " ".join([content.text for content in system])
    return None


def build_message_dicts(
    messages: List[Message], system: SystemParam = None
) -> List[dict]:
    """Convert Claude-style messages to a list of role/content dicts."""
    formatted: List[dict] = []

    system_text = extract_system_text(system)
    if system_text:
        formatted.append({"role": "system", "content": system_text})

    for message in messages:
        content_text = extract_text_from_content(message.content)
        formatted.append({"role": message.role, "content": content_text})

    return formatted


def count_tokens(text: str, tokenizer) -> int:
    """Count tokens in *text* using *tokenizer*, with graceful fallbacks."""
    try:
        if isinstance(text, str) and text.strip():
            try:
                result = tokenizer(text, return_tensors=False, add_special_tokens=False)
                if isinstance(result, dict) and "input_ids" in result:
                    return len(result["input_ids"])
                elif hasattr(result, "__len__"):
                    return len(result)
            except (AttributeError, TypeError, ValueError):
                pass

            try:
                encoded = tokenizer.encode(text)
                return (
                    len(encoded) if hasattr(encoded, "__len__") else len(list(encoded))
                )
            except (AttributeError, TypeError, ValueError):
                pass

            try:
                tokens = tokenizer.encode(str(text), add_special_tokens=False)
                return len(tokens)
            except (AttributeError, TypeError, ValueError):
                pass

        return estimate_token_count(text)

    except Exception as e:
        print(f"Token counting failed with error: {e}")
        return estimate_token_count(text)
