import json
import logging
import sys
import traceback
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Literal, Optional, Union

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from mlx_lm import generate, load, stream_generate
from mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_lm.utils import _download, load_model
from pydantic import BaseModel
from transformers import PreTrainedTokenizerFast

from config import config

logger = logging.getLogger(__name__)

# Global variables for model and tokenizer
model = None
tokenizer = None


# Content block models
class ContentBlockText(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ContentBlockImage(BaseModel):
    type: Literal["image"] = "image"
    source: Dict[str, Any]


class ContentBlockToolUse(BaseModel):
    type: Literal["tool_use"] = "tool_use"
    id: str
    name: str
    input: Dict[str, Any]


class ContentBlockToolResult(BaseModel):
    type: Literal["tool_result"] = "tool_result"
    tool_use_id: str
    content: Union[str, List[Dict[str, Any]], Dict[str, Any], List[Any], Any]


class SystemContent(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ThinkingConfig(BaseModel):
    type: Literal["enabled", "disabled"]
    budget_tokens: Optional[int] = None


class Tool(BaseModel):
    name: str
    description: Optional[str] = None
    input_schema: Dict[str, Any]


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: Union[
        str,
        List[
            Union[
                ContentBlockText,
                ContentBlockImage,
                ContentBlockToolUse,
                ContentBlockToolResult,
            ]
        ],
    ]


class MessagesRequest(BaseModel):
    model: str
    max_tokens: int
    messages: List[Message]
    system: Optional[Union[str, List[SystemContent]]] = None
    stop_sequences: Optional[List[str]] = None
    stream: Optional[bool] = False
    temperature: Optional[float] = 1.0
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    metadata: Optional[Dict[str, Any]] = None
    tools: Optional[List[Tool]] = None
    tool_choice: Optional[Dict[str, Any]] = None
    thinking: Optional[ThinkingConfig] = None
    original_model: Optional[str] = None


class TokenCountRequest(BaseModel):
    model: str
    messages: List[Message]
    system: Optional[Union[str, List[SystemContent]]] = None
    tools: Optional[List[Tool]] = None
    thinking: Optional[ThinkingConfig] = None
    tool_choice: Optional[Dict[str, Any]] = None
    original_model: Optional[str] = None


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int


class MessageResponse(BaseModel):
    id: str
    type: str = "message"
    role: str = "assistant"
    content: List[ContentBlockText]
    model: str
    stop_reason: str = "end_turn"
    stop_sequence: Optional[str] = None
    usage: Usage


class MessageStreamResponse(BaseModel):
    type: str
    index: Optional[int] = None
    delta: Optional[Dict[str, Any]] = None
    usage: Optional[Usage] = None


def _load_model_with_fallback(model_name: str, tokenizer_config: dict):
    """Load model and tokenizer, falling back to PreTrainedTokenizerFast when
    the model's tokenizer uses the Transformers v5 TokenizersBackend class which
    is not available in older Transformers installations.
    """
    try:
        return load(model_name, tokenizer_config=tokenizer_config)
    except ValueError as e:
        if "TokenizersBackend" not in str(e):
            raise
        logger.warning(
            "Failed to load tokenizer via AutoTokenizer (TokenizersBackend not "
            "found). This typically means the model was saved with Transformers v5 "
            "but an older version is installed. Upgrading to 'transformers>=5.0.0' "
            "is recommended. Attempting fallback using PreTrainedTokenizerFast..."
        )

    model_path = _download(model_name)
    mlx_model, mlx_config = load_model(model_path)

    hf_tokenizer = PreTrainedTokenizerFast.from_pretrained(
        str(model_path), **tokenizer_config
    )
    eos_token_id = mlx_config.get("eos_token_id")
    loaded_tokenizer = TokenizerWrapper(hf_tokenizer, eos_token_ids=eos_token_id)

    return mlx_model, loaded_tokenizer


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, tokenizer
    logger.info("Loading MLX model: %s", config.MODEL_NAME)

    tokenizer_config = {}
    if config.TRUST_REMOTE_CODE:
        tokenizer_config["trust_remote_code"] = True
    if config.EOS_TOKEN:
        tokenizer_config["eos_token"] = config.EOS_TOKEN

    try:
        model, tokenizer = _load_model_with_fallback(
            config.MODEL_NAME, tokenizer_config
        )
    except Exception:
        logger.critical(
            "Failed to load model %r — the server cannot start.\n%s",
            config.MODEL_NAME,
            traceback.format_exc(),
        )
        sys.exit(1)

    logger.info("Model loaded successfully!")
    yield
    logger.info("Shutting down...")


app = FastAPI(lifespan=lifespan)


def extract_text_from_content(
    content: Union[
        str,
        List[
            Union[
                ContentBlockText,
                ContentBlockImage,
                ContentBlockToolUse,
                ContentBlockToolResult,
            ]
        ],
    ],
) -> str:
    """Extract text content from Claude-style content blocks"""
    if isinstance(content, str):
        return content

    text_parts = []
    for block in content:
        if hasattr(block, "type") and block.type == "text":
            text_parts.append(block.text)
        elif isinstance(block, dict) and block.get("type") == "text":
            text_parts.append(block.get("text", ""))

    return " ".join(text_parts)


def extract_system_text(
    system: Optional[Union[str, List[SystemContent]]],
) -> Optional[str]:
    """Extract system text from system parameter"""
    if isinstance(system, str):
        return system
    elif isinstance(system, list):
        return " ".join([content.text for content in system])
    return None


def format_messages_for_llama(
    messages: List[Message], system: Optional[Union[str, List[SystemContent]]] = None
) -> str:
    """Convert Claude-style messages to Llama format"""
    formatted_messages = []

    # Add system message if provided
    system_text = extract_system_text(system)
    if system_text:
        formatted_messages.append({"role": "system", "content": system_text})

    # Add user messages
    for message in messages:
        content_text = extract_text_from_content(message.content)
        formatted_messages.append({"role": message.role, "content": content_text})

    # Apply chat template if available
    if tokenizer.chat_template is not None:
        try:
            result = tokenizer.apply_chat_template(
                formatted_messages, add_generation_prompt=True, tokenize=False
            )
            if isinstance(result, str):
                return result
            logger.warning(
                "Chat template returned non-string type %s; using fallback formatting",
                type(result).__name__,
            )
        except Exception:
            logger.warning(
                "Chat template application failed; using fallback formatting",
                exc_info=True,
            )

    # Fallback formatting (used if no template or template fails)
    prompt = ""
    for msg in formatted_messages:
        if msg["role"] == "system":
            prompt += f"<|system|>\n{msg['content']}\n<|end|>\n"
        elif msg["role"] == "user":
            prompt += f"<|user|>\n{msg['content']}\n<|end|>\n"
        elif msg["role"] == "assistant":
            prompt += f"<|assistant|>\n{msg['content']}\n<|end|>\n"
    prompt += "<|assistant|>\n"
    return prompt


def count_tokens(text: str) -> int:
    """Count tokens in text using the loaded tokenizer.

    Tries multiple tokenizer interfaces in order and falls back to a
    character-based estimate (~4 chars per token) if none succeed.
    """
    if not (isinstance(text, str) and text.strip()):
        return max(1, len(str(text)) // 4)

    # Strategy 1: tokenizer __call__ with return_tensors=False
    try:
        result = tokenizer(text, return_tensors=False, add_special_tokens=False)
        if isinstance(result, dict) and "input_ids" in result:
            return len(result["input_ids"])
        if hasattr(result, "__len__"):
            return len(result)
    except (AttributeError, TypeError, ValueError) as exc:
        logger.debug("count_tokens: __call__ strategy failed: %s", exc)

    # Strategy 2: tokenizer.encode(text)
    try:
        encoded = tokenizer.encode(text)
        return len(encoded) if hasattr(encoded, "__len__") else len(list(encoded))
    except (AttributeError, TypeError, ValueError) as exc:
        logger.debug("count_tokens: encode() strategy failed: %s", exc)

    # Strategy 3: tokenizer.encode with add_special_tokens=False
    try:
        tokens = tokenizer.encode(str(text), add_special_tokens=False)
        return len(tokens)
    except (AttributeError, TypeError, ValueError) as exc:
        logger.debug("count_tokens: encode(add_special_tokens=False) failed: %s", exc)

    logger.warning(
        "All tokenizer strategies failed; falling back to character-based estimate"
    )
    return max(1, len(text) // 4)


@app.post("/v1/messages")
async def create_message(request: MessagesRequest):
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Format messages for Llama
        prompt = format_messages_for_llama(request.messages, request.system)

        # Count input tokens
        input_tokens = count_tokens(prompt)

        if request.stream:
            return StreamingResponse(
                stream_generate_response(request, prompt, input_tokens),
                media_type="text/event-stream",
            )
        else:
            return await generate_response(request, prompt, input_tokens)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/messages/count_tokens")
async def count_tokens_endpoint(request: TokenCountRequest):
    if tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Format messages for token counting
        prompt = format_messages_for_llama(request.messages, request.system)

        # Count tokens
        token_count = count_tokens(prompt)

        return {"input_tokens": token_count}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


async def generate_response(request: MessagesRequest, prompt: str, input_tokens: int):
    """Generate non-streaming response"""
    # Generate text
    # MLX generate function parameters
    response_text = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=request.max_tokens,
        verbose=config.VERBOSE,
    )

    # Count output tokens
    output_tokens = count_tokens(response_text)

    # Create Claude-style response
    response = MessageResponse(
        id="msg_" + str(abs(hash(prompt)))[:8],
        content=[ContentBlockText(text=response_text)],
        model=request.model,
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
    )

    return response


async def stream_generate_response(
    request: MessagesRequest, prompt: str, input_tokens: int
):
    """Generate streaming response"""
    response_id = "msg_" + str(abs(hash(prompt)))[:8]
    full_text = ""

    # Send message start event
    message_start = {
        "type": "message_start",
        "message": {
            "id": response_id,
            "type": "message",
            "role": "assistant",
            "content": [],
            "model": request.model,
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": 0},
        },
    }
    yield f"event: message_start\ndata: {json.dumps(message_start)}\n\n"

    # Send content block start
    content_start = {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    }
    yield f"event: content_block_start\ndata: {json.dumps(content_start)}\n\n"

    # Stream generation
    try:
        for response in stream_generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=request.max_tokens,
        ):
            full_text += response.text

            content_delta = {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": response.text},
            }
            yield f"event: content_block_delta\ndata: {json.dumps(content_delta)}\n\n"
    except Exception:
        logger.error("Error during stream generation", exc_info=True)
        error_event = {
            "type": "error",
            "error": {
                "type": "server_error",
                "message": "An error occurred during text generation.",
            },
        }
        yield f"event: error\ndata: {json.dumps(error_event)}\n\n"
        return

    output_tokens = count_tokens(full_text)

    content_stop = {"type": "content_block_stop", "index": 0}
    yield f"event: content_block_stop\ndata: {json.dumps(content_stop)}\n\n"

    message_delta = {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": output_tokens},
    }
    yield f"event: message_delta\ndata: {json.dumps(message_delta)}\n\n"

    message_stop = {"type": "message_stop"}
    yield f"event: message_stop\ndata: {json.dumps(message_stop)}\n\n"


@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": model is not None}


@app.get("/")
async def root():
    return {
        "message": "Claude Code MLX Proxy",
        "status": "running",
        "model_loaded": model is not None,
    }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG if config.VERBOSE else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger.info("Starting Claude Code MLX Proxy on %s:%d", config.HOST, config.PORT)
    uvicorn.run(app, host=config.HOST, port=config.PORT)
