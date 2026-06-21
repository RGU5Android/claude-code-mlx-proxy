from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from transformers import PreTrainedTokenizerFast
from mlx_lm import load, generate, stream_generate
from mlx_lm.utils import load_model, _download
from mlx_lm.tokenizer_utils import TokenizerWrapper

from config import config
from models import (
    ContentBlockText,
    MessagesRequest,
    TokenCountRequest,
    MessageResponse,
    Usage,
)
from utils import (
    generate_response_id,
    format_sse_event,
    count_tokens,
    build_message_dicts,
)

# Global variables for model and tokenizer
model = None
tokenizer = None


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
        print(
            "Warning: Failed to load tokenizer via AutoTokenizer (TokenizersBackend not "
            "found). This typically means the model was saved with Transformers v5 but an "
            "older version is installed. Upgrading to 'transformers>=5.0.0' is recommended. "
            "Attempting fallback using PreTrainedTokenizerFast..."
        )

    model_path = _download(model_name)
    mlx_model, mlx_config = load_model(model_path)

    hf_tokenizer = PreTrainedTokenizerFast.from_pretrained(
        str(model_path), **tokenizer_config
    )
    eos_token_id = mlx_config.get("eos_token_id")
    tok = TokenizerWrapper(hf_tokenizer, eos_token_ids=eos_token_id)

    return mlx_model, tok


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, tokenizer
    print(f"Loading MLX model: {config.MODEL_NAME}")

    tokenizer_config = {}
    if config.TRUST_REMOTE_CODE:
        tokenizer_config["trust_remote_code"] = True
    if config.EOS_TOKEN:
        tokenizer_config["eos_token"] = config.EOS_TOKEN

    model, tokenizer = _load_model_with_fallback(config.MODEL_NAME, tokenizer_config)
    print("Model loaded successfully!")
    yield
    print("Shutting down...")


app = FastAPI(lifespan=lifespan)


def _ensure_model_loaded():
    """Raise 503 if the model or tokenizer isn't ready."""
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")


def format_prompt(request) -> str:
    """Build a prompt string from a request's messages and system param."""
    formatted_messages = build_message_dicts(request.messages, request.system)

    if tokenizer.chat_template is not None:
        try:
            result = tokenizer.apply_chat_template(
                formatted_messages, add_generation_prompt=True, tokenize=False
            )
            if isinstance(result, str):
                return result
        except Exception:
            pass

    # Fallback formatting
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


@app.post("/v1/messages")
async def create_message(request: MessagesRequest):
    _ensure_model_loaded()

    try:
        prompt = format_prompt(request)
        input_tokens = count_tokens(prompt, tokenizer)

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
    _ensure_model_loaded()

    try:
        prompt = format_prompt(request)
        token_count = count_tokens(prompt, tokenizer)
        return {"input_tokens": token_count}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


async def generate_response(request: MessagesRequest, prompt: str, input_tokens: int):
    """Generate non-streaming response."""
    response_text = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=request.max_tokens,
        verbose=config.VERBOSE,
    )

    output_tokens = count_tokens(response_text, tokenizer)

    return MessageResponse(
        id=generate_response_id(prompt),
        content=[ContentBlockText(text=response_text)],
        model=request.model,
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
    )


async def stream_generate_response(
    request: MessagesRequest, prompt: str, input_tokens: int
):
    """Generate streaming response."""
    response_id = generate_response_id(prompt)
    full_text = ""

    yield format_sse_event("message_start", {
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
    })

    yield format_sse_event("content_block_start", {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    })

    for i, response in enumerate(
        stream_generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=request.max_tokens,
        )
    ):
        full_text += response.text

        yield format_sse_event("content_block_delta", {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": response.text},
        })

    output_tokens = count_tokens(full_text, tokenizer)

    yield format_sse_event("content_block_stop", {
        "type": "content_block_stop",
        "index": 0,
    })

    yield format_sse_event("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": output_tokens},
    })

    yield format_sse_event("message_stop", {"type": "message_stop"})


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
    print(f"Starting Claude Code MLX Proxy on {config.HOST}:{config.PORT}")
    uvicorn.run(app, host=config.HOST, port=config.PORT)
