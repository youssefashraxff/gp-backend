
"""One call to a model API over HTTP.
Supports Gemini, Groq, Mistral and OpenRouter.
Keys come from `.env`.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.shared.tools.base import key, ok_json, request


# ==================================================
# API endpoints
# ==================================================

URL = (
    "https://generativelanguage.googleapis.com"
    "/v1beta/models/{model}:generateContent"
)

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

MISTRAL_URL = "https://api.mistral.ai/v1/chat/completions"

OPENROUTER_URL = (
    "https://openrouter.ai/api/v1/chat/completions"
)

TIMEOUT = 180.0


# ==================================================
# Model pricing (USD per million tokens)
# ==================================================

PRICES = {
    # Gemini
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (0.75, 3.75),

    # Groq
    "openai/gpt-oss-20b": (0.17, 0.36),
    "openai/gpt-oss-120b": (0.33, 0.71),
    "qwen/qwen3.8-27b": (0.80, 4.00),

    # Mistral
    "ministral-3b-latest": (0.10, 0.10),
    "ministral-8b-latest": (0.15, 0.15),
    "ministral-14b-latest": (0.20, 0.20),

    # OpenRouter - Free Judge
    "meta-llama/llama-3.3-70b-instruct:free": (0.0, 0.0),
}


# ==================================================
# Settings
# ==================================================

class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )

    google_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    mistral_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None


@dataclass
class Reply:
    text: str
    cost_usd: float
    seconds: float


def cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> float:

    price_in, price_out = PRICES[model]

    return (
        input_tokens * price_in
        + output_tokens * price_out
    ) / 1_000_000


# ==================================================
# Gemini
# ==================================================

async def _call(
    model: str,
    system: str,
    user: str,
) -> Reply:

    api_key = key(
        LLMSettings().google_api_key,
        "GOOGLE_API_KEY",
    )

    started = time.monotonic()

    response = await request(
        "gemini",
        "POST",
        URL.format(model=model),
        timeout=TIMEOUT,
        headers={
            "x-goog-api-key": api_key
        },
        json={
            "systemInstruction": {
                "parts": [{"text": system}]
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": user}],
                }
            ],
            "generationConfig": {
                "maxOutputTokens": 4000
            },
        },
    )

    body = ok_json(response, "gemini")
    candidate = body["candidates"][0]

    if candidate.get("finishReason") != "STOP":
        raise RuntimeError(
            f"Model did not finish normally: "
            f"{candidate.get('finishReason')}"
        )

    parts = candidate["content"]["parts"]

    text = "".join(
        p["text"]
        for p in parts
        if "text" in p and not p.get("thought")
    ).strip()

    usage = body["usageMetadata"]

    output_tokens = (
        usage.get("candidatesTokenCount", 0)
        + usage.get("thoughtsTokenCount", 0)
    )

    return Reply(
        text,
        cost(
            model,
            usage["promptTokenCount"],
            output_tokens,
        ),
        time.monotonic() - started,
    )


# ==================================================
# Shared OpenAI-compatible HTTP function
# ==================================================

async def _call_chat_api(
    provider: str,
    url: str,
    api_key: str,
    model: str,
    system: str,
    user: str,
    token_parameter: str = "max_tokens",
    temperature: float | None = None,
) -> Reply:

    started = time.monotonic()

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": system,
            },
            {
                "role": "user",
                "content": user,
            },
        ],
        token_parameter: 4000,
    }

    if temperature is not None:
        payload["temperature"] = temperature

    response = await request(
        provider,
        "POST",
        url,
        timeout=TIMEOUT,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
    )

    body = ok_json(response, provider)

    if body.get("error"):
        raise RuntimeError(
            f"{provider} API error: {body['error']}"
        )

    choice = body["choices"][0]

    if choice.get("finish_reason") != "stop":
        raise RuntimeError(
            f"{model} did not finish normally: "
            f"{choice.get('finish_reason')}"
        )

    text = choice["message"].get("content")

    if not isinstance(text, str) or not text.strip():
        raise RuntimeError(
            f"{model} returned no usable text"
        )

    usage = body["usage"]

    return Reply(
        text.strip(),
        cost(
            model,
            usage["prompt_tokens"],
            usage["completion_tokens"],
        ),
        time.monotonic() - started,
    )


# ==================================================
# Groq
# ==================================================

async def _call_groq(
    model: str,
    system: str,
    user: str,
) -> Reply:

    api_key = key(
        LLMSettings().groq_api_key,
        "GROQ_API_KEY",
    )

    return await _call_chat_api(
        provider="groq",
        url=GROQ_URL,
        api_key=api_key,
        model=model,
        system=system,
        user=user,
        token_parameter="max_completion_tokens",
    )


# ==================================================
# Mistral
# ==================================================

async def _call_mistral(
    model: str,
    system: str,
    user: str,
) -> Reply:

    api_key = key(
        LLMSettings().mistral_api_key,
        "MISTRAL_API_KEY",
    )

    return await _call_chat_api(
        provider="mistral",
        url=MISTRAL_URL,
        api_key=api_key,
        model=model,
        system=system,
        user=user,
        token_parameter="max_tokens",
    )


# ==================================================
# OpenRouter - Llama Judge
# ==================================================

async def _call_openrouter(
    model: str,
    system: str,
    user: str,
) -> Reply:

    api_key = key(
        LLMSettings().openrouter_api_key,
        "OPENROUTER_API_KEY",
    )

    return await _call_chat_api(
        provider="openrouter",
        url=OPENROUTER_URL,
        api_key=api_key,
        model=model,
        system=system,
        user=user,
        token_parameter="max_completion_tokens",
        temperature=0.0,
    )


# ==================================================
# Model Router
# ==================================================

def call_model(
    model: str,
    system: str,
    user: str,
) -> Reply:

    if model not in PRICES:
        raise ValueError(
            f"Unknown model '{model}'. "
            f"Use one of {sorted(PRICES)}"
        )

    if model.startswith("gemini-"):
        send = _call

    elif model.startswith(("openai/", "qwen/")):
        send = _call_groq

    elif model.startswith("ministral-"):
        send = _call_mistral

    elif model.startswith("meta-llama/"):
        send = _call_openrouter

    else:
        raise ValueError(
            f"No provider configured for '{model}'"
        )

    return asyncio.run(
        send(model, system, user)
    )
