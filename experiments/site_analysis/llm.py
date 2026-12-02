"""One call to a model API over HTTP: Gemini or Groq. Keys come from `.env`."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.shared.tools.base import key, ok_json, request

URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
TIMEOUT = 180.0  # above spec 5.6's 60 s: gemini-3.8-flash timed out at 60 s
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
# Paid-tier USD per million tokens (input, output), from the providers' pricing pages.
# On the free tier you pay nothing; this shows what a run would cost in production.
PRICES = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "openai/gpt-oss-120b": (0.15, 0.60),  # served by Groq
}


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    google_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None


@dataclass
class Reply:
    text: str
    cost_usd: float
    seconds: float


def cost(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


async def _call(model: str, system: str, user: str) -> Reply:
    api_key = key(LLMSettings().google_api_key, "GOOGLE_API_KEY")
    started = time.monotonic()
    # No temperature is sent: run each setup several times to see how much answers vary.
    response = await request(
        "gemini",
        "POST",
        URL.format(model=model),
        timeout=TIMEOUT,
        headers={"x-goog-api-key": api_key},
        json={
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"maxOutputTokens": 4000},  # includes hidden thinking
        },
    )
    body = ok_json(response, "gemini")
    candidate = body["candidates"][0]
    if candidate.get("finishReason") != "STOP":
        raise RuntimeError(f"model did not finish normally: {candidate.get('finishReason')}")
    parts = candidate["content"]["parts"]
    text = "".join(p["text"] for p in parts if "text" in p and not p.get("thought")).strip()
    usage = body["usageMetadata"]
    output_tokens = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
    return Reply(
        text,
        cost(model, usage["promptTokenCount"], output_tokens),
        time.monotonic() - started,
    )


async def _call_groq(model: str, system: str, user: str) -> Reply:
    api_key = key(LLMSettings().groq_api_key, "GROQ_API_KEY")
    started = time.monotonic()
    response = await request(
        "groq",
        "POST",
        GROQ_URL,
        timeout=TIMEOUT,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_completion_tokens": 4000,  # includes hidden reasoning
        },
    )
    body = ok_json(response, "groq")
    choice = body["choices"][0]
    if choice.get("finish_reason") != "stop":
        raise RuntimeError(f"model did not finish normally: {choice.get('finish_reason')}")
    usage = body["usage"]
    return Reply(
        choice["message"]["content"].strip(),
        cost(model, usage["prompt_tokens"], usage["completion_tokens"]),
        time.monotonic() - started,
    )


def call_model(model: str, system: str, user: str) -> Reply:
    if model not in PRICES:
        raise ValueError(f"unknown model '{model}'. Use one of {sorted(PRICES)} or 'none'")
    send = _call_groq if model.startswith("openai/") else _call
    return asyncio.run(send(model, system, user))
