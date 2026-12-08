"""One model turn with tools, for Gemini, Groq, Mistral and OpenRouter."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from app.shared.tools.base import key, ok_json, request
from experiments.site_analysis.llm import (
    GROQ_URL,
    MISTRAL_URL,
    OPENROUTER_URL,
    PRICES,
    TIMEOUT,
    URL,
    LLMSettings,
    cost,
)


@dataclass
class ToolCall:
    id: str
    name: str


@dataclass
class Turn:
    text: str
    calls: list[ToolCall]
    message: dict[str, Any]  # the model's own message, sent back in the next turn
    cost_usd: float
    seconds: float


def user_turn(model: str, text: str) -> dict[str, Any]:
    if not model.startswith("gemini-"):
        return {"role": "user", "content": text}
    return {"role": "user", "parts": [{"text": text}]}


def tool_turns(model: str, results: list[tuple[ToolCall, dict]]) -> list[dict[str, Any]]:
    """The tool results, in the shape each provider expects."""
    if not model.startswith("gemini-"):
        return [
            {"role": "tool", "tool_call_id": call.id, "name": call.name, "content": json.dumps(out)}
            for call, out in results
        ]
    parts = []
    for call, out in results:
        response: dict[str, Any] = {"name": call.name, "response": out}
        if call.id:
            response["id"] = call.id
        parts.append({"functionResponse": response})
    return [{"role": "user", "parts": parts}]


async def _gemini(model: str, system: str, history: list, tools: dict[str, str]) -> Turn:
    api_key = key(LLMSettings().google_api_key, "GOOGLE_API_KEY")
    started = time.monotonic()
    declarations = [{"name": name, "description": text} for name, text in tools.items()]
    response = await request(
        "gemini",
        "POST",
        URL.format(model=model),
        timeout=TIMEOUT,
        headers={"x-goog-api-key": api_key},
        json={
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": history,
            "tools": [{"functionDeclarations": declarations}],
            "generationConfig": {"maxOutputTokens": 1600},
        },
    )
    body = ok_json(response, "gemini")
    candidate = body["candidates"][0]
    if candidate.get("finishReason") != "STOP":
        raise RuntimeError(f"model did not finish normally: {candidate.get('finishReason')}")
    # Sent back unchanged: Gemini 3 rejects the next turn without its thought signatures.
    message = candidate["content"]
    parts = message["parts"]
    calls = [
        ToolCall(p["functionCall"].get("id", ""), p["functionCall"]["name"])
        for p in parts
        if "functionCall" in p
    ]
    text = "".join(p["text"] for p in parts if "text" in p and not p.get("thought")).strip()
    usage = body["usageMetadata"]
    output_tokens = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
    spent = cost(model, usage["promptTokenCount"], output_tokens)
    return Turn(text, calls, message, spent, time.monotonic() - started)


async def _chat_api(model: str, system: str, history: list, tools: dict[str, str]) -> Turn:
    options = {}
    model_id = model
    if model.startswith("openrouter/"):
        provider, url, token_limit = "openrouter", OPENROUTER_URL, "max_tokens"
        model_id = model.removeprefix("openrouter/")
        api_key = key(LLMSettings().openrouter_api_key, "OPENROUTER_API_KEY")
        options = {"provider": {"require_parameters": True}}
    elif model.startswith("ministral-"):
        provider, url, token_limit = "mistral", MISTRAL_URL, "max_tokens"
        api_key = key(LLMSettings().mistral_api_key, "MISTRAL_API_KEY")
    else:
        provider, url, token_limit = "groq", GROQ_URL, "max_completion_tokens"
        api_key = key(LLMSettings().groq_api_key, "GROQ_API_KEY")
    started = time.monotonic()
    no_arguments = {"type": "object", "properties": {}}
    response = await request(
        provider,
        "POST",
        url,
        timeout=TIMEOUT,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model_id,
            "messages": [{"role": "system", "content": system}, *history],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": name, "description": text, "parameters": no_arguments},
                }
                for name, text in tools.items()
            ],
            token_limit: 1600,
            **options,
        },
    )
    body = ok_json(response, provider)
    choice = body["choices"][0]
    if choice.get("finish_reason") not in ("stop", "tool_calls"):
        raise RuntimeError(f"model did not finish normally: {choice.get('finish_reason')}")
    raw = choice["message"]
    message = {"role": "assistant", "content": raw.get("content") or ""}
    if raw.get("tool_calls"):
        message["tool_calls"] = raw["tool_calls"]
    if provider == "openrouter" and raw.get("reasoning_details"):
        message["reasoning_details"] = raw["reasoning_details"]
    calls = [ToolCall(c["id"], c["function"]["name"]) for c in raw.get("tool_calls") or []]
    usage = body["usage"]
    if provider == "openrouter":
        spent = float(usage["cost"])
    else:
        spent = cost(model, usage["prompt_tokens"], usage["completion_tokens"])
    # Some models (such as Qwen) can put their thinking inside the answer.
    text = re.sub(r"<think>.*?</think>", "", message["content"], flags=re.DOTALL).strip()
    return Turn(text, calls, message, spent, time.monotonic() - started)


async def model_turn(model: str, system: str, history: list, tools: dict[str, str]) -> Turn:
    if model == "openrouter/":
        raise ValueError("Pass an OpenRouter model as openrouter/<model id>")
    if model not in PRICES and not model.startswith("openrouter/"):
        raise ValueError(f"unknown model '{model}'. Use one of {sorted(PRICES)}")
    send = _gemini if model.startswith("gemini-") else _chat_api
    return await send(model, system, history, tools)
