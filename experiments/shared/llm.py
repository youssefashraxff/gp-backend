"""One way to call any LLM from the experiments, so models from different providers can be
compared with the same code.

Every provider here speaks the OpenAI "chat completions" format, so one small HTTP client
covers all of them. A model is written as `<provider>/<model id>`:

    openrouter/google/gemini-2.5-flash   one key, almost every model (easiest for comparing)
    openai/gpt-4.1-mini
    gemini/gemini-2.5-flash
    anthropic/claude-sonnet-4-5
    deepseek/deepseek-chat
    groq/openai/gpt-oss-120b             open model, very fast and cheap
    ollama/gpt-oss:20b                   runs on your own machine (no key, no cost)

Keys come from `.env` (OPENROUTER_API_KEY, OPENAI_API_KEY, GOOGLE_API_KEY,
ANTHROPIC_API_KEY, DEEPSEEK_API_KEY, GROQ_API_KEY). Never commit them. Ollama needs no key.

Every call returns an `LLMReply` with the tokens, seconds and (when known) cost, so the
experiment can log how expensive and slow each model is.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PRICES_FILE = Path(__file__).resolve().parent / "model_prices.json"
TIMEOUT = 600.0  # slow models (e.g. Gemini 3.8 Flash synthesis) take 2-4 minutes
# Free tiers have low per-minute limits: a 429 waits and retries instead of failing the run.
RETRY_STATUS = {429, 500, 502, 503, 504}
ATTEMPTS = 5
WAIT_SECONDS = 15.0  # when the provider doesn't say how long (Retry-After)


class _Keys(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openrouter_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    deepseek_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    cloudflare_api_token: SecretStr | None = None
    cloudflare_account_id: str = ""


# provider -> (chat completions URL, key field, supports response_format json_object)
PROVIDERS: dict[str, tuple[str, str, bool]] = {
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "openrouter_api_key", True),
    "openai": ("https://api.openai.com/v1/chat/completions", "openai_api_key", True),
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "google_api_key",
        True,
    ),
    "anthropic": ("https://api.anthropic.com/v1/chat/completions", "anthropic_api_key", False),
    "deepseek": ("https://api.deepseek.com/chat/completions", "deepseek_api_key", True),
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "groq_api_key", True),
    "ollama": ("http://localhost:11434/v1/chat/completions", "", True),  # local, no key
        "cloudflare": (  # free daily allowance
        "https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1/chat/completions",
        "cloudflare_api_token",
        False,
    ),
}


@dataclass
class LLMReply:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    seconds: float
    cost_usd: float | None  # None when the price isn't known (add it to model_prices.json)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# What the pipeline needs from an LLM: (model, system prompt, user message) -> reply.
# Tests pass a fake with the same shape.
LLM = Callable[[str, str, str], LLMReply]


class LLMError(Exception):
    pass


class ToolCallRejected(LLMError):
    """The provider refused the model's own tool call (Groq: HTTP 400 `tool_use_failed`,
    e.g. arguments that aren't JSON, or calling a tool when told not to). That is the
    model misusing the tool, so it is counted, not treated as a crashed run."""


EFFORTS = {"none", "minimal", "low", "medium", "high"}


def split_effort(model: str) -> tuple[str, str | None]:
    """'gemini/gemini-3.8-flash@low' -> ('gemini/gemini-3.8-flash', 'low').

    The suffix sets `reasoning_effort` (how much the model thinks before answering), which
    caps the time and output tokens of thinking models. It stays part of the model name in
    the results, so '@low' and the default are compared as separate variants."""
    base, sep, effort = model.rpartition("@")
    if sep and effort in EFFORTS:
        return base, effort
    return model, None


def split_model(model: str) -> tuple[str, str]:
    model = split_effort(model)[0]
    provider, _, model_id = model.partition("/")
    if provider not in PROVIDERS or not model_id:
        raise LLMError(
            f"Model '{model}' must be '<provider>/<model id>' with provider in {sorted(PROVIDERS)}"
        )
    return provider, model_id


def price(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Cost from model_prices.json (USD per 1M input / output tokens), or None if missing."""
    if not PRICES_FILE.exists():
        return None
    model = split_effort(model)[0]  # '@low' doesn't change the price per token
    prices = json.loads(PRICES_FILE.read_text(encoding="utf-8")).get("prices", {})
    if model not in prices:
        return None
    per_in, per_out = prices[model]
    return round((input_tokens * per_in + output_tokens * per_out) / 1_000_000, 6)


def _post(model: str, body: dict[str, Any]) -> tuple[dict[str, Any], float, str]:
    """POST a chat completions body; returns (response JSON, seconds, provider)."""
    provider, model_id = split_model(model)
    url, key_field, _ = PROVIDERS[provider]
    secret = getattr(_Keys(), key_field) if key_field else SecretStr("local")
    if secret is None or not secret.get_secret_value():
        raise LLMError(f"{key_field.upper()} is not set in .env")
    url = url.replace("{account}", _Keys().cloudflare_account_id)
    body = {"model": model_id, **body}
    effort = split_effort(model)[1]
    if effort:
        body["reasoning_effort"] = effort
    if provider == "openrouter":
        body["usage"] = {"include": True}  # OpenRouter then reports the real cost
    waited = 0.0
    for attempt in range(ATTEMPTS):
        started = time.perf_counter()
        try:
            r = httpx.post(
                url,
                json=body,
                headers={"Authorization": f"Bearer {secret.get_secret_value()}"},
                timeout=TIMEOUT,
            )
        except httpx.TimeoutException as exc:
            raise LLMError(f"{provider}: {type(exc).__name__}") from exc
        except httpx.TransportError as exc:
            # A dropped connection (ReadError, ConnectError, RemoteProtocolError) says
            # nothing about the model: wait and send the same request again.
            if attempt == ATTEMPTS - 1:
                raise LLMError(f"{provider}: {type(exc).__name__}") from exc
            time.sleep(WAIT_SECONDS)
            continue
        except httpx.HTTPError as exc:
            raise LLMError(f"{provider}: {type(exc).__name__}") from exc
        if r.status_code not in RETRY_STATUS or attempt == ATTEMPTS - 1:
            break
        try:
            wait = float(r.headers.get("retry-after") or WAIT_SECONDS)
        except ValueError:
            wait = WAIT_SECONDS
        wait = min(wait, 120.0)
        waited += wait
        time.sleep(wait)
    # Model time only: rate-limit waits are not the model's slowness.
    seconds = round(time.perf_counter() - started, 2)
    if r.is_error:
        message = f"{provider}: HTTP {r.status_code}: {r.text[:300]}"
        if r.status_code == 400 and "tool_use_failed" in r.text:
            raise ToolCallRejected(message)
        raise LLMError(message)
    return r.json(), seconds, provider


def _usage(model: str, data: dict[str, Any], provider: str) -> tuple[int, int, float | None]:
    usage = data.get("usage") or {}
    in_tok = int(usage.get("prompt_tokens") or 0)
    out_tok = int(usage.get("completion_tokens") or 0)
    cost = usage.get("cost") if provider == "openrouter" else None
    return in_tok, out_tok, float(cost) if cost is not None else price(model, in_tok, out_tok)


def chat(
    model: str,
    system: str,
    user: str,
    *,
    json_mode: bool = True,
    temperature: float | None = None,
    max_tokens: int = 8000,
    reasoning_max_tokens: int | None = None,
) -> LLMReply:
    """Send one system + user message and return the reply text with its usage.

    `reasoning_max_tokens` caps a thinking model's reasoning (OpenRouter only), so thinking
    can't use up `max_tokens` and cut the answer off."""
    body: dict[str, Any] = {
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens,
    }
    if reasoning_max_tokens is not None:
        if split_model(model)[0] != "openrouter":
            raise LLMError(f"reasoning_max_tokens is only supported through OpenRouter: {model}")
        body["reasoning"] = {"max_tokens": reasoning_max_tokens}
    if temperature is not None:  # some reasoning models reject a temperature
        body["temperature"] = temperature
    if json_mode and PROVIDERS[split_model(model)[0]][2]:
        body["response_format"] = {"type": "json_object"}
    data, seconds, provider = _post(model, body)
    in_tok, out_tok, cost = _usage(model, data, provider)
    return LLMReply(
        text=data["choices"][0]["message"].get("content") or "",
        model=model,
        input_tokens=in_tok,
        output_tokens=out_tok,
        seconds=seconds,
        cost_usd=cost,
    )


@dataclass
class ToolTurn:
    """One model turn in a tool-calling conversation."""

    message: dict[str, Any]  # the assistant message, to append to the conversation as is
    tool_calls: list[dict[str, Any]]  # [{"id", "name", "arguments" (raw string)}]
    reply: LLMReply  # text, tokens, seconds, cost of this turn


# (model, messages, tools, tool_choice) -> one turn. Tests pass a fake with the same shape.
ToolLLM = Callable[[str, list[dict[str, Any]], list[dict[str, Any]], str], ToolTurn]


def chat_tools(
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    tool_choice: str = "auto",
    max_tokens: int = 4000,
    *,
    parallel_tool_calls: bool | None = None,
) -> ToolTurn:
    """One turn of native tool calling (OpenAI `tools` format, which every provider here
    accepts). The model decides whether to call a tool, which one, and with what."""
    # Tools stay in the request even with tool_choice "none": some providers reject a
    # conversation holding tool calls when no tools are defined.
    body: dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "tools": tools,
        "tool_choice": tool_choice,
    }
    if parallel_tool_calls is not None:
        body["parallel_tool_calls"] = parallel_tool_calls
    data, seconds, provider = _post(model, body)
    message = data["choices"][0]["message"]
    calls = [
        {
            "id": c.get("id") or f"call_{i}",
            "name": (c.get("function") or {}).get("name", ""),
            "arguments": (c.get("function") or {}).get("arguments") or "",
        }
        for i, c in enumerate(message.get("tool_calls") or [])
    ]
    in_tok, out_tok, cost = _usage(model, data, provider)
    clean = {"role": "assistant", "content": message.get("content")}
    if message.get("tool_calls"):
        clean["tool_calls"] = message["tool_calls"]
    return ToolTurn(
        clean, calls, LLMReply(message.get("content") or "", model, in_tok, out_tok, seconds, cost)
    )


EMBED_PROVIDERS: dict[str, tuple[str, str]] = {
    "openrouter": ("https://openrouter.ai/api/v1/embeddings", "openrouter_api_key"),
    "openai": ("https://api.openai.com/v1/embeddings", "openai_api_key"),
}


def embed(
    texts: Sequence[str],
    model: str = "openrouter/openai/text-embedding-3-small",
    *,
    timeout: float = 60.0,
) -> list[list[float]]:
    """Embed `texts` via OpenRouter (or OpenAI) in batches of 64; fails loudly if key is missing."""
    if not texts:
        return []
    provider, model_id = split_model(model)
    if provider not in EMBED_PROVIDERS:
        raise LLMError(f"Embeddings not supported for provider '{provider}'")
    url, key_field = EMBED_PROVIDERS[provider]
    secret = getattr(_Keys(), key_field)
    if secret is None or not secret.get_secret_value():
        raise LLMError(f"{key_field.upper()} is not set in .env")
    headers = {"Authorization": f"Bearer {secret.get_secret_value()}"}

    vectors: list[list[float]] = []
    for start in range(0, len(texts), 64):
        chunk = [(t or "").strip() or " " for t in texts[start : start + 64]]
        for attempt in range(ATTEMPTS):
            try:
                r = httpx.post(
                    url, json={"model": model_id, "input": chunk}, headers=headers, timeout=timeout
                )
            except httpx.TransportError as exc:
                if attempt == ATTEMPTS - 1:
                    raise LLMError(f"{provider} embed: {type(exc).__name__}") from exc
                time.sleep(WAIT_SECONDS)
                continue
            except httpx.HTTPError as exc:
                raise LLMError(f"{provider} embed: {type(exc).__name__}") from exc
            if r.status_code not in RETRY_STATUS or attempt == ATTEMPTS - 1:
                break
            time.sleep(WAIT_SECONDS)
        if r.is_error:
            raise LLMError(f"{provider} embed HTTP {r.status_code}: {r.text[:200]}")
        data = sorted(r.json().get("data") or [], key=lambda item: int(item.get("index", 0)))
        vectors.extend([float(x) for x in item["embedding"]] for item in data)
    return vectors


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_json(text: str) -> dict[str, Any]:
    """The JSON object in a reply, tolerating ```json fences and text around it."""
    cleaned = _FENCE.sub("", text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise LLMError("The reply has no JSON object") from None
        try:
            return json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMError(f"The reply's JSON is invalid: {exc}") from None
