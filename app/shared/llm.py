"""Chat models for all agents, through OpenRouter."""

from typing import Any

from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from app.shared.settings import settings


class OpenRouterChat(ChatOpenAI):
    """Keeps `reasoning_details`, which ChatOpenAI drops and Gemini needs after a tool call."""

    def _create_chat_result(self, response: Any, generation_info: Any = None):
        result = super()._create_chat_result(response, generation_info)
        body = response if isinstance(response, dict) else response.model_dump()
        for generation, choice in zip(result.generations, body["choices"], strict=True):
            details = choice["message"].get("reasoning_details")
            if details:
                generation.message.additional_kwargs["reasoning_details"] = details
        return result

    def _get_request_payload(self, input_: Any, *, stop: Any = None, **kwargs: Any) -> dict:
        messages = self._convert_input(input_).to_messages()
        payload = super()._get_request_payload(messages, stop=stop, **kwargs)
        for message, sent in zip(messages, payload["messages"], strict=True):
            if isinstance(message, AIMessage):
                details = message.additional_kwargs.get("reasoning_details")
                if details:
                    sent["reasoning_details"] = details
        return payload


def openrouter(model: str, **kwargs: Any) -> OpenRouterChat:
    return OpenRouterChat(
        model=model,
        base_url="https://openrouter.ai/api/v1",
        api_key=settings.openrouter_api_key,
        **kwargs,
    )