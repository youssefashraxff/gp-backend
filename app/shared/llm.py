"""One way to create a chat model for every agent, through OpenRouter."""

from langchain_openai import ChatOpenAI

from app.shared.settings import settings


def openrouter(model: str, **kwargs) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        base_url="https://openrouter.ai/api/v1",
        api_key=settings.openrouter_api_key,
        **kwargs,
    )
