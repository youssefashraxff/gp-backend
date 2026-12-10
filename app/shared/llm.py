"""One way to create a chat model for every agent, through OpenRouter."""

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.shared.settings import settings

OPENROUTER_URL = "https://openrouter.ai/api/v1"


def openrouter(model: str, **kwargs) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        base_url=OPENROUTER_URL,
        api_key=settings.openrouter_api_key,
        **kwargs,
    )


def openrouter_embeddings(model: str = "openai/text-embedding-3-small") -> OpenAIEmbeddings:
    """Text -> vector model, for comparing meaning (e.g. app/shared/dedup.py)."""
    return OpenAIEmbeddings(
        model=model,
        base_url=OPENROUTER_URL,
        api_key=settings.openrouter_api_key,
        # Send plain text: OpenRouter doesn't take the token ids langchain sends by default.
        check_embedding_ctx_length=False,
    )
