"""One way to create a chat model for every agent, through OpenRouter."""

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.shared.settings import settings

OPENROUTER_URL = "https://openrouter.ai/api/v1"

# The longest answer a model may write, unless the agent asks for another. Without a limit,
# OpenRouter reserves the model's whole output window (65,536 tokens for some) for every call
# and refuses it up front (402) when the key's credits can't cover that much, even though the
# answer would be far shorter. That stopped Market research on 12 Dec.
MAX_TOKENS = 16000


def openrouter(model: str, **kwargs) -> ChatOpenAI:
    kwargs.setdefault("max_tokens", MAX_TOKENS)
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
