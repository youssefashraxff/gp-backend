from langchain_google_genai import ChatGoogleGenerativeAI  # pyright: ignore[reportMissingImports]
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.shared.tools.base import key


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    google_api_key: SecretStr | None = None


def gemini(model: str) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model,
        api_key=key(LLMSettings().google_api_key, "GOOGLE_API_KEY"),
        timeout=180,
    )