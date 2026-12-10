from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    temporal_address: str
    temporal_namespace: str

    cors_origins: list[str] = ["http://localhost:4200"]

    # Postgres for the LangGraph checkpointer (spec 5.4, Q2). None: in-memory checkpointer,
    # for local runs and tests only (a run paused for the expert is lost on restart).
    database_url: SecretStr | None = None

    # Supabase (app/shared/db.py). Also read from the process environment by db.get_client.
    supabase_url: str | None = None
    supabase_service_key: SecretStr | None = None

    # Research tools (app/shared/tools). Optional so the app starts without them; a tool
    # called without its key returns an error result, which the agent escalates.
    google_maps_api_key: SecretStr | None = None  # Places (New), Routes, Elevation
    serper_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None  # LLM calls (app/shared/llm.py)
    osm_cache_path: Path = Path("data/osm/osm_cache.json.gz")  # built by scripts/build_osm_cache.py


settings = Settings()  # type: ignore[call-arg]
