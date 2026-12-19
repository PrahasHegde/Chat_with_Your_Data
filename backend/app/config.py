"""Application settings. Every field can be overridden by an environment variable or `.env`."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from pydantic import AliasChoices, BeforeValidator, Field
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT / ".env"


def _split(value):
    return (
        [item.strip() for item in value.split(",") if item.strip()]
        if isinstance(value, str)
        else value
    )


# Written as a, b, c in the environment.
StringList = Annotated[list[str], NoDecode, BeforeValidator(_split)]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE, env_ignore_empty=True, extra="ignore", populate_by_name=True
    )

    host: str = "127.0.0.1"
    port: int = 8010
    data_dir: Path = ROOT / "data"
    # A Postgres address. Empty means SQLite and plain files in data_dir.
    database_url: str | None = Field(
        default=None, validation_alias=AliasChoices("DATABASE_URL", "POSTGRES_URL")
    )
    # Set by vercel_app.py: work must finish with the request that started it.
    serverless: bool = False
    frontend_dist: Path = ROOT / "frontend" / "dist"

    # Required when listening beyond this machine. Empty means no sign-in.
    app_password: Annotated[str, Field(min_length=10)] | None = None
    # Public host names, such as chat.example.com. This machine's own names always work.
    allowed_hosts: StringList = []

    # LLM. The first model is the default and the last one, ideally small, prepares searches.
    # When a model is at its rate limit, the others stand in.
    llm_provider: str = "groq"
    llm_models: StringList = [
        "openai/gpt-oss-120b",
        # The same model with less thinking. Avoid ":high" on Groq's free plan: on harder questions
        # it uses up the length of a reply before writing anything.
        "openai/gpt-oss-120b:low",
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
    ]
    llm_temperature: float = 0.0
    history_turns: int = 3

    # Ingestion
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    models_dir: Path | None = None  # where the model is kept; empty means data_dir/models
    max_upload_mb: int = 50
    chunk_size: int = 1000
    chunk_overlap: int = 150
    ocr_enabled: bool = True
    tesseract_cmd: str | None = None

    # Retrieval
    # How many of the best matches are read together with the text around them.
    retrieval_k: int = 6
    retrieval_candidates: int = 24
    # How much text to answer a question from.
    context_chars: int = 11_000
    # When everything in scope fits in this many characters, send all of it instead of searching.
    full_context_chars: int = 16_000

    @property
    def models_path(self) -> Path:
        return self.models_dir or self.data_dir / "models"


@lru_cache
def get_settings() -> Settings:
    # Provider SDKs read their API keys (GROQ_API_KEY, ...) straight from the environment.
    load_dotenv(ENV_FILE)
    return Settings()
