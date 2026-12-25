"""Application configuration and structured logging setup."""

from __future__ import annotations

import logging
import sys
from functools import lru_cache

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly typed environment configuration for Cine-Graph AI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Neo4j AuraDB Free
    neo4j_uri: str = Field(..., alias="NEO4J_URI")
    neo4j_username: str = Field(default="neo4j", alias="NEO4J_USERNAME")
    neo4j_password: str = Field(..., alias="NEO4J_PASSWORD")
    neo4j_database: str = Field(default="neo4j", alias="NEO4J_DATABASE")

    # TMDB Free Non-Commercial API (required for ingestion, optional at UI runtime)
    tmdb_read_access_token: str = Field(default="", alias="TMDB_READ_ACCESS_TOKEN")

    # Local Ollama (native macOS Apple Silicon or host.docker.internal via Docker)
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        alias="OLLAMA_BASE_URL",
    )
    ollama_chat_model: str = Field(default="qwen3.5:4b", alias="OLLAMA_CHAT_MODEL")
    ollama_embed_model: str = Field(
        default="nomic-embed-text",
        alias="OLLAMA_EMBED_MODEL",
    )
    ollama_num_ctx: int = Field(
        default=4096,
        ge=1024,
        le=16384,
        alias="OLLAMA_NUM_CTX",
    )
    ollama_timeout_seconds: float = Field(
        default=120.0,
        ge=10.0,
        alias="OLLAMA_TIMEOUT_SECONDS",
    )

    # Dataset & Vector Index
    min_imdb_votes: int = Field(
        default=25000,
        ge=100,
        validation_alias=AliasChoices("MIN_IMDb_VOTES", "MIN_IMDB_VOTES"),
    )
    embedding_dimensions: int = Field(
        default=768,
        ge=64,
        alias="EMBEDDING_DIMENSIONS",
    )

    # Observability
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    @field_validator("ollama_base_url")
    @classmethod
    def _strip_trailing_slash(cls, value: str) -> str:
        return value.rstrip("/")

    @field_validator("neo4j_uri")
    @classmethod
    def _validate_neo4j_uri(cls, value: str) -> str:
        allowed_prefixes = ("neo4j://", "neo4j+s://", "neo4j+ssc://", "bolt://", "bolt+s://")
        if not value.startswith(allowed_prefixes):
            raise ValueError(
                f"NEO4J_URI must start with one of {allowed_prefixes}. Got: {value!r}"
            )
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings loaded from environment / .env."""
    return Settings()  # type: ignore[call-arg]


def setup_logging(level: str = "INFO") -> None:
    """Configure consistent structured logging across CLI scripts and Streamlit."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)
    root_logger.setLevel(numeric_level)
    logging.getLogger("neo4j").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
