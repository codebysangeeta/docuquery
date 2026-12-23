"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed settings with free-tier-friendly defaults."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: SecretStr | None = Field(default=None, validation_alias="GEMINI_API_KEY")
    gemini_model: str = Field(
        default="gemini-3.5-flash-lite",
        validation_alias="GEMINI_MODEL",
    )
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        validation_alias="EMBEDDING_MODEL",
    )
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        validation_alias="RERANKER_MODEL",
    )
    chunk_size: int = Field(default=900, ge=100, validation_alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=150, ge=0, validation_alias="CHUNK_OVERLAP")
    top_k: int = Field(default=5, ge=1, le=20, validation_alias="TOP_K")
    candidate_k: int = Field(default=20, ge=1, le=100, validation_alias="CANDIDATE_K")
    use_reranker: bool = Field(default=True, validation_alias="USE_RERANKER")

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""

    return Settings()
