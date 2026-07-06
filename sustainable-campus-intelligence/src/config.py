"""
src/config.py
─────────────
Centralised application configuration loaded from environment variables.

All settings are defined here as a single Pydantic Settings model so that:
  - Every module imports from one place (no scattered os.getenv calls)
  - Missing required variables raise clear errors at startup
  - Defaults are explicit and documented
"""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings

# Load .env file if present (no-op in production where vars are injected)
load_dotenv()


class Settings(BaseSettings):
    """
    Application-wide settings resolved from environment variables.

    Usage:
        from src.config import settings
        print(settings.model_name)
    """

    # ── LLM ──────────────────────────────────────────────────────────────────
    openai_api_key: str = Field(
        default=...,
        description="OpenAI API key — required",
        env="OPENAI_API_KEY",
    )
    model_name: str = Field(
        default="gpt-4o",
        description="OpenAI chat model identifier",
        env="MODEL_NAME",
    )
    max_tokens: int = Field(
        default=1024,
        description="Maximum tokens in LLM response",
        env="MAX_TOKENS",
    )
    temperature: float = Field(
        default=0.1,
        description="LLM sampling temperature (0 = deterministic)",
        env="TEMPERATURE",
    )

    # ── Vector Store ─────────────────────────────────────────────────────────
    chroma_db_path: str = Field(
        default="./chroma_db",
        description="Filesystem path for ChromaDB persistence",
        env="CHROMA_DB_PATH",
    )
    chroma_collection_name: str = Field(
        default="sustainability_docs",
        description="ChromaDB collection name",
        env="CHROMA_COLLECTION_NAME",
    )

    # ── Embeddings ────────────────────────────────────────────────────────────
    embedding_model_name: str = Field(
        default="all-MiniLM-L6-v2",
        description="HuggingFace sentence-transformers model name",
        env="EMBEDDING_MODEL_NAME",
    )

    # ── Chunking ─────────────────────────────────────────────────────────────
    chunk_size: int = Field(
        default=1000,
        description="Characters per text chunk",
        env="CHUNK_SIZE",
    )
    chunk_overlap: int = Field(
        default=200,
        description="Character overlap between consecutive chunks",
        env="CHUNK_OVERLAP",
    )

    # ── Retrieval ─────────────────────────────────────────────────────────────
    top_k_results: int = Field(
        default=5,
        description="Number of top chunks retrieved per query",
        env="TOP_K_RESULTS",
    )

    # ── Application ───────────────────────────────────────────────────────────
    log_level: str = Field(
        default="INFO",
        description="Logging verbosity level",
        env="LOG_LEVEL",
    )
    upload_dir: str = Field(
        default="./data/uploads",
        description="Directory for temporary PDF storage",
        env="UPLOAD_DIR",
    )

    # ── Validators ────────────────────────────────────────────────────────────
    @field_validator("temperature")
    @classmethod
    def validate_temperature(cls, v: float) -> float:
        if not 0.0 <= v <= 2.0:
            raise ValueError("temperature must be between 0.0 and 2.0")
        return v

    @field_validator("top_k_results")
    @classmethod
    def validate_top_k(cls, v: int) -> int:
        if v < 1:
            raise ValueError("top_k_results must be at least 1")
        return v

    @field_validator("chunk_size")
    @classmethod
    def validate_chunk_size(cls, v: int) -> int:
        if v < 100:
            raise ValueError("chunk_size must be at least 100 characters")
        return v

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
        "extra": "ignore",
    }

    def ensure_directories(self) -> None:
        """Create required directories if they do not exist."""
        for path_str in [self.chroma_db_path, self.upload_dir]:
            Path(path_str).mkdir(parents=True, exist_ok=True)


# Module-level singleton — import this everywhere
settings = Settings()
settings.ensure_directories()
