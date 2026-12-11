"""Configuration settings for ResearchPilot V1/V2 ingestion, retrieval, and agents."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _find_project_root() -> Path:
    """Resolve repository root containing backend/ regardless of working directory."""
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "backend").is_dir():
            return parent
    return Path.cwd()


PROJECT_ROOT = _find_project_root()


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Storage & Cache Paths
    papers_dir: Path = Field(default=PROJECT_ROOT / "data" / "papers")
    parsed_dir: Path = Field(default=PROJECT_ROOT / "data" / "parsed")
    cache_db_path: Path = Field(default=PROJECT_ROOT / "data" / "cache" / "arxiv_cache.db")
    s2_cache_db_path: Path = Field(default=PROJECT_ROOT / "data" / "cache" / "s2_cache.db")
    eval_dir: Path = Field(default=PROJECT_ROOT / "data" / "eval")
    results_dir: Path = Field(default=PROJECT_ROOT / "experiments" / "results")
    qdrant_path: Path = Field(default=PROJECT_ROOT / "qdrant_data")
    qdrant_url: str | None = Field(default=None)
    qdrant_api_key: str | None = Field(default=None)
    qdrant_collection: str = Field(default="researchpilot_chunks")

    # Parsing & Chunking
    min_chars_per_page: int = Field(default=150, ge=1)
    chunk_min_tokens: int = Field(default=300, ge=50)
    chunk_target_tokens: int = Field(default=350, ge=100)
    chunk_max_tokens: int = Field(default=400, ge=150, le=480)
    chunk_overlap_tokens: int = Field(default=50, ge=0)
    chunk_merge_trailing_threshold: int = Field(default=40, ge=0)

    # Retrieval & Reranking Models
    dense_model_name: str = Field(default="BAAI/bge-small-en-v1.5")
    sparse_model_name: str = Field(default="Qdrant/bm25")
    reranker_model_name: str = Field(default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    reranker_max_length: int = Field(default=512, ge=128)
    reranker_min_score: float = Field(default=-4.0)

    # Optional External Academic API Keys
    s2_api_key: str | None = Field(default=None)

    # LLM & Multi-Agent Orchestration (V2)
    gemini_api_key: str | None = Field(default=None)
    planner_verifier_model: str = Field(default="gemini-3.5-flash-lite")
    writer_model: str = Field(default="gemini-3.5-flash-lite")
    writer_thinking_level: str = Field(default="MEDIUM")
    max_verification_iterations: int = Field(default=2, ge=1, le=5)
    allow_arxiv_ingestion: bool = True

    neo4j_uri: str | None = None
    neo4j_user: str = "neo4j"
    neo4j_password: str | None = None
    neo4j_database: str = "neo4j"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    return Settings()

