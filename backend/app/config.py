"""Application configuration using Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict

_BACKEND_ROOT = Path(__file__).resolve().parent.parent
_BACKEND_ENV_FILE = _BACKEND_ROOT / ".env"


def resolve_backend_path(raw_path: str) -> Path:
    """Resolve an absolute path or a relative path anchored to backend/ when absent from CWD."""
    p = Path(raw_path)
    if p.is_absolute():
        return p
    if p.exists():
        return p
    return _BACKEND_ROOT / p


class Settings(BaseSettings):
    """Application settings and configuration parameters."""

    APP_NAME: str = "RAG Hallucination Evaluator"
    DEBUG: bool = False
    WORKSPACE_PASSWORD: str = ""
    LOCAL_DEVELOPMENT: bool = False
    CORS_ORIGINS: List[str] = ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000"]

    # LLM Provider credentials & endpoints
    GROQ_API_KEY: str = ""
    OPENAI_API_KEY: str = ""
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    HF_MODEL_ID: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    # Default runtime choices
    DEFAULT_LLM_BACKEND: str = "groq"
    DEFAULT_GROQ_MODEL: str = "llama3-8b-8192"
    LLM_REQUEST_TIMEOUT_S: float = 60.0
    LLM_MAX_RETRIES: int = 2

    # Models
    EMBEDDING_MODEL: str = "BAAI/bge-base-en-v1.5"
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    NLI_MODEL: str = "cross-encoder/nli-deberta-v3-small"

    # Storage paths
    FAISS_INDEX_PATH: str = "data/faiss_index"
    UPLOADS_PATH: str = "data/uploads"
    EXPERIMENTS_PATH: str = "data/experiments"
    DATABASE_URL: str = "sqlite:///./data/research.db"

    # RAG defaults
    DEFAULT_CHUNK_SIZE: int = 512
    DEFAULT_CHUNK_OVERLAP: int = 128
    DEFAULT_TOP_K: int = 5
    DEFAULT_BM25_WEIGHT: float = 0.35
    DEFAULT_RETRIEVAL_MODE: str = "semantic"
    DEFAULT_USE_RERANKING: bool = False
    MAX_FILE_SIZE_MB: int = 50

    # Evaluation thresholds (calibrated on validation data; never tune on held-out test results)
    # Binary faithfulness cutoff used for McNemar paired outcomes and judge validation
    FAITHFULNESS_THRESHOLD: float = 0.70
    # Minimum NLI softmax probability for entailment / contradiction classification
    NLI_ENTAILMENT_THRESHOLD: float = 0.45
    NLI_CONTRADICTION_THRESHOLD: float = 0.45
    # Cosine similarity proxy thresholds when ground-truth relevant passage IDs are unavailable
    RETRIEVAL_SIMILARITY_PROXY_THRESHOLD: float = 0.40
    RANK_SIMILARITY_PROXY_THRESHOLD: float = 0.35
    # Context precision below which an unsupported answer is classified as refusal_failure
    REFUSAL_CONTEXT_PRECISION_THRESHOLD: float = 0.20
    # Word-overlap threshold for heuristic fallback when NLI is unavailable or reference-checking
    LEXICAL_OVERLAP_FALLBACK_THRESHOLD: float = 0.65
    # Evidence answerability thresholds for distinguishing appropriate vs. unnecessary abstentions
    ANSWERABILITY_SIMILARITY_THRESHOLD: float = 0.50
    ANSWERABILITY_KEYWORD_OVERLAP_THRESHOLD: float = 0.25
    ANSWERABILITY_HIGH_SIMILARITY_THRESHOLD: float = 0.65
    ANSWERABILITY_STRONG_KEYWORD_THRESHOLD: float = 0.50

    model_config = SettingsConfigDict(
        env_file=(str(_BACKEND_ENV_FILE), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache()
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
