"""API endpoints for inspecting and updating runtime system settings."""

from fastapi import APIRouter, HTTPException, status
from app.config import get_settings
from app.models.schemas import SettingsRequest, SettingsResponse

router = APIRouter(prefix="/settings", tags=["Settings"])
settings = get_settings()

_ALLOWED_BACKENDS = {"groq", "openai", "ollama", "huggingface", "simulation"}
_ALLOWED_RETRIEVAL_MODES = {"semantic", "bm25", "hybrid"}


@router.get("", response_model=SettingsResponse, include_in_schema=False)
@router.get("/", response_model=SettingsResponse)
async def get_current_settings():
    """Retrieve active runtime configuration."""
    return SettingsResponse(
        app_name=settings.APP_NAME,
        debug=settings.DEBUG,
        default_llm_backend=settings.DEFAULT_LLM_BACKEND,
        default_groq_model=settings.DEFAULT_GROQ_MODEL,
        embedding_model=settings.EMBEDDING_MODEL,
        reranker_model=settings.RERANKER_MODEL,
        default_top_k=settings.DEFAULT_TOP_K,
        default_chunk_size=settings.DEFAULT_CHUNK_SIZE,
        default_chunk_overlap=settings.DEFAULT_CHUNK_OVERLAP,
        retrieval_mode=settings.DEFAULT_RETRIEVAL_MODE,
        use_reranking=settings.DEFAULT_USE_RERANKING,
        max_file_size_mb=settings.MAX_FILE_SIZE_MB,
        groq_key_set=bool(settings.GROQ_API_KEY and settings.GROQ_API_KEY.strip()),
        openai_key_set=bool(settings.OPENAI_API_KEY and settings.OPENAI_API_KEY.strip()),
        ollama_base_url=settings.OLLAMA_BASE_URL,
        faiss_index_path=settings.FAISS_INDEX_PATH,
        database_url=settings.DATABASE_URL.split(":", 1)[0] + "://[private]",
    )


@router.patch("", response_model=SettingsResponse, include_in_schema=False)
@router.patch("/", response_model=SettingsResponse)
async def update_settings(payload: SettingsRequest):
    """Validate the whole patch before changing any shared setting."""
    # SettingsRequest resolves frontend aliases into the canonical default_* fields.
    changes = {}
    fields = {
        "debug": "DEBUG",
        "default_llm_backend": "DEFAULT_LLM_BACKEND",
        "default_groq_model": "DEFAULT_GROQ_MODEL",
        "embedding_model": "EMBEDDING_MODEL",
        "reranker_model": "RERANKER_MODEL",
        "default_top_k": "DEFAULT_TOP_K",
        "default_chunk_size": "DEFAULT_CHUNK_SIZE",
        "default_chunk_overlap": "DEFAULT_CHUNK_OVERLAP",
        "retrieval_mode": "DEFAULT_RETRIEVAL_MODE",
        "use_reranking": "DEFAULT_USE_RERANKING",
        "groq_api_key": "GROQ_API_KEY",
        "openai_api_key": "OPENAI_API_KEY",
        "ollama_base_url": "OLLAMA_BASE_URL",
    }
    for field, key in fields.items():
        value = getattr(payload, field)
        if value is None:
            continue
        if isinstance(value, str):
            value = value.strip()
            if not value and not key.endswith("_API_KEY"):
                raise HTTPException(status.HTTP_400_BAD_REQUEST, f"{field} cannot be blank.")
        changes[key] = value

    for key, allowed in (("DEFAULT_LLM_BACKEND", _ALLOWED_BACKENDS),
                         ("DEFAULT_RETRIEVAL_MODE", _ALLOWED_RETRIEVAL_MODES)):
        if key in changes:
            value = changes[key].lower()
            if value not in allowed:
                raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Unsupported {key}. Allowed: {sorted(allowed)}")
            changes[key] = value

    size = changes.get("DEFAULT_CHUNK_SIZE", settings.DEFAULT_CHUNK_SIZE)
    overlap = changes.get("DEFAULT_CHUNK_OVERLAP", settings.DEFAULT_CHUNK_OVERLAP)
    if overlap >= size:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "chunk_overlap must be strictly smaller than chunk_size.")

    # No await between validation and commit. Existing components keep their Settings reference.
    for key, value in changes.items():
        setattr(settings, key, value)
    return await get_current_settings()
