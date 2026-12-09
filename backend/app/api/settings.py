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
        database_url=settings.DATABASE_URL,
    )


@router.patch("", response_model=SettingsResponse, include_in_schema=False)
@router.patch("/", response_model=SettingsResponse)
async def update_settings(payload: SettingsRequest):
    """Dynamically update runtime settings in memory."""
    if payload.debug is not None:
        settings.DEBUG = payload.debug
    backend_val = payload.default_llm_backend if payload.default_llm_backend is not None else payload.llm_backend
    if backend_val is not None:
        normalized_backend = backend_val.strip().lower()
        if normalized_backend not in _ALLOWED_BACKENDS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported backend '{backend_val}'. Allowed: {sorted(_ALLOWED_BACKENDS)}",
            )
        settings.DEFAULT_LLM_BACKEND = normalized_backend
    model_val = payload.default_groq_model if payload.default_groq_model is not None else payload.llm_model
    if model_val is not None:
        settings.DEFAULT_GROQ_MODEL = model_val.strip()
    if payload.embedding_model is not None:
        settings.EMBEDDING_MODEL = payload.embedding_model.strip()
    if payload.reranker_model is not None:
        settings.RERANKER_MODEL = payload.reranker_model.strip()

    top_k_val = payload.default_top_k if payload.default_top_k is not None else payload.top_k
    if top_k_val is not None:
        settings.DEFAULT_TOP_K = top_k_val

    chunk_size_val = payload.default_chunk_size if payload.default_chunk_size is not None else payload.chunk_size
    overlap_val = payload.default_chunk_overlap if payload.default_chunk_overlap is not None else payload.chunk_overlap

    next_chunk_size = chunk_size_val if chunk_size_val is not None else settings.DEFAULT_CHUNK_SIZE
    next_overlap = overlap_val if overlap_val is not None else settings.DEFAULT_CHUNK_OVERLAP
    if next_overlap >= next_chunk_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="chunk_overlap must be strictly smaller than chunk_size.",
        )

    if chunk_size_val is not None:
        settings.DEFAULT_CHUNK_SIZE = chunk_size_val
    if overlap_val is not None:
        settings.DEFAULT_CHUNK_OVERLAP = overlap_val

    if payload.retrieval_mode is not None:
        mode_norm = payload.retrieval_mode.strip().lower()
        if mode_norm not in _ALLOWED_RETRIEVAL_MODES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported retrieval_mode '{payload.retrieval_mode}'. Allowed: {sorted(_ALLOWED_RETRIEVAL_MODES)}",
            )
        settings.DEFAULT_RETRIEVAL_MODE = mode_norm
    if payload.use_reranking is not None:
        settings.DEFAULT_USE_RERANKING = payload.use_reranking

    if payload.groq_api_key is not None:
        settings.GROQ_API_KEY = payload.groq_api_key
    if payload.openai_api_key is not None:
        settings.OPENAI_API_KEY = payload.openai_api_key
    if payload.ollama_base_url is not None:
        settings.OLLAMA_BASE_URL = payload.ollama_base_url.strip()

    return await get_current_settings()
