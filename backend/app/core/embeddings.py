"""Embedding generation and model management with SentenceTransformer and explicit fallback tracking."""

import logging
import threading
from typing import Any, Dict, List, Optional
import numpy as np
try:
    import sentence_transformers
    from sentence_transformers import SentenceTransformer
    _ST_AVAILABLE = True
    _ST_VERSION = getattr(sentence_transformers, "__version__", "unknown")
except Exception:
    SentenceTransformer = None  # type: ignore
    _ST_AVAILABLE = False
    _ST_VERSION = "unavailable"

from app.config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingLoadError(RuntimeError):
    """Raised when strict embedding mode cannot load the requested SentenceTransformer model."""


class FallbackEmbeddingModel:
    """
    Explicit fallback text embedding engine using character/word n-gram feature hashing.
    Only used when strict mode is disabled and SentenceTransformer loading fails.
    """

    def __init__(self, dimension: int = 768) -> None:
        self.dimension = dimension
        from sklearn.feature_extraction.text import HashingVectorizer
        self._vectorizer = HashingVectorizer(
            n_features=dimension,
            alternate_sign=False,
            norm="l2",
            ngram_range=(1, 3),
        )

    def encode(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        matrix = self._vectorizer.transform(texts)
        dense = matrix.toarray().astype(np.float32)

        if normalize_embeddings:
            norms = np.linalg.norm(dense, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            dense = dense / norms

        return dense

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension


class EmbeddingManager:
    """Singleton manager for SentenceTransformer embedding models with explicit fallback tracking."""

    _instance: Optional["EmbeddingManager"] = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls, *args: Any, **kwargs: Any) -> "EmbeddingManager":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(EmbeddingManager, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self, strict_mode: Optional[bool] = None) -> None:
        if not getattr(self, "_initialized", False):
            self.settings = get_settings()
            self.device = "cpu"
            self.current_model_name: Optional[str] = None
            self.strict_mode: bool = bool(strict_mode) if strict_mode is not None else False
            self.model: Any = None
            self.implementation: str = "unloaded"
            self.is_fallback: bool = False
            self.model_version: str = "unloaded"
            self.load_error: Optional[str] = None
            self._load_lock = threading.Lock()
            self._initialized = True
        elif strict_mode is not None:
            self.strict_mode = bool(strict_mode)

    def set_strict_mode(self, strict: bool) -> None:
        """Configure whether embedding load failures raise instead of activating fallback."""
        self.strict_mode = bool(strict)

    def _resolve_model_version(self, model: Any) -> str:
        try:
            first_module = model[0] if hasattr(model, "__getitem__") else None
            auto_model = getattr(first_module, "auto_model", None)
            cfg = getattr(auto_model, "config", None)
            commit = getattr(cfg, "_commit_hash", None) if cfg is not None else None
            if commit:
                return f"st-{_ST_VERSION}:{str(commit)[:12]}"
        except Exception:
            pass
        return f"st-{_ST_VERSION}"

    def load_model(self, model_name: Optional[str] = None, strict: Optional[bool] = None) -> Any:
        """Load or switch the active SentenceTransformer model; fail in strict mode or mark fallback explicitly."""
        target_model = model_name or self.settings.EMBEDDING_MODEL
        effective_strict = self.strict_mode if strict is None else bool(strict)

        with self._load_lock:
            needs_reload = (
                self.model is None
                or self.current_model_name != target_model
                or (effective_strict and self.is_fallback)
            )
            if not needs_reload:
                return self.model

            load_exc: Optional[Exception] = None
            if _ST_AVAILABLE and SentenceTransformer is not None:
                try:
                    loaded = SentenceTransformer(target_model, device=self.device)
                    self.model = loaded
                    self.current_model_name = target_model
                    self.implementation = "sentence_transformer"
                    self.is_fallback = False
                    self.model_version = self._resolve_model_version(loaded)
                    self.load_error = None
                    return self.model
                except Exception as exc:
                    load_exc = exc
            else:
                load_exc = RuntimeError("sentence_transformers.SentenceTransformer is unavailable")

            err_msg = str(load_exc)
            if effective_strict:
                self.model = None
                self.current_model_name = target_model
                self.implementation = "unloaded"
                self.is_fallback = False
                self.model_version = "unloaded"
                self.load_error = err_msg
                logger.error(
                    "Embedding model failed to load in strict mode | model=%s | error=%s",
                    target_model,
                    err_msg,
                )
                raise EmbeddingLoadError(
                    f"Failed to load embedding model '{target_model}' in strict mode: {err_msg}"
                ) from load_exc

            self.model = FallbackEmbeddingModel(dimension=768)
            self.current_model_name = target_model
            self.implementation = "fallback_hashing"
            self.is_fallback = True
            self.model_version = "fallback-hashing-768d"
            self.load_error = err_msg
            logger.warning(
                "Using explicit FallbackEmbeddingModel instead of SentenceTransformer | requested_model=%s | reason=%s",
                target_model,
                err_msg,
            )
            return self.model

    def _model_dimension(self, model: Any) -> int:
        fn = getattr(model, "get_embedding_dimension", None) or getattr(
            model, "get_sentence_embedding_dimension", None
        )
        dim = fn() if callable(fn) else None
        return int(dim) if dim is not None else 768

    def get_metadata(self, ensure_loaded: bool = False, strict: Optional[bool] = None) -> Dict[str, Any]:
        """Return embedding model name, version, implementation, and explicit fallback status."""
        if ensure_loaded:
            self.load_model(self.current_model_name, strict=strict)
        dim = self._model_dimension(self.model) if self.model is not None else None
        return {
            "model_name": self.current_model_name or self.settings.EMBEDDING_MODEL,
            "implementation": self.implementation,
            "is_fallback": self.is_fallback,
            "version": self.model_version,
            "dimension": dim,
            "strict_mode": self.strict_mode if strict is None else bool(strict),
            "load_error": self.load_error,
        }

    def get_embeddings(
        self, texts: List[str], batch_size: int = 32, strict: Optional[bool] = None
    ) -> np.ndarray:
        """Generate normalized L2 embeddings for a list of text strings."""
        if not texts:
            dim = self.get_dimension(strict=strict)
            return np.empty((0, dim), dtype=np.float32)

        model = self.load_model(self.current_model_name, strict=strict)
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def get_query_embedding(self, query: str, strict: Optional[bool] = None) -> np.ndarray:
        """Generate a single normalized query embedding vector of shape (D,)."""
        emb = self.get_embeddings([query], batch_size=1, strict=strict)
        return emb[0]

    def get_dimension(self, strict: Optional[bool] = None) -> int:
        """Return the embedding dimension of the current model."""
        model = self.load_model(self.current_model_name, strict=strict)
        return self._model_dimension(model)


def get_embedding_manager(strict_mode: Optional[bool] = None) -> EmbeddingManager:
    """Return the singleton instance of EmbeddingManager."""
    return EmbeddingManager(strict_mode=strict_mode)
