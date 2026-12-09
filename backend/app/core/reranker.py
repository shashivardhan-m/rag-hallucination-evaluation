"""Cross-encoder reranking for refining document retrieval candidate ordering."""

import logging
import math
import threading
from typing import Any, Dict, List, Optional
try:
    import sentence_transformers
    from sentence_transformers import CrossEncoder
    _CROSS_ENCODER_AVAILABLE = True
    _ST_VERSION = getattr(sentence_transformers, "__version__", "unknown")
except Exception:
    CrossEncoder = None  # type: ignore
    _CROSS_ENCODER_AVAILABLE = False
    _ST_VERSION = "unavailable"

from app.config import get_settings

logger = logging.getLogger(__name__)


class RerankerLoadError(RuntimeError):
    """Raised when strict reranker mode cannot load the requested CrossEncoder model."""


class FallbackCrossEncoder:
    """Explicit lexical-overlap fallback reranker when CrossEncoder cannot be loaded."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def predict(self, pairs: List[List[str]]) -> List[float]:
        scores = []
        for q, doc in pairs:
            q_words = set(q.lower().split())
            d_words = doc.lower().split()
            if not q_words or not d_words:
                scores.append(0.0)
                continue

            matches = sum(1 for w in d_words if w in q_words)
            overlap_ratio = matches / max(1, len(d_words))
            query_coverage = sum(1 for qw in q_words if qw in doc.lower()) / len(q_words)
            logit = (2.5 * query_coverage + 1.5 * overlap_ratio) - 1.0
            scores.append(float(logit))
        return scores


class Reranker:
    """Reranker using a CrossEncoder transformer model with explicit fallback tracking."""

    _instance: Optional["Reranker"] = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls, *args: Any, **kwargs: Any) -> "Reranker":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(Reranker, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(
        self,
        strict_mode: Optional[bool] = None,
        model_name: Optional[str] = None,
    ) -> None:
        if not getattr(self, "_initialized", False):
            self.settings = get_settings()
            self.device = "cpu"
            self.model_name = model_name or self.settings.RERANKER_MODEL
            self.strict_mode = bool(strict_mode) if strict_mode is not None else False
            self.model: Any = None
            self.implementation: str = "unloaded"
            self.is_fallback: bool = False
            self.model_version: str = "unloaded"
            self.load_error: Optional[str] = None
            self._load_lock = threading.Lock()
            self._initialized = True
        else:
            if model_name is not None and model_name != self.model_name:
                self.model_name = model_name
                self.model = None
                self.implementation = "unloaded"
                self.is_fallback = False
                self.model_version = "unloaded"
                self.load_error = None
            if strict_mode is not None:
                self.strict_mode = bool(strict_mode)

    def set_strict_mode(self, strict: bool) -> None:
        """Configure whether CrossEncoder loading failures raise instead of falling back."""
        self.strict_mode = bool(strict)

    def _resolve_model_version(self, model: Any) -> str:
        cfg = getattr(getattr(model, "model", None), "config", None)
        commit = getattr(cfg, "_commit_hash", None) if cfg is not None else None
        if commit:
            return f"st-{_ST_VERSION}:{str(commit)[:12]}"
        return f"st-{_ST_VERSION}"

    def _load_model(self, strict: Optional[bool] = None) -> Any:
        """Lazy load the CrossEncoder model; fail in strict mode or record explicit fallback."""
        effective_strict = self.strict_mode if strict is None else bool(strict)

        with self._load_lock:
            if self.model is not None and not (effective_strict and self.is_fallback):
                return self.model

            load_exc: Optional[Exception] = None
            if _CROSS_ENCODER_AVAILABLE and CrossEncoder is not None:
                try:
                    loaded = CrossEncoder(self.model_name, device=self.device)
                    self.model = loaded
                    self.implementation = "cross_encoder"
                    self.is_fallback = False
                    self.model_version = self._resolve_model_version(loaded)
                    self.load_error = None
                    return self.model
                except Exception as exc:
                    load_exc = exc
            else:
                load_exc = RuntimeError("sentence_transformers.CrossEncoder is unavailable")

            err_msg = str(load_exc)
            if effective_strict:
                self.model = None
                self.implementation = "unloaded"
                self.is_fallback = False
                self.model_version = "unloaded"
                self.load_error = err_msg
                logger.error(
                    "CrossEncoder reranker failed to load in strict mode | model=%s | error=%s",
                    self.model_name,
                    err_msg,
                )
                raise RerankerLoadError(
                    f"Failed to load CrossEncoder reranker '{self.model_name}' in strict mode: {err_msg}"
                ) from load_exc

            self.model = FallbackCrossEncoder(self.model_name)
            self.implementation = "fallback_lexical"
            self.is_fallback = True
            self.model_version = "fallback-lexical-1.0"
            self.load_error = err_msg
            logger.warning(
                "Using explicit FallbackCrossEncoder instead of CrossEncoder | requested_model=%s | reason=%s",
                self.model_name,
                err_msg,
            )
            return self.model

    def get_metadata(self, ensure_loaded: bool = False, strict: Optional[bool] = None) -> Dict[str, Any]:
        """Return actual reranker model, version, implementation, and fallback status."""
        if ensure_loaded:
            self._load_model(strict=strict)
        return {
            "model_name": self.model_name,
            "implementation": self.implementation,
            "is_fallback": self.is_fallback,
            "version": self.model_version,
            "strict_mode": self.strict_mode if strict is None else bool(strict),
            "load_error": self.load_error,
        }

    @staticmethod
    def _sigmoid(x: float) -> float:
        """Convert cross-encoder logit into normalized [0, 1] probability."""
        try:
            return 1.0 / (1.0 + math.exp(-float(x)))
        except OverflowError:
            return 0.0 if x < 0 else 1.0

    def rerank(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        top_n: int = 5,
        strict: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """
        Rerank candidate chunk dictionaries against the user query.
        Returns top_n chunks sorted in descending order of reranker relevance score.
        """
        if not chunks:
            return []

        model = self._load_model(strict=strict)

        if len(chunks) == 1:
            chunk = dict(chunks[0])
            chunk["rank"] = 1
            chunk["reranker_implementation"] = self.implementation
            chunk["reranker_is_fallback"] = self.is_fallback
            return [chunk]

        pairs = [[query, chunk.get("content", "")] for chunk in chunks]
        scores = model.predict(pairs)

        reranked_chunks: List[Dict[str, Any]] = []
        for chunk, score in zip(chunks, scores):
            item = dict(chunk)
            norm_score = self._sigmoid(float(score))
            item["score"] = round(norm_score, 4)
            item["reranker_implementation"] = self.implementation
            item["reranker_is_fallback"] = self.is_fallback
            reranked_chunks.append(item)

        reranked_chunks.sort(key=lambda x: x["score"], reverse=True)

        for idx, item in enumerate(reranked_chunks[:top_n], start=1):
            item["rank"] = idx

        return reranked_chunks[:top_n]


def get_reranker(strict_mode: Optional[bool] = None) -> Reranker:
    """Return singleton Reranker instance."""
    return Reranker(strict_mode=strict_mode)
