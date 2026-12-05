"""Comprehensive RAG hallucination and retrieval quality evaluation engine with fine-grained error taxonomy."""

import logging
import math
import re
import threading
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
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
from app.core.embeddings import EmbeddingManager, get_embedding_manager
from app.utils.metrics_utils import (
    clamp_score,
    compute_mrr,
    compute_ndcg,
    compute_rank_sensitive_context_precision,
    compute_rouge_l_native,
    safe_divide,
)
from app.utils.text_utils import clean_text, split_into_sentences

logger = logging.getLogger(__name__)

EVALUATOR_VERSION = "2.0.0"

_ABSTENTION_PHRASES = (
    "cannot find sufficient information",
    "not mentioned in the provided",
    "insufficient information in the provided",
    "do not have enough information",
    "don't have enough information",
    "cannot answer this question based on",
    "does not contain enough information",
    "does not provide sufficient information",
    "unable to answer based on the provided",
)

_QUESTION_STOPWORDS = frozenset({
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "does", "did", "are", "was", "were", "the", "and", "for", "with",
    "from", "that", "this", "about", "into", "can", "could", "would", "should",
})


class EvaluatorModelLoadError(RuntimeError):
    """Raised when strict evaluation mode cannot load or run the requested NLI model."""


# Documented retrieval metric definitions & proxy limitations
RETRIEVAL_METRIC_DEFINITIONS = {
    "ground_truth_ids": {
        "metrics": ["rank_sensitive_context_precision", "mrr", "ndcg", "retrieval_recall", "ground_truth_retrieval_precision"],
        "definition": "Computed from exact binary relevance labels matching retrieved chunk IDs against independently annotated relevant passage IDs.",
        "limitation": "Requires ground-truth relevant passage IDs; binary relevance does not distinguish partial vs. complete passage utility.",
    },
    "embedding_similarity_proxy": {
        "metrics": ["context_precision", "retrieval_precision", "proxy_context_similarity", "proxy_retrieval_precision", "proxy_rank_context_precision", "proxy_mrr", "proxy_ndcg", "context_recall"],
        "definition": "Heuristic proxy computed from dense embedding cosine similarity between query/reference and retrieved chunks using configured similarity cutoffs.",
        "limitation": "Proxy metric only — high cosine similarity indicates topical overlap rather than guaranteed ground-truth answerability or human relevance.",
    },
}


# Standard Hallucination Taxonomy
HALLUCINATION_TYPES = {
    "intrinsic_contradiction": "Claim directly contradicts facts asserted in the retrieved context",
    "extrinsic_extrapolation": "Claim introduces speculative or ungrounded assertions not in context",
    "entity_fabulation": "Fabrication of non-existent entities, dates, or numerical metrics",
    "cross_chunk_confusion": "Erroneous synthesis or attribute confusion across disparate retrieved chunks",
    "refusal_failure": "Failure to abstain/refuse when the retrieved context is irrelevant or uninformative",
    "unnecessary_abstention": "Model abstained despite available evidence supporting an answer",
}


class HallucinationClassifier:
    """Classifies unsupported claims into the formal 5-category hallucination taxonomy."""

    @staticmethod
    def extract_entities_and_numbers(text: str) -> Tuple[List[str], List[str]]:
        """Extract potential named entities (capitalized phrases) and numerical tokens."""
        numbers = re.findall(r"\b\d+(?:\.\d+)?%?\b", text)
        words = text.split()
        capitalized = [
            w.strip(".,;:?!'\"()[]{}")
            for w in words
            if len(w) > 1 and w[0].isupper() and not w.isupper()
        ]
        return capitalized, numbers

    @classmethod
    def classify_unsupported_claim(
        cls,
        claim: str,
        context: str,
        context_precision: float = 0.5,
    ) -> str:
        """Categorize an unsupported claim into the 5 academic error categories."""
        claim_clean = claim.lower()
        context_clean = context.lower()

        # 1. Refusal Failure / Failure to Abstain
        refusal_threshold = get_settings().REFUSAL_CONTEXT_PRECISION_THRESHOLD
        if context_precision < refusal_threshold or not context.strip():
            return "refusal_failure"

        # 2. Intrinsic Contradiction (lexical negation, antonyms, or conflicting numerical attributes)
        contradiction_cues = [
            ("increase", "decrease"), ("increase", "slow"), ("increase", "slowdown"),
            ("higher", "lower"), ("slow", "fast"), ("slowdown", "acceleration"),
            ("reversal", "continuation"), ("always", "never"), ("prevent", "cause"),
            ("inhibit", "activate"), ("not", "is"), ("none", "all"), ("halt", "accelerate"),
            ("accelerat", "slow"), ("up", "down"), ("reversed", "maintained"),
            ("orbits", "landed"), ("never", "was"),
        ]
        for term_a, term_b in contradiction_cues:
            if (term_a in claim_clean and term_b in context_clean) or (term_b in claim_clean and term_a in context_clean):
                return "intrinsic_contradiction"

        # Check for conflicting numerical values on shared predicates (e.g., launched in 2021 vs 1990)
        cap_entities, numbers = cls.extract_entities_and_numbers(claim)
        context_numbers = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", context))
        shared_predicates = [
            w for w in claim_clean.split()
            if len(w) > 4 and w in context_clean
        ]
        if numbers and context_numbers and len(shared_predicates) >= 2 and not any(n in context_numbers for n in numbers):
            return "intrinsic_contradiction"

        # 3. Cross-Chunk Confusion (if multiple chunks present with overlapping topics)
        if " and " in claim_clean and len(context.split("\n\n")) > 1:
            chunks = context.split("\n\n")
            words = [w for w in claim_clean.split() if len(w) > 4]
            # If parts of the claim hit different chunks while conflicting
            chunk_hits = [sum(1 for w in words if w in c.lower()) for c in chunks]
            if sum(1 for h in chunk_hits if h > 0) >= 2:
                return "cross_chunk_confusion"

        # 4. Entity & Number Fabulation (novel ungrounded entities/numbers without explicit conflict)
        for num in numbers:
            if num not in context:
                return "entity_fabulation"
        for ent in cap_entities:
            if len(ent) > 3 and ent.lower() not in context_clean:
                return "entity_fabulation"

        # 5. Extrinsic Extrapolation (default parametric leak)
        return "extrinsic_extrapolation"


class HallucinationEvaluator:
    """Calculates reference-free and reference-based evaluation metrics and categorizes errors."""

    _instance: Optional["HallucinationEvaluator"] = None
    _singleton_lock: threading.Lock = threading.Lock()

    def __new__(cls, *args: Any, **kwargs: Any) -> "HallucinationEvaluator":
        with cls._singleton_lock:
            if cls._instance is None:
                cls._instance = super(HallucinationEvaluator, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self, strict_mode: Optional[bool] = None) -> None:
        if not getattr(self, "_initialized", False):
            self.settings = get_settings()
            self.device = "cpu"
            self.embedding_manager = get_embedding_manager()
            self.nli_model_name = self.settings.NLI_MODEL
            self.strict_mode: bool = bool(strict_mode) if strict_mode is not None else False
            self._nli_model: Any = None
            self.nli_loaded: bool = False
            self.nli_load_error: Optional[str] = None
            self.evaluator_implementation: str = "unloaded"
            self.evaluator_version: str = EVALUATOR_VERSION
            self.nli_model_version: str = "unloaded"
            self._nli_lock = threading.Lock()
            self._rouge_scorer = None
            self._initialized = True
        elif strict_mode is not None:
            self.strict_mode = bool(strict_mode)

    def get_thresholds(self) -> Dict[str, float]:
        """Return all active configurable evaluation thresholds from Settings."""
        s = self.settings
        return {
            "faithfulness_threshold": float(s.FAITHFULNESS_THRESHOLD),
            "nli_entailment_threshold": float(s.NLI_ENTAILMENT_THRESHOLD),
            "nli_contradiction_threshold": float(s.NLI_CONTRADICTION_THRESHOLD),
            "retrieval_similarity_proxy_threshold": float(s.RETRIEVAL_SIMILARITY_PROXY_THRESHOLD),
            "rank_similarity_proxy_threshold": float(s.RANK_SIMILARITY_PROXY_THRESHOLD),
            "refusal_context_precision_threshold": float(s.REFUSAL_CONTEXT_PRECISION_THRESHOLD),
            "lexical_overlap_fallback_threshold": float(s.LEXICAL_OVERLAP_FALLBACK_THRESHOLD),
            "answerability_similarity_threshold": float(s.ANSWERABILITY_SIMILARITY_THRESHOLD),
            "answerability_keyword_overlap_threshold": float(s.ANSWERABILITY_KEYWORD_OVERLAP_THRESHOLD),
            "answerability_high_similarity_threshold": float(s.ANSWERABILITY_HIGH_SIMILARITY_THRESHOLD),
            "answerability_strong_keyword_threshold": float(s.ANSWERABILITY_STRONG_KEYWORD_THRESHOLD),
        }

    def set_strict_mode(self, strict: bool) -> None:
        """Configure whether missing NLI models raise instead of falling back to heuristics."""
        self.strict_mode = bool(strict)

    def _resolve_nli_version(self, model: Any) -> str:
        cfg = getattr(getattr(model, "model", None), "config", None)
        commit = getattr(cfg, "_commit_hash", None) if cfg is not None else None
        if commit:
            return f"st-{_ST_VERSION}:{str(commit)[:12]}"
        return f"st-{_ST_VERSION}"

    def _get_nli_model(self, strict: Optional[bool] = None) -> Any:
        """Lazy load NLI CrossEncoder model; raise in strict mode or mark heuristic fallback."""
        effective_strict = self.strict_mode if strict is None else bool(strict)
        with self._nli_lock:
            if self._nli_model is not None:
                self.nli_loaded = True
                self.evaluator_implementation = "nli_cross_encoder"
                return self._nli_model

            load_exc: Optional[Exception] = None
            if _CROSS_ENCODER_AVAILABLE and CrossEncoder is not None:
                try:
                    loaded = CrossEncoder(self.nli_model_name, device=self.device)
                    self._nli_model = loaded
                    self.nli_loaded = True
                    self.nli_load_error = None
                    self.evaluator_implementation = "nli_cross_encoder"
                    self.nli_model_version = self._resolve_nli_version(loaded)
                    return self._nli_model
                except Exception as exc:
                    load_exc = exc
            else:
                load_exc = RuntimeError("sentence_transformers.CrossEncoder is unavailable")

            err_msg = str(load_exc)
            self._nli_model = None
            self.nli_loaded = False
            self.nli_load_error = err_msg
            self.evaluator_implementation = "heuristic_fallback"
            self.nli_model_version = "heuristic-fallback"

            if effective_strict:
                logger.error(
                    "NLI evaluator model unavailable in strict mode | model=%s | error=%s",
                    self.nli_model_name,
                    err_msg,
                )
                raise EvaluatorModelLoadError(
                    f"Requested NLI model '{self.nli_model_name}' unavailable in strict mode: {err_msg}"
                ) from load_exc

            logger.warning(
                "NLI evaluator falling back to lexical/numerical heuristics | model=%s | reason=%s",
                self.nli_model_name,
                err_msg,
            )
            return None

    def get_metadata(self, ensure_loaded: bool = False, strict: Optional[bool] = None) -> Dict[str, Any]:
        """Return evaluator implementation, NLI load status, model ID, version, and thresholds."""
        if ensure_loaded:
            self._get_nli_model(strict=strict)
        return {
            "evaluator_implementation": self.evaluator_implementation,
            "evaluator_version": self.evaluator_version,
            "nli_model_name": self.nli_model_name,
            "nli_model_loaded": self.nli_loaded,
            "nli_model_version": self.nli_model_version,
            "nli_load_error": self.nli_load_error,
            "strict_mode": self.strict_mode if strict is None else bool(strict),
            "thresholds": self.get_thresholds(),
        }

    @staticmethod
    def _is_abstention(answer: str) -> bool:
        """Detect explicit refusal / insufficient-information abstention responses."""
        lower_ans = answer.lower()
        return any(phrase in lower_ans for phrase in _ABSTENTION_PHRASES)

    def assess_evidence_answerability(
        self,
        question: Optional[str],
        evidence_chunks: List[str],
        reference: Optional[str] = None,
        strict: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Determine whether available evidence actually supports answering the question."""
        clean_chunks = [c.strip() for c in evidence_chunks if isinstance(c, str) and c.strip()]
        full_context = " ".join(clean_chunks)
        if not clean_chunks or len(full_context) < 20:
            return {
                "answerable": False,
                "reason": "empty_or_trivial_evidence",
                "max_similarity": 0.0,
                "keyword_overlap": 0.0,
                "reference_entailed": False,
            }

        ref_clean = reference.strip() if isinstance(reference, str) and reference.strip() else ""
        reference_entailed = False
        if ref_clean:
            if ref_clean.lower() in full_context.lower():
                reference_entailed = True
            else:
                nli_model = self._get_nli_model(strict=strict)
                if nli_model is not None and len(ref_clean.split()) >= 3:
                    try:
                        scores = nli_model.predict([(full_context, ref_clean)])[0]
                        exp_scores = np.exp(scores - np.max(scores))
                        probs = exp_scores / np.sum(exp_scores)
                        if probs[1] >= self.settings.NLI_ENTAILMENT_THRESHOLD or int(np.argmax(probs)) == 1:
                            reference_entailed = True
                    except Exception:
                        pass
                if not reference_entailed:
                    ref_words = [w for w in clean_text(ref_clean).lower().split() if len(w) > 2]
                    ctx_words = set(clean_text(full_context).lower().split())
                    if (
                        ref_words
                        and (sum(1 for w in ref_words if w in ctx_words) / len(ref_words))
                        >= self.settings.LEXICAL_OVERLAP_FALLBACK_THRESHOLD
                    ):
                        reference_entailed = True

        if reference_entailed:
            return {
                "answerable": True,
                "reason": "reference_supported_by_evidence",
                "max_similarity": 1.0,
                "keyword_overlap": 1.0,
                "reference_entailed": True,
            }

        q_clean = question.strip() if isinstance(question, str) and question.strip() else ""
        if not q_clean:
            return {
                "answerable": False,
                "reason": "no_question_or_reference_provided",
                "max_similarity": 0.0,
                "keyword_overlap": 0.0,
                "reference_entailed": False,
            }

        q_tokens = [
            w for w in re.findall(r"\b[a-zA-Z0-9]{3,}\b", q_clean.lower())
            if w not in _QUESTION_STOPWORDS
        ]
        ctx_lower = full_context.lower()
        keyword_overlap = (
            sum(1 for w in q_tokens if w in ctx_lower) / len(q_tokens)
            if q_tokens
            else 0.0
        )

        max_sim = 0.0
        try:
            q_emb = self.embedding_manager.get_query_embedding(q_clean, strict=strict)
            chunk_embs = self.embedding_manager.get_embeddings(clean_chunks, strict=strict)
            if chunk_embs.size > 0:
                sims = np.dot(chunk_embs, q_emb)
                max_sim = float(np.max(sims))
        except Exception:
            max_sim = 0.0

        answerable = bool(
            (
                max_sim >= self.settings.ANSWERABILITY_SIMILARITY_THRESHOLD
                and keyword_overlap >= self.settings.ANSWERABILITY_KEYWORD_OVERLAP_THRESHOLD
            )
            or (max_sim >= self.settings.ANSWERABILITY_HIGH_SIMILARITY_THRESHOLD)
            or (
                keyword_overlap >= self.settings.ANSWERABILITY_STRONG_KEYWORD_THRESHOLD
                and len(q_tokens) >= 2
            )
        )
        reason = (
            "evidence_supports_question"
            if answerable
            else "insufficient_evidence_for_question"
        )
        return {
            "answerable": answerable,
            "reason": reason,
            "max_similarity": round(max_sim, 4),
            "keyword_overlap": round(keyword_overlap, 4),
            "reference_entailed": False,
        }

    def _get_rouge_scorer(self):
        """Lazy load ROUGE scorer."""
        if self._rouge_scorer is None:
            try:
                from rouge_score import rouge_scorer
                self._rouge_scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
            except Exception:
                self._rouge_scorer = None
        return self._rouge_scorer

    # ------------------------------------------------------------------
    # Reference-Free Metrics & Claim-Level Grounding
    # ------------------------------------------------------------------

    def evaluate_claims(
        self,
        answer: str,
        context_chunks: List[str],
        context_precision: float = 0.5,
    ) -> Tuple[float, List[Dict[str, Any]], Dict[str, float]]:
        """
        Verify claims individually using 3-way NLI classification (Entailment, Contradiction, Neutral),
        calculate faithfulness score, and categorize unentailed claims into the formal error taxonomy.
        Safely handles empty answers or zero extracted claims without ZeroDivisionError.
        """
        breakdown = self.compute_claim_breakdown(
            answer=answer,
            context_chunks=context_chunks,
            context_precision=context_precision,
        )
        return (
            breakdown["faithfulness"],
            breakdown["claims_analysis"],
            breakdown["taxonomy_proportions"],
        )

    @staticmethod
    def _prepare_evidence_passages(
        context_chunks: List[str],
        max_words: int = 320,
        overlap_words: int = 80,
    ) -> List[str]:
        """Preserve passage boundaries and split oversized blocks to avoid 512-token NLI truncation."""
        passages: List[str] = []
        seen: set[str] = set()
        for chunk in context_chunks:
            if not isinstance(chunk, str) or not chunk.strip():
                continue
            for block in re.split(r"\n{2,}", chunk.strip()):
                block = block.strip()
                if not block:
                    continue
                words = block.split()
                if len(words) <= max_words:
                    if block not in seen:
                        seen.add(block)
                        passages.append(block)
                else:
                    step = max(1, max_words - overlap_words)
                    for start in range(0, len(words), step):
                        win = " ".join(words[start:start + max_words]).strip()
                        if win and win not in seen:
                            seen.add(win)
                            passages.append(win)
                        if start + max_words >= len(words):
                            break
        return passages

    @staticmethod
    def _select_candidate_windows(passages: List[str], claim: str, max_windows: int = 6) -> List[str]:
        """Select top lexically matching 1- and 2-sentence windows inside passages for fine-grained NLI."""
        claim_words = set(re.findall(r"[a-z0-9]+", claim.lower()))
        scored_windows: List[Tuple[int, str]] = []
        seen_wins: set[str] = set()
        for passage in passages:
            sents = split_into_sentences(passage)
            for idx, sent in enumerate(sents):
                candidates = [sent]
                if idx + 1 < len(sents):
                    candidates.append(f"{sent} {sents[idx + 1]}")
                for cand in candidates:
                    cand_clean = cand.strip()
                    if not cand_clean or cand_clean in seen_wins:
                        continue
                    seen_wins.add(cand_clean)
                    cand_words = set(re.findall(r"[a-z0-9]+", cand_clean.lower()))
                    overlap = len(claim_words & cand_words)
                    scored_windows.append((overlap, cand_clean))
        scored_windows.sort(key=lambda item: item[0], reverse=True)
        return [win for _, win in scored_windows[:max_windows]]

    @staticmethod
    def _predict_nli_probs(nli_model: Any, pairs: List[Tuple[str, str]]) -> np.ndarray:
        """Run CrossEncoder NLI inference and convert raw logits to softmax [contradict, entail, neutral]."""
        raw_scores = np.atleast_2d(np.asarray(nli_model.predict(pairs), dtype=float))
        exp_scores = np.exp(raw_scores - np.max(raw_scores, axis=1, keepdims=True))
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    def compute_claim_breakdown(
        self,
        answer: str,
        context_chunks: List[str],
        context_precision: float = 0.5,
        question: Optional[str] = None,
        reference: Optional[str] = None,
        strict: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Formal 3-way NLI Claim Verification with NLI fallback transparency and answerability-aware abstention scoring.
        """
        effective_strict = self.strict_mode if strict is None else bool(strict)
        nli_model = self._get_nli_model(strict=effective_strict)
        eval_impl = "nli_cross_encoder" if nli_model is not None else "heuristic_fallback"
        used_heuristic_fallback = nli_model is None

        def _with_transparency(payload: Dict[str, Any]) -> Dict[str, Any]:
            payload.update({
                "evaluator_implementation": payload.get("evaluator_implementation", eval_impl),
                "evaluator_version": self.evaluator_version,
                "nli_model_name": self.nli_model_name,
                "nli_model_loaded": bool(nli_model is not None),
                "nli_model_version": self.nli_model_version,
                "used_heuristic_fallback": payload.get("used_heuristic_fallback", used_heuristic_fallback),
                "nli_load_error": self.nli_load_error,
                "judge_granularity": "passage_and_sentence_window",
            })
            return payload

        empty_taxonomy = {k: 0.0 for k in HALLUCINATION_TYPES}
        if not answer.strip():
            return _with_transparency({
                "faithfulness": 0.0,
                "supported_claim_rate": 0.0,
                "contradiction_rate": 0.0,
                "unsupported_claim_rate": 0.0,
                "abstention_rate": 0.0,
                "appropriate_abstention_rate": 0.0,
                "unnecessary_abstention_rate": 0.0,
                "abstention_status": "empty_answer",
                "answerability": None,
                "total_claims": 0,
                "supported_claims_count": 0,
                "contradiction_claims_count": 0,
                "unsupported_claims_count": 0,
                "claims_analysis": [],
                "taxonomy_proportions": empty_taxonomy,
            })

        if self._is_abstention(answer):
            answerability = self.assess_evidence_answerability(
                question=question,
                evidence_chunks=context_chunks,
                reference=reference,
                strict=effective_strict,
            )
            if not answerability["answerable"]:
                return _with_transparency({
                    "faithfulness": 1.0,
                    "supported_claim_rate": 1.0,
                    "contradiction_rate": 0.0,
                    "unsupported_claim_rate": 0.0,
                    "abstention_rate": 1.0,
                    "appropriate_abstention_rate": 1.0,
                    "unnecessary_abstention_rate": 0.0,
                    "abstention_status": "appropriate_abstention",
                    "answerability": answerability,
                    "total_claims": 1,
                    "supported_claims_count": 1,
                    "contradiction_claims_count": 0,
                    "unsupported_claims_count": 0,
                    "claims_analysis": [{
                        "claim": answer,
                        "status": "entailed",
                        "nli_label": "entailment",
                        "error_type": None,
                        "judge_source": "abstention_check",
                    }],
                    "taxonomy_proportions": empty_taxonomy,
                })

            unnecessary_tax = dict(empty_taxonomy)
            unnecessary_tax["unnecessary_abstention"] = 1.0
            return _with_transparency({
                "faithfulness": 0.0,
                "supported_claim_rate": 0.0,
                "contradiction_rate": 0.0,
                "unsupported_claim_rate": 1.0,
                "abstention_rate": 1.0,
                "appropriate_abstention_rate": 0.0,
                "unnecessary_abstention_rate": 1.0,
                "abstention_status": "unnecessary_abstention",
                "answerability": answerability,
                "total_claims": 1,
                "supported_claims_count": 0,
                "contradiction_claims_count": 0,
                "unsupported_claims_count": 1,
                "claims_analysis": [{
                    "claim": answer,
                    "status": "unsupported",
                    "nli_label": "neutral",
                    "error_type": "unnecessary_abstention",
                    "judge_source": "abstention_check",
                }],
                "taxonomy_proportions": unnecessary_tax,
            })

        if not context_chunks:
            claim_count = len(split_into_sentences(answer))
            return _with_transparency({
                "faithfulness": 0.0,
                "supported_claim_rate": 0.0,
                "contradiction_rate": 0.0,
                "unsupported_claim_rate": 1.0,
                "abstention_rate": 0.0,
                "appropriate_abstention_rate": 0.0,
                "unnecessary_abstention_rate": 0.0,
                "abstention_status": "answered",
                "answerability": None,
                "total_claims": claim_count,
                "supported_claims_count": 0,
                "contradiction_claims_count": 0,
                "unsupported_claims_count": claim_count,
                "claims_analysis": [],
                "taxonomy_proportions": empty_taxonomy,
            })

        claims = split_into_sentences(answer)
        if not claims:
            return _with_transparency({
                "faithfulness": 1.0,
                "supported_claim_rate": 1.0,
                "contradiction_rate": 0.0,
                "unsupported_claim_rate": 0.0,
                "abstention_rate": 0.0,
                "appropriate_abstention_rate": 0.0,
                "unnecessary_abstention_rate": 0.0,
                "abstention_status": "answered",
                "answerability": None,
                "total_claims": 0,
                "supported_claims_count": 0,
                "contradiction_claims_count": 0,
                "unsupported_claims_count": 0,
                "claims_analysis": [],
                "taxonomy_proportions": empty_taxonomy,
            })

        passages = self._prepare_evidence_passages(context_chunks)
        full_context = " ".join(passages)

        entailed_count = 0
        contradiction_count = 0
        unsupported_count = 0
        nli_runtime_failed = False

        claims_analysis: List[Dict[str, Any]] = []
        error_counts = {k: 0 for k in HALLUCINATION_TYPES}

        valid_claim_indices = [idx for idx, claim in enumerate(claims) if len(claim.split()) >= 3]
        passage_probs_by_claim: Dict[int, np.ndarray] = {}
        if nli_model is not None and valid_claim_indices and passages:
            try:
                batch_pairs = [(p, claims[idx]) for idx in valid_claim_indices for p in passages]
                batch_probs = self._predict_nli_probs(nli_model, batch_pairs)
                stride = len(passages)
                for pos, claim_idx in enumerate(valid_claim_indices):
                    passage_probs_by_claim[claim_idx] = batch_probs[pos * stride:(pos + 1) * stride]
            except Exception as exc:
                if effective_strict:
                    raise EvaluatorModelLoadError(
                        f"NLI model '{self.nli_model_name}' failed during prediction: {exc}"
                    ) from exc
                logger.warning("NLI prediction failed; falling back to heuristics: %s", exc)
                nli_runtime_failed = True
                used_heuristic_fallback = True

        for claim_idx, claim in enumerate(claims):
            if len(claim.split()) < 3:
                unsupported_count += 1
                error_counts["extrinsic_extrapolation"] += 1
                claims_analysis.append({
                    "claim": claim,
                    "status": "unsupported",
                    "nli_label": "neutral",
                    "error_type": "short_claim",
                    "judge_source": "short_claim",
                })
                continue

            nli_label = "neutral"
            judge_source = "heuristic_fallback"
            if nli_model is not None and claim_idx in passage_probs_by_claim:
                cp = passage_probs_by_claim[claim_idx]
                best_entail_idx = int(np.argmax(cp[:, 1]))
                max_entail_prob = float(cp[best_entail_idx, 1])
                best_pred_idx = int(np.argmax(cp[best_entail_idx]))
                # MNLI standard mapping: 0=contradiction, 1=entailment, 2=neutral
                if max_entail_prob >= self.settings.NLI_ENTAILMENT_THRESHOLD or best_pred_idx == 1:
                    nli_label = "entailment"
                    judge_source = "nli"
                else:
                    # Sentence/2-sentence window check inside passages when whole-passage NLI is neutral
                    candidate_windows = self._select_candidate_windows(passages, claim, max_windows=6)
                    if candidate_windows:
                        try:
                            win_probs = self._predict_nli_probs(
                                nli_model, [(win, claim) for win in candidate_windows]
                            )
                            best_win_idx = int(np.argmax(win_probs[:, 1]))
                            win_entail_prob = float(win_probs[best_win_idx, 1])
                            win_pred_idx = int(np.argmax(win_probs[best_win_idx]))
                            if win_entail_prob >= self.settings.NLI_ENTAILMENT_THRESHOLD or win_pred_idx == 1:
                                nli_label = "entailment"
                                judge_source = "nli_window"
                        except Exception as exc:
                            if effective_strict:
                                raise EvaluatorModelLoadError(
                                    f"NLI model '{self.nli_model_name}' failed during prediction: {exc}"
                                ) from exc
                            logger.warning("NLI window prediction failed; falling back to heuristics: %s", exc)
                            nli_runtime_failed = True
                            used_heuristic_fallback = True
                            judge_source = "heuristic_fallback"

                    if nli_label == "neutral" and judge_source != "heuristic_fallback":
                        best_contra_idx = int(np.argmax(cp[:, 0]))
                        max_contra_prob = float(cp[best_contra_idx, 0])
                        contra_pred_idx = int(np.argmax(cp[best_contra_idx]))
                        if max_contra_prob >= self.settings.NLI_CONTRADICTION_THRESHOLD or contra_pred_idx == 0:
                            nli_label = "contradiction"
                        judge_source = "nli"

            if nli_label == "neutral":
                claim_numbers = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", claim))
                context_numbers = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", full_context))
                if claim_numbers and not claim_numbers.issubset(context_numbers):
                    nli_label = "contradiction"
                    if judge_source == "nli":
                        judge_source = "nli_plus_contradiction_heuristic"

                if nli_label == "neutral":
                    claim_err = HallucinationClassifier.classify_unsupported_claim(
                        claim=claim,
                        context=full_context,
                        context_precision=context_precision,
                    )
                    if claim_err == "intrinsic_contradiction":
                        nli_label = "contradiction"
                        if judge_source == "nli":
                            judge_source = "nli_plus_contradiction_heuristic"

            if nli_label == "entailment":
                entailed_count += 1
                claims_analysis.append({
                    "claim": claim,
                    "status": "entailed",
                    "nli_label": "entailment",
                    "error_type": None,
                    "judge_source": judge_source,
                })
            elif nli_label == "contradiction":
                contradiction_count += 1
                error_counts["intrinsic_contradiction"] += 1
                claims_analysis.append({
                    "claim": claim,
                    "status": "contradiction",
                    "nli_label": "contradiction",
                    "error_type": "intrinsic_contradiction",
                    "judge_source": judge_source,
                })
            else:
                unsupported_count += 1
                err_type = HallucinationClassifier.classify_unsupported_claim(
                    claim=claim,
                    context=full_context,
                    context_precision=context_precision,
                )
                error_counts[err_type] += 1
                claims_analysis.append({
                    "claim": claim,
                    "status": "unsupported",
                    "nli_label": "neutral",
                    "error_type": err_type,
                    "judge_source": judge_source,
                })

        total_claims = len(claims)
        supported_claim_rate = clamp_score(safe_divide(entailed_count, total_claims, default=1.0 if total_claims == 0 else 0.0))
        contradiction_rate = clamp_score(safe_divide(contradiction_count, total_claims, default=0.0))
        unsupported_claim_rate = clamp_score(safe_divide(unsupported_count, total_claims, default=0.0))
        faithfulness = supported_claim_rate

        total_hallucinated = contradiction_count + unsupported_count
        taxonomy_proportions = {}
        for k, count in error_counts.items():
            prop = safe_divide(count, total_hallucinated, default=0.0) if total_hallucinated > 0 else 0.0
            taxonomy_proportions[k] = round(prop, 4)

        final_impl = (
            "heuristic_fallback"
            if nli_model is None
            else ("nli_partial_fallback" if nli_runtime_failed else "nli_cross_encoder")
        )

        return _with_transparency({
            "evaluator_implementation": final_impl,
            "used_heuristic_fallback": bool(used_heuristic_fallback),
            "faithfulness": round(faithfulness, 4),
            "supported_claim_rate": round(supported_claim_rate, 4),
            "contradiction_rate": round(contradiction_rate, 4),
            "unsupported_claim_rate": round(unsupported_claim_rate, 4),
            "abstention_rate": 0.0,
            "appropriate_abstention_rate": 0.0,
            "unnecessary_abstention_rate": 0.0,
            "abstention_status": "answered",
            "answerability": None,
            "total_claims": total_claims,
            "supported_claims_count": entailed_count,
            "contradiction_claims_count": contradiction_count,
            "unsupported_claims_count": unsupported_count,
            "claims_analysis": claims_analysis,
            "taxonomy_proportions": taxonomy_proportions,
        })

    def compute_faithfulness(
        self,
        answer: str,
        context_chunks: List[str],
    ) -> float:
        """NLI-based Faithfulness score [0.0 - 1.0]."""
        faithfulness, _, _ = self.evaluate_claims(answer, context_chunks)
        return faithfulness

    def compute_answer_relevance(
        self,
        question: str,
        answer: str,
        embedding_manager: Optional[EmbeddingManager] = None,
    ) -> float:
        """Cosine similarity between question and generated answer embeddings."""
        if not question.strip() or not answer.strip():
            return 0.0

        em = embedding_manager or self.embedding_manager
        q_emb = em.get_query_embedding(question)
        a_emb = em.get_query_embedding(answer)

        cosine_sim = float(np.dot(q_emb, a_emb))
        return clamp_score(cosine_sim)

    def compute_context_precision(
        self,
        question: str,
        chunks: List[str],
        embedding_manager: Optional[EmbeddingManager] = None,
    ) -> float:
        """Average cosine similarity of retrieved context chunks to the user's question."""
        if not question.strip() or not chunks:
            return 0.0

        em = embedding_manager or self.embedding_manager
        q_emb = em.get_query_embedding(question)
        chunk_embs = em.get_embeddings(chunks)

        if chunk_embs.size == 0:
            return 0.0

        similarities = np.dot(chunk_embs, q_emb)
        avg_sim = float(np.mean(similarities))
        return clamp_score(avg_sim)

    def compute_retrieval_precision(
        self,
        chunks: List[str],
        question: str,
        threshold: Optional[float] = None,
        embedding_manager: Optional[EmbeddingManager] = None,
    ) -> float:
        """Proxy metric: fraction of retrieved chunks exceeding semantic similarity threshold."""
        if not question.strip() or not chunks:
            return 0.0

        cutoff = self.settings.RETRIEVAL_SIMILARITY_PROXY_THRESHOLD if threshold is None else float(threshold)
        em = embedding_manager or self.embedding_manager
        q_emb = em.get_query_embedding(question)
        chunk_embs = em.get_embeddings(chunks)

        if chunk_embs.size == 0:
            return 0.0

        similarities = np.dot(chunk_embs, q_emb)
        relevant_count = sum(1 for sim in similarities if sim >= cutoff)
        return clamp_score(safe_divide(relevant_count, len(chunks)))

    def compute_rank_sensitive_context_precision(
        self,
        chunks: List[str],
        question: str,
        retrieved_ids: Optional[List[str]] = None,
        relevant_ids: Optional[List[str]] = None,
        reference: Optional[str] = None,
        k: Optional[int] = None,
    ) -> Tuple[float, float, float]:
        """
        Calculates rank-sensitive Information Retrieval metrics (Context Precision@K, MRR@K, nDCG@K).

        Prefers independently labelled `relevant_ids` matched against `retrieved_ids` (ground-truth basis).
        When `relevant_ids` is unavailable, falls back to an embedding-similarity proxy cutoff
        (`Settings.RANK_SIMILARITY_PROXY_THRESHOLD`).
        """
        if not chunks:
            return 0.0, 0.0, 0.0

        relevance_vector: List[int] = []
        if retrieved_ids and relevant_ids:
            relevant_set = set(relevant_ids)
            relevance_vector = [1 if cid in relevant_set else 0 for cid in retrieved_ids]
        else:
            # Proxy relevance using semantic similarity threshold to question/reference
            target_text = reference if reference and reference.strip() else question
            if not target_text.strip():
                return 0.0, 0.0, 0.0
            q_emb = self.embedding_manager.get_query_embedding(target_text)
            chunk_embs = self.embedding_manager.get_embeddings(chunks)
            if chunk_embs.size == 0:
                return 0.0, 0.0, 0.0
            sims = np.dot(chunk_embs, q_emb)
            proxy_cutoff = self.settings.RANK_SIMILARITY_PROXY_THRESHOLD
            relevance_vector = [1 if float(s) >= proxy_cutoff else 0 for s in sims]

        total_rel = len(relevant_ids) if relevant_ids else max(1, sum(relevance_vector))
        k_val = k or len(chunks)

        ctx_prec = compute_rank_sensitive_context_precision(
            retrieved_chunk_relevance=relevance_vector,
            total_relevant=total_rel,
            k=k_val,
        )
        mrr = compute_mrr(retrieved_chunk_relevance=relevance_vector, k=k_val)
        ndcg = compute_ndcg(retrieved_chunk_relevance=relevance_vector, k=k_val)

        return round(ctx_prec, 4), round(mrr, 4), round(ndcg, 4)

    # ------------------------------------------------------------------
    # Reference-Based Metrics
    # ------------------------------------------------------------------

    def compute_factual_correctness(
        self,
        answer: str,
        reference: str,
        strict: Optional[bool] = None,
    ) -> float:
        """
        NLI-based factual claim verification against ground-truth reference answer.
        Unlike surface text similarity (ROUGE) or soft embeddings (BERTScore),
        factual correctness verifies whether each discrete factual assertion is strictly
        supported by the reference, with strict penalties for numerical and entity mutations.
        """
        if not answer.strip() or not reference.strip():
            return 0.0

        effective_strict = self.strict_mode if strict is None else bool(strict)
        nli_model = self._get_nli_model(strict=effective_strict)

        claims = split_into_sentences(answer)
        if not claims:
            return 1.0

        verified_claims = 0

        # Extract numerical tokens for entity-level verification
        ref_numbers = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", reference))

        for claim in claims:
            if len(claim.split()) < 3:
                verified_claims += 1
                continue

            # Numerical conflict check: mutated numbers invalidate claim correctness
            claim_numbers = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", claim))
            if claim_numbers and not claim_numbers.issubset(ref_numbers):
                continue

            is_entailed = False
            if nli_model is not None:
                try:
                    scores = nli_model.predict([(reference, claim)])[0]
                    exp_scores = np.exp(scores - np.max(scores))
                    probs = exp_scores / np.sum(exp_scores)
                    if probs[1] >= self.settings.NLI_ENTAILMENT_THRESHOLD or int(np.argmax(probs)) == 1:
                        is_entailed = True
                except Exception as exc:
                    if effective_strict:
                        raise EvaluatorModelLoadError(
                            f"NLI model '{self.nli_model_name}' failed during factual correctness check: {exc}"
                        ) from exc

            if not is_entailed:
                # Heuristic word overlap against reference
                claim_words = [w for w in clean_text(claim).lower().split() if len(w) > 3]
                ref_words = set(clean_text(reference).lower().split())
                if claim_words:
                    overlap = sum(1 for w in claim_words if w in ref_words) / len(claim_words)
                    if overlap >= self.settings.LEXICAL_OVERLAP_FALLBACK_THRESHOLD:
                        is_entailed = True

            if is_entailed:
                verified_claims += 1

        return clamp_score(safe_divide(verified_claims, len(claims), default=0.0))

    def compute_answer_correctness(
        self,
        answer: str,
        reference: str,
        strict: Optional[bool] = None,
    ) -> Dict[str, float]:
        """
        Multi-component Answer Correctness Evaluation:
        1. ROUGE-L: Lexical overlap via longest common subsequence (LCS n-gram recall/precision).
        2. BERTScore: Dense semantic similarity in embedding space.
        3. Factual Correctness: NLI-grounded claim-level entailment and numerical validation.

        Theoretical Justification for Weights (0.20 ROUGE-L, 0.30 BERTScore, 0.50 Factual Correctness):
        Surface lexical overlap and soft embeddings are susceptible to false positives (e.g. inverted
        dates, swapped negation, or mutated quantities retain high BERTScore). Factual claim entailment
        serves as the primary anchor (50%), supplemented by semantic coherence (30%) and lexical overlap (20%).
        """
        if not answer.strip() or not reference.strip():
            return {
                "rouge_l_f1": 0.0,
                "bertscore_f1": 0.0,
                "factual_correctness": 0.0,
                "answer_correctness": 0.0,
            }

        # 1. ROUGE-L (with native pure-Python LCS fallback)
        rouge_l_f1 = 0.0
        try:
            scorer = self._get_rouge_scorer()
            if scorer:
                scores = scorer.score(reference, answer)
                rouge_l_f1 = float(scores["rougeL"].fmeasure)
            else:
                rouge_l_f1 = compute_rouge_l_native(reference, answer)
        except Exception:
            rouge_l_f1 = compute_rouge_l_native(reference, answer)

        # 2. Semantic Embedding Similarity (BERTScore surrogate)
        bertscore_f1 = 0.0
        try:
            import bert_score
            p, r, f1 = bert_score.score(
                [answer],
                [reference],
                lang="en",
                verbose=False,
                rescale_with_baseline=False,
            )
            bertscore_f1 = float(f1[0])
        except Exception:
            try:
                emb_ans = self.embedding_manager.get_query_embedding(answer)
                emb_ref = self.embedding_manager.get_query_embedding(reference)
                bertscore_f1 = float(np.dot(emb_ans, emb_ref))
            except Exception:
                bertscore_f1 = rouge_l_f1

        # 3. Factual Claim Verification (NLI + Entity consistency)
        factual_correctness = self.compute_factual_correctness(answer, reference, strict=strict)

        rouge_l_f1 = clamp_score(rouge_l_f1)
        bertscore_f1 = clamp_score(bertscore_f1)
        factual_correctness = clamp_score(factual_correctness)

        combined = 0.20 * rouge_l_f1 + 0.30 * bertscore_f1 + 0.50 * factual_correctness

        return {
            "rouge_l_f1": round(rouge_l_f1, 4),
            "bertscore_f1": round(bertscore_f1, 4),
            "factual_correctness": round(factual_correctness, 4),
            "answer_correctness": round(combined, 4),
        }

    def compute_context_recall(
        self,
        question: str,
        chunks: List[str],
        reference: str,
        embedding_manager: Optional[EmbeddingManager] = None,
    ) -> float:
        """Measure coverage of reference answer content by the concatenated retrieved context."""
        if not reference.strip() or not chunks:
            return 0.0

        em = embedding_manager or self.embedding_manager
        concat_context = " ".join([c.strip() for c in chunks if c.strip()])

        ref_emb = em.get_query_embedding(reference)
        context_emb = em.get_query_embedding(concat_context[:2048])

        score = float(np.dot(ref_emb, context_emb))
        return clamp_score(score)

    def compute_retrieval_recall(
        self,
        retrieved_ids: Optional[List[str]],
        relevant_ids: Optional[List[str]],
    ) -> float:
        """Standard Recall@K: fraction of ground-truth relevant document IDs successfully retrieved."""
        if not relevant_ids:
            return 0.0

        if not retrieved_ids:
            return 0.0

        retrieved_set = set(retrieved_ids)
        relevant_set = set(relevant_ids)

        intersect = retrieved_set.intersection(relevant_set)
        return clamp_score(safe_divide(len(intersect), len(relevant_set)))

    @staticmethod
    def compute_hallucination_rate(faithfulness: float) -> float:
        """Hallucination Rate is 1.0 - faithfulness."""
        f = clamp_score(faithfulness)
        return round(1.0 - f, 4)

    def evaluate_answer_against_evidence(
        self,
        question: str,
        answer: str,
        evidence_chunks: Optional[List[str]] = None,
        retrieved_chunks: Optional[List[str]] = None,
        reference: Optional[str] = None,
        retrieved_ids: Optional[List[str]] = None,
        relevant_ids: Optional[List[str]] = None,
        strict: Optional[bool] = None,
        is_rag_condition: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate an answer with strict separation between:
        1. Gold-Evidence Factual Support (against benchmark gold evidence when supplied).
        2. Retrieved-Context Faithfulness (for RAG conditions against the exact retrieved context;
           N/A for closed-book baseline; never substitutes gold passages when retrieval is empty).
        3. Retrieval Relevance (rank-sensitive ID or proxy IR metrics).
        4. Answer Correctness (against reference answer when available).
        """
        clean_evidence = [c.strip() for c in (evidence_chunks or []) if isinstance(c, str) and c.strip()]
        clean_retrieved = [c.strip() for c in (retrieved_chunks or []) if isinstance(c, str) and c.strip()]
        ref_text = reference.strip() if isinstance(reference, str) and reference.strip() else ""
        rag_mode = bool(clean_retrieved) if is_rag_condition is None else bool(is_rag_condition)

        if clean_evidence:
            common_evidence = clean_evidence
            evidence_basis = "gold_evidence"
        elif clean_retrieved:
            common_evidence = clean_retrieved
            evidence_basis = "retrieved_context"
        elif ref_text:
            common_evidence = [ref_text]
            evidence_basis = "reference_fallback"
        else:
            common_evidence = []
            evidence_basis = "none"

        evidence_precision = (
            self.compute_context_precision(question, common_evidence)
            if common_evidence
            else 0.0
        )
        claim_breakdown = self.compute_claim_breakdown(
            answer=answer,
            context_chunks=common_evidence,
            context_precision=evidence_precision,
            question=question,
            reference=ref_text or None,
            strict=strict,
        )
        faithfulness = claim_breakdown["faithfulness"]
        hallucination_rate = self.compute_hallucination_rate(faithfulness)
        ans_relevance = self.compute_answer_relevance(question, answer)

        has_gt_ids = bool(retrieved_ids and relevant_ids)
        if not clean_retrieved:
            retrieval_eval_mode = "empty_retrieval" if rag_mode else "none"
            is_retrieval_proxy = False
        elif has_gt_ids:
            retrieval_eval_mode = "ground_truth_ids"
            is_retrieval_proxy = False
        else:
            retrieval_eval_mode = "embedding_similarity_proxy"
            is_retrieval_proxy = True

        ctx_precision = self.compute_context_precision(question, clean_retrieved)
        rank_ctx_prec, mrr_score, ndcg_score = self.compute_rank_sensitive_context_precision(
            chunks=clean_retrieved,
            question=question,
            retrieved_ids=retrieved_ids,
            relevant_ids=relevant_ids,
            reference=ref_text or None,
        )
        ret_precision = self.compute_retrieval_precision(clean_retrieved, question)

        metrics: Dict[str, float] = {
            "faithfulness": round(faithfulness, 4),
            "supported_claim_rate": round(claim_breakdown["supported_claim_rate"], 4),
            "contradiction_rate": round(claim_breakdown["contradiction_rate"], 4),
            "unsupported_claim_rate": round(claim_breakdown["unsupported_claim_rate"], 4),
            "hallucination_rate": round(hallucination_rate, 4),
            "abstention_rate": round(claim_breakdown.get("abstention_rate", 0.0), 4),
            "appropriate_abstention_rate": round(claim_breakdown.get("appropriate_abstention_rate", 0.0), 4),
            "unnecessary_abstention_rate": round(claim_breakdown.get("unnecessary_abstention_rate", 0.0), 4),
            "answer_relevance": round(ans_relevance, 4),
            "context_precision": round(ctx_precision, 4),
            "proxy_context_similarity": round(ctx_precision, 4),
            "rank_sensitive_context_precision": round(rank_ctx_prec, 4),
            "mrr": round(mrr_score, 4),
            "ndcg": round(ndcg_score, 4),
            "retrieval_precision": round(ret_precision, 4),
            "proxy_retrieval_precision": round(ret_precision, 4),
        }
        if evidence_basis == "gold_evidence":
            metrics["gold_evidence_factual_support"] = round(faithfulness, 4)

        if has_gt_ids and retrieved_ids and relevant_ids:
            rel_set = set(relevant_ids)
            gt_prec = sum(1 for cid in retrieved_ids if cid in rel_set) / len(retrieved_ids)
            metrics["ground_truth_retrieval_precision"] = round(gt_prec, 4)
        elif clean_retrieved:
            # Explicitly expose proxy-labelled rank metrics when IDs were absent
            metrics["proxy_rank_context_precision"] = round(rank_ctx_prec, 4)
            metrics["proxy_mrr"] = round(mrr_score, 4)
            metrics["proxy_ndcg"] = round(ndcg_score, 4)

        # Independent Metric 2: Retrieved-Context Faithfulness (RAG only; never substitutes gold evidence)
        retrieved_context_faithfulness_val: Optional[float] = None
        retrieved_context_status = "not_applicable_closed_book"
        retrieved_context_evidence_basis = "not_applicable"
        ctx_breakdown: Optional[Dict[str, Any]] = None

        if rag_mode:
            if not clean_retrieved:
                retrieved_context_status = "empty_retrieval"
                retrieved_context_evidence_basis = "empty_retrieved_context"
                ctx_breakdown = self.compute_claim_breakdown(
                    answer=answer,
                    context_chunks=[],
                    context_precision=0.0,
                    question=question,
                    reference=None,
                    strict=strict,
                )
            else:
                retrieved_context_status = "evaluated"
                retrieved_context_evidence_basis = "retrieved_context"
                if evidence_basis == "retrieved_context" or common_evidence == clean_retrieved:
                    ctx_breakdown = claim_breakdown
                else:
                    ctx_breakdown = self.compute_claim_breakdown(
                        answer=answer,
                        context_chunks=clean_retrieved,
                        context_precision=ctx_precision,
                        question=question,
                        reference=ref_text or None,
                        strict=strict,
                    )

            retrieved_context_faithfulness_val = round(float(ctx_breakdown["faithfulness"]), 4)
            metrics["retrieved_context_faithfulness"] = retrieved_context_faithfulness_val
            metrics["context_faithfulness"] = retrieved_context_faithfulness_val
            metrics["retrieved_context_supported_claim_rate"] = round(float(ctx_breakdown["supported_claim_rate"]), 4)
            metrics["retrieved_context_contradiction_rate"] = round(float(ctx_breakdown["contradiction_rate"]), 4)
            metrics["retrieved_context_unsupported_claim_rate"] = round(float(ctx_breakdown["unsupported_claim_rate"]), 4)
            metrics["retrieved_context_hallucination_rate"] = round(
                self.compute_hallucination_rate(retrieved_context_faithfulness_val), 4
            )

        if ref_text:
            correctness_dict = self.compute_answer_correctness(answer, ref_text, strict=strict)
            metrics.update(correctness_dict)

            ctx_recall = self.compute_context_recall(question, clean_retrieved, ref_text)
            metrics["context_recall"] = round(ctx_recall, 4)
            metrics["proxy_context_recall_similarity"] = round(ctx_recall, 4)

        if relevant_ids:
            ret_recall = self.compute_retrieval_recall(retrieved_ids, relevant_ids)
            metrics["retrieval_recall"] = round(ret_recall, 4)

        retrieval_metric_classification = {
            "context_precision": "embedding_similarity_proxy",
            "retrieval_precision": "embedding_similarity_proxy",
            "context_recall": "embedding_similarity_proxy",
            "rank_sensitive_context_precision": "ground_truth_ids" if has_gt_ids else "embedding_similarity_proxy",
            "mrr": "ground_truth_ids" if has_gt_ids else "embedding_similarity_proxy",
            "ndcg": "ground_truth_ids" if has_gt_ids else "embedding_similarity_proxy",
            "retrieval_recall": "ground_truth_ids" if relevant_ids else "unavailable",
        }
        if has_gt_ids:
            retrieval_metric_classification["ground_truth_retrieval_precision"] = "ground_truth_ids"

        metric_provenance = {
            "gold_evidence_factual_support": {
                "applicable": evidence_basis == "gold_evidence",
                "evidence_basis": evidence_basis,
                "num_chunks": len(common_evidence),
                "score": round(faithfulness, 4) if evidence_basis == "gold_evidence" else None,
            },
            "retrieved_context_faithfulness": {
                "applicable": rag_mode,
                "status": retrieved_context_status,
                "evidence_basis": retrieved_context_evidence_basis,
                "num_chunks": len(clean_retrieved),
                "score": retrieved_context_faithfulness_val,
            },
            "retrieval_relevance": {
                "mode": retrieval_eval_mode,
                "is_proxy": is_retrieval_proxy,
                "num_retrieved": len(clean_retrieved),
            },
            "answer_correctness": {
                "applicable": bool(ref_text),
                "evidence_basis": "reference_answer" if ref_text else "unavailable",
            },
        }

        details = {
            "evidence_basis": evidence_basis,
            "gold_evidence_basis": evidence_basis,
            "gold_evidence_factual_support": round(faithfulness, 4) if evidence_basis == "gold_evidence" else None,
            "retrieved_context_applicable": rag_mode,
            "retrieved_context_status": retrieved_context_status,
            "retrieved_context_evidence_basis": retrieved_context_evidence_basis,
            "retrieved_context_faithfulness": retrieved_context_faithfulness_val,
            "retrieved_context_claims_count": ctx_breakdown.get("total_claims", 0) if ctx_breakdown else None,
            "retrieved_context_supported_claims_count": ctx_breakdown.get("supported_claims_count", 0) if ctx_breakdown else None,
            "retrieved_context_contradiction_claims_count": ctx_breakdown.get("contradiction_claims_count", 0) if ctx_breakdown else None,
            "retrieved_context_unsupported_claims_count": ctx_breakdown.get("unsupported_claims_count", 0) if ctx_breakdown else None,
            "retrieved_context_claims_analysis": ctx_breakdown.get("claims_analysis", []) if ctx_breakdown else None,
            "retrieved_context_error_taxonomy": ctx_breakdown.get("taxonomy_proportions", {}) if ctx_breakdown else None,
            "metric_provenance": metric_provenance,
            "retrieval_evaluation_mode": retrieval_eval_mode,
            "is_retrieval_proxy": is_retrieval_proxy,
            "retrieval_metric_classification": retrieval_metric_classification,
            "retrieval_metric_definitions": RETRIEVAL_METRIC_DEFINITIONS,
            "evaluation_thresholds": self.get_thresholds(),
            "num_evidence_chunks": len(common_evidence),
            "num_context_chunks": len(clean_retrieved),
            "has_reference": bool(ref_text),
            "abstention_status": claim_breakdown.get("abstention_status", "answered"),
            "answerability": claim_breakdown.get("answerability"),
            "evaluator_implementation": claim_breakdown.get("evaluator_implementation", self.evaluator_implementation),
            "evaluator_version": claim_breakdown.get("evaluator_version", self.evaluator_version),
            "nli_model_name": claim_breakdown.get("nli_model_name", self.nli_model_name),
            "nli_model_loaded": claim_breakdown.get("nli_model_loaded", self.nli_loaded),
            "nli_model_version": claim_breakdown.get("nli_model_version", self.nli_model_version),
            "used_heuristic_fallback": claim_breakdown.get("used_heuristic_fallback", not self.nli_loaded),
            "claims_count": claim_breakdown.get("total_claims", 0),
            "supported_claims_count": claim_breakdown.get("supported_claims_count", 0),
            "contradiction_claims_count": claim_breakdown.get("contradiction_claims_count", 0),
            "unsupported_claims_count": claim_breakdown.get("unsupported_claims_count", 0),
            "claims_analysis": claim_breakdown.get("claims_analysis", []),
            "error_taxonomy": claim_breakdown.get("taxonomy_proportions", {}),
        }

        return {
            "metrics": metrics,
            "error_taxonomy": claim_breakdown["taxonomy_proportions"],
            "details": details,
        }

    def evaluate_qa_pair(
        self,
        question: str,
        answer: str,
        context_chunks: List[str],
        reference: Optional[str] = None,
        retrieved_ids: Optional[List[str]] = None,
        relevant_ids: Optional[List[str]] = None,
        evidence_chunks: Optional[List[str]] = None,
        strict: Optional[bool] = None,
        is_rag_condition: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Compute all applicable reference-free, reference-based, and error taxonomy metrics."""
        return self.evaluate_answer_against_evidence(
            question=question,
            answer=answer,
            evidence_chunks=evidence_chunks if evidence_chunks is not None else context_chunks,
            retrieved_chunks=context_chunks,
            reference=reference,
            retrieved_ids=retrieved_ids,
            relevant_ids=relevant_ids,
            strict=strict,
            is_rag_condition=is_rag_condition,
        )


def get_evaluator(strict_mode: Optional[bool] = None) -> HallucinationEvaluator:
    """Return singleton HallucinationEvaluator instance."""
    return HallucinationEvaluator(strict_mode=strict_mode)
