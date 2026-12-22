#!/usr/bin/env python3
"""Real-model RAG hallucination evaluation on publicly sourced RAGTruth + HaluEval benchmarks.

Conditions (temperature=0.0, deterministic, shared bge-base-en-v1.5 embeddings):
  1. Unaugmented Baseline (Closed-Book)           -> rag_pipeline.answer_standard
  2. Dense RAG         (K=1)                      -> answer_with_rag(top_k=1, mode=semantic)
  3. Dense RAG         (K=3)                      -> answer_with_rag(top_k=3, mode=semantic)
  4. Dense RAG         (K=5)                      -> answer_with_rag(top_k=5, mode=semantic)
  5. BM25 RAG          (K=5)                      -> answer_with_rag(top_k=5, mode=bm25)
  6. Hybrid RAG        (K=5)                      -> answer_with_rag(top_k=5, mode=hybrid)
  7. Hybrid RAG + XEnc (K=5)                      -> answer_with_rag(top_k=5, mode=hybrid,
                                                    use_reranking=True)

Outputs: separate real_benchmark and simulation_benchmark raw/summary files
with bootstrap CIs, McNemar paired tests, Holm-Bonferroni FWER correction.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import random
import re
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

backend_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_root))

from app.config import get_settings
import app.core.rag_pipeline as rag_pipeline_mod
import app.core.retriever as retriever_mod
from app.core.embeddings import get_embedding_manager
from app.core.evaluator import get_evaluator
from app.core.llm_client import LLMProviderError
from app.core.rag_pipeline import RAGPipeline
from app.core.reranker import get_reranker
from app.core.retriever import Retriever
from app.core.vector_store import FAISSVectorStore
from app.utils.statistical_tests import (
    holm_bonferroni_correction,
    mcnemar_test,
    question_clustered_bootstrap,
)
from app.utils.text_utils import to_repo_relative_path

EXPERIMENTS_DIR = backend_root / "data" / "experiments"
BENCHMARK_DIR = backend_root / "data" / "benchmarks"

EXPERIMENT_IMPLEMENTATION_VERSION = "2.0.0"
FAITHFUL_THRESHOLD = get_settings().FAITHFULNESS_THRESHOLD
_SIMULATION_BACKENDS = ("simulation", "benchmark_simulation", "mock")


def get_component_versions() -> Dict[str, str]:
    """Read explicit pipeline, prompt, retrieval, and experiment implementation versions."""
    return {
        "rag_prompt_template_version": str(rag_pipeline_mod.RAG_PROMPT_TEMPLATE_VERSION),
        "retrieval_algorithm_version": str(retriever_mod.RETRIEVAL_ALGORITHM_VERSION),
        "rag_pipeline_version": str(rag_pipeline_mod.RAG_PIPELINE_VERSION),
        "experiment_implementation_version": str(EXPERIMENT_IMPLEMENTATION_VERSION),
    }

CONDITIONS: list[tuple[str, str, int, str, bool]] = [
    ("unaugmented_baseline", "Unaugmented Baseline (Closed-Book)", 0, "semantic", False),
    ("dense_rag_k1", "Dense RAG (K=1)", 1, "semantic", False),
    ("dense_rag_k3", "Dense RAG (K=3)", 3, "semantic", False),
    ("dense_rag_k5", "Dense RAG (K=5)", 5, "semantic", False),
    ("bm25_rag_k5", "BM25 RAG (K=5)", 5, "bm25", False),
    ("hybrid_rag_k5", "Hybrid RAG (Dense+BM25, K=5)", 5, "hybrid", False),
    ("hybrid_reranker_k5", "Hybrid RAG + Cross-Encoder (K=5)", 5, "hybrid", True),
]

# Approximate per-1M-token pricing in USD for cost estimation; returns None when unknown
_MODEL_PRICING_PER_1M: Dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "llama3-8b-8192": (0.05, 0.08),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "mixtral-8x7b-32768": (0.24, 0.24),
}


def _estimate_cost_usd(
    backend: str,
    model: str,
    token_usage: Optional[Dict[str, Any]],
) -> Optional[float]:
    b = (backend or "").lower().strip()
    if b in ("ollama", "huggingface", "simulation", "benchmark_simulation", "mock"):
        return 0.0
    if not token_usage:
        return None
    model_key = (model or "").lower().strip()
    rates = _MODEL_PRICING_PER_1M.get(model_key)
    if rates is None:
        return None
    p_tok = float(token_usage.get("prompt_tokens", 0) or 0)
    c_tok = float(token_usage.get("completion_tokens", 0) or 0)
    return round((p_tok * rates[0] + c_tok * rates[1]) / 1_000_000.0, 8)


def _compute_answer_completeness(answer: str, reference: Optional[str]) -> Optional[float]:
    """Compute lexical coverage (content-word recall) of answer against reference when available."""
    if not reference or not reference.strip():
        return None
    ref_tokens = [w for w in re.findall(r"\b[a-z0-9]{2,}\b", reference.lower())]
    if not ref_tokens:
        return None
    ans_tokens = set(re.findall(r"\b[a-z0-9]{2,}\b", (answer or "").lower()))
    if not ans_tokens:
        return 0.0
    ref_set = set(ref_tokens)
    return round(float(len(ref_set & ans_tokens) / len(ref_set)), 4)


def _sha256_json(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class DiskCache:
    """Thread-safe JSONL-backed persistent disk cache for experiment condition outputs."""

    def __init__(self, cache_file: Path) -> None:
        self.cache_file = Path(cache_file)
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._load()

    @staticmethod
    def make_key(
        question_id: str,
        question: str,
        benchmark: str,
        dataset_version: str,
        dataset_split: str,
        gold_context: List[str],
        reference: str,
        condition: tuple[str, str, int, str, bool],
        backend: str,
        model: str,
        temperature: float,
        max_tokens: int,
        strict_mode: bool,
        embedding_metadata: Dict[str, Any],
        reranker_metadata: Dict[str, Any],
        evaluator_metadata: Dict[str, Any],
        faithful_threshold: float,
        component_versions: Optional[Dict[str, str]] = None,
        retrieval_scope: str = "shared_corpus",
    ) -> str:
        cond_key, _cond_name, top_k, retrieval_mode, use_reranking = condition
        bm25_w = get_settings().DEFAULT_BM25_WEIGHT if retrieval_mode == "hybrid" else 0.0
        versions = component_versions if component_versions is not None else get_component_versions()
        payload = {
            "question_id": question_id,
            "question": question,
            "benchmark": benchmark,
            "dataset_version": dataset_version,
            "dataset_split": dataset_split,
            "gold_context": gold_context,
            "reference": reference,
            "condition": cond_key,
            "component_versions": versions,
            "retrieval_config": {
                "top_k": top_k,
                "retrieval_mode": retrieval_mode,
                "use_reranking": use_reranking,
                "bm25_weight": bm25_w,
                "question_isolation": retrieval_scope != "shared_corpus",
                "retrieval_scope": retrieval_scope,
            },
            "llm_config": {
                "backend": backend,
                "model": model,
                "temperature": float(temperature),
                "max_tokens": int(max_tokens),
                "strict_real_inference": bool(strict_mode),
            },
            "embedding_config": {
                "model_name": embedding_metadata.get("model_name"),
                "version": embedding_metadata.get("version"),
                "implementation": embedding_metadata.get("implementation"),
                "is_fallback": embedding_metadata.get("is_fallback"),
            },
            "reranker_config": {
                "model_name": reranker_metadata.get("model_name"),
                "version": reranker_metadata.get("version"),
                "implementation": reranker_metadata.get("implementation"),
                "is_fallback": reranker_metadata.get("is_fallback"),
            }
            if use_reranking
            else None,
            "evaluation_config": {
                "evaluator_implementation": evaluator_metadata.get("evaluator_implementation"),
                "evaluator_version": evaluator_metadata.get("evaluator_version"),
                "nli_model_name": evaluator_metadata.get("nli_model_name"),
                "nli_model_version": evaluator_metadata.get("nli_model_version"),
                "nli_model_loaded": evaluator_metadata.get("nli_model_loaded"),
                "thresholds": evaluator_metadata.get("thresholds"),
                "faithful_threshold": faithful_threshold,
            },
        }
        return _sha256_json(payload)

    def _load(self) -> None:
        if not self.cache_file.exists():
            return
        with self._lock:
            with open(self.cache_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                        key = record.get("key")
                        data = record.get("data")
                        if isinstance(key, str) and isinstance(data, dict):
                            self._cache[key] = data
                    except json.JSONDecodeError:
                        continue

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            cached = self._cache.get(key)
            return dict(cached) if cached is not None else None

    def set(self, key: str, data: Dict[str, Any]) -> None:
        with self._lock:
            self._cache[key] = dict(data)
            with open(self.cache_file, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "data": data}, ensure_ascii=False) + "\n")


def _flatten_passages(raw_context: Any) -> list[str]:
    """Flatten nested passage lists defensively into a list of non-empty strings."""
    if not raw_context:
        return []
    passages: list[str] = []
    if isinstance(raw_context, str):
        stripped = raw_context.strip()
        if stripped:
            passages.append(stripped)
        return passages
    if isinstance(raw_context, list):
        for entry in raw_context:
            passages.extend(_flatten_passages(entry))
    return passages


def _load_single_benchmark(path: Path, default_benchmark: str) -> list[dict[str, Any]]:
    """Load items from one benchmark JSON file while preserving original metadata."""
    if not path.exists():
        print(f"WARNING: benchmark file not found: {path}")
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    items: list[dict[str, Any]] = []
    for it in data:
        rec = dict(it)
        if not rec.get("benchmark"):
            rec["benchmark"] = default_benchmark
        items.append(rec)
    return items


def _deterministic_sample(pool: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    """Deterministically shuffle a benchmark pool by ID + seed and return up to `count` items."""
    if count <= 0 or not pool:
        return []
    ordered = sorted(pool, key=lambda x: str(x.get("id", "")))
    rng = random.Random(seed)
    rng.shuffle(ordered)
    return ordered[: min(count, len(ordered))]


def sample_benchmark_items(
    ragtruth_path: Path,
    halueval_path: Path,
    max_items: Optional[int] = None,
    max_ragtruth: Optional[int] = None,
    max_halueval: Optional[int] = None,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Load and deterministically sample RAGTruth and HaluEval benchmark items.

    When `max_items` is given without explicit per-dataset limits, allocates a
    balanced 50/50 quota across both non-empty datasets and backfills from the
    other dataset if one has fewer records than its share.
    """
    rt_pool = _load_single_benchmark(ragtruth_path, "RAGTruth")
    he_pool = _load_single_benchmark(halueval_path, "HaluEval")

    n_rt_avail = len(rt_pool)
    n_he_avail = len(he_pool)

    if max_ragtruth is not None and max_halueval is not None:
        rt_target = min(max(0, max_ragtruth), n_rt_avail)
        he_target = min(max(0, max_halueval), n_he_avail)
        if max_items is not None and (rt_target + he_target) > max(0, max_items):
            cap = max(0, max_items)
            half = cap // 2
            rt_new = min(rt_target, half + (cap % 2))
            he_new = min(he_target, half)
            rem = cap - (rt_new + he_new)
            if rem > 0 and rt_target > rt_new:
                add_rt = min(rem, rt_target - rt_new)
                rt_new += add_rt
                rem -= add_rt
            if rem > 0 and he_target > he_new:
                add_he = min(rem, he_target - he_new)
                he_new += add_he
            rt_target, he_target = rt_new, he_new
    elif max_ragtruth is not None:
        rt_target = min(max(0, max_ragtruth), n_rt_avail)
        if max_items is not None:
            he_target = min(max(0, max_items - rt_target), n_he_avail)
        else:
            he_target = n_he_avail
    elif max_halueval is not None:
        he_target = min(max(0, max_halueval), n_he_avail)
        if max_items is not None:
            rt_target = min(max(0, max_items - he_target), n_rt_avail)
        else:
            rt_target = n_rt_avail
    elif max_items is not None:
        total_cap = max(0, max_items)
        if n_rt_avail > 0 and n_he_avail > 0:
            half = total_cap // 2
            rt_want = half + (total_cap % 2)
            he_want = half
            rt_target = min(rt_want, n_rt_avail)
            he_target = min(he_want, n_he_avail)
            rem = total_cap - (rt_target + he_target)
            if rem > 0 and n_rt_avail > rt_target:
                add_rt = min(rem, n_rt_avail - rt_target)
                rt_target += add_rt
                rem -= add_rt
            if rem > 0 and n_he_avail > he_target:
                add_he = min(rem, n_he_avail - he_target)
                he_target += add_he
        elif n_rt_avail > 0:
            rt_target = min(total_cap, n_rt_avail)
            he_target = 0
        else:
            rt_target = 0
            he_target = min(total_cap, n_he_avail)
    else:
        rt_target = n_rt_avail
        he_target = n_he_avail

    rt_selected = _deterministic_sample(rt_pool, rt_target, seed=seed)
    he_selected = _deterministic_sample(he_pool, he_target, seed=seed + 1)
    items = rt_selected + he_selected

    selected_counts = {
        "RAGTruth": len(rt_selected),
        "HaluEval": len(he_selected),
    }
    evaluated_benchmarks = [name for name, cnt in selected_counts.items() if cnt > 0]
    warnings: list[str] = []
    if selected_counts["RAGTruth"] == 0:
        warnings.append("0 records selected from RAGTruth; RAGTruth was not evaluated.")
    if selected_counts["HaluEval"] == 0:
        warnings.append("0 records selected from HaluEval; HaluEval was not evaluated.")

    stats = {
        "seed": seed,
        "requested_limits": {
            "max_items": max_items,
            "max_ragtruth": max_ragtruth,
            "max_halueval": max_halueval,
        },
        "available_counts": {
            "RAGTruth": n_rt_avail,
            "HaluEval": n_he_avail,
        },
        "selected_counts": selected_counts,
        "total_selected": len(items),
        "evaluated_benchmarks": evaluated_benchmarks,
        "warnings": warnings,
    }
    return items, stats


def load_benchmark_items(
    ragtruth_path: Path,
    halueval_path: Path,
    max_items: Optional[int] = None,
    max_ragtruth: Optional[int] = None,
    max_halueval: Optional[int] = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load and deterministically sample benchmark items from the sourced JSON files."""
    items, _stats = sample_benchmark_items(
        ragtruth_path=ragtruth_path,
        halueval_path=halueval_path,
        max_items=max_items,
        max_ragtruth=max_ragtruth,
        max_halueval=max_halueval,
        seed=seed,
    )
    return items


def initialize_knowledge_base(
    items: list[dict[str, Any]],
    strict: bool = False,
    vector_store: Optional[FAISSVectorStore] = None,
) -> Dict[str, Any]:
    """Index benchmark gold-context passages into the vector store with question_id metadata."""
    store = vector_store if vector_store is not None else FAISSVectorStore.create_isolated()
    store.clear()
    embedding_manager = get_embedding_manager(strict_mode=strict)
    embedding_metadata = embedding_manager.get_metadata(ensure_loaded=True, strict=strict)

    chunks: list[dict[str, Any]] = []
    for item_idx, it in enumerate(items):
        q_id = str(it.get("id") or f"q-{item_idx}")
        bench = str(it.get("benchmark", "benchmark")).lower()
        document_id = f"benchmark_{bench}_{q_id}"
        filename = f"{bench}_{q_id}.txt"
        passages = _flatten_passages(it.get("gold_context", []))
        provenance = str(it.get("provenance") or "sourced")
        for idx, passage in enumerate(passages):
            chunks.append({
                "id": f"{q_id}_gold_{idx}",
                "document_id": document_id,
                "question_id": q_id,
                "provenance": provenance,
                "filename": filename,
                "chunk_index": idx,
                "content": passage,
                "is_gold": True,
                "target_question": it.get("question", ""),
            })
    if not chunks:
        print("WARNING: no context chunks to index; RAG conditions will retrieve nothing.")
        return embedding_metadata
    texts = [c["content"] for c in chunks]
    print(f"Indexing {len(texts)} passages...", flush=True)
    embeddings = embedding_manager.get_embeddings(texts, strict=strict)
    store.add_chunks(chunks, embeddings, document_id="benchmark_corpus")
    print(
        f"Indexed {len(chunks)} benchmark context passages using "
        f"{embedding_metadata['model_name']} ({embedding_metadata['implementation']})."
    )
    return embedding_metadata


def run_condition(
    rag_pipeline: Any,
    evaluator: Any,
    condition: tuple[str, str, int, str, bool],
    question_id: str,
    question: str,
    reference: str,
    gold_context: Optional[List[str]],
    model_config: dict[str, Any],
    strict: bool = False,
    embedding_metadata: Optional[Dict[str, Any]] = None,
    reranker_metadata: Optional[Dict[str, Any]] = None,
    evaluator_metadata: Optional[Dict[str, Any]] = None,
    faithful_threshold: Optional[float] = None,
    question_isolation: bool = False,
) -> dict[str, Any]:
    """Run a single retrieval condition for one question and record full experiment metadata."""
    key, name, top_k, mode, rerank = condition
    gold_passages = _flatten_passages(gold_context)
    relevant_ids = [f"{question_id}_gold_{idx}" for idx in range(len(gold_passages))]
    ref_clean = reference if reference and reference.strip() else None
    f_threshold = float(get_settings().FAITHFULNESS_THRESHOLD if faithful_threshold is None else faithful_threshold)
    bm25_w = float(get_settings().DEFAULT_BM25_WEIGHT) if mode == "hybrid" else 0.0

    if key == "unaugmented_baseline":
        ans_res = rag_pipeline.answer_standard(question, model_config=model_config)
        retrieved_chunks: list[Any] = []
        ctx_texts: list[str] = []
        retrieved_ids: list[str] = []
        eval_out = evaluator.evaluate_answer_against_evidence(
            question=question,
            answer=ans_res.answer,
            evidence_chunks=gold_passages,
            retrieved_chunks=None,
            reference=ref_clean,
            retrieved_ids=None,
            relevant_ids=relevant_ids or None,
            strict=strict,
            is_rag_condition=False,
        )
    else:
        ans_res = rag_pipeline.answer_with_rag(
            question=question,
            top_k=top_k,
            retrieval_mode=mode,
            use_reranking=rerank,
            model_config=model_config,
            question_id=question_id if question_isolation else None,
        )
        retrieved_chunks = list(ans_res.retrieved_chunks or [])
        ctx_texts = [c.content for c in retrieved_chunks]
        retrieved_ids = [c.chunk_id for c in retrieved_chunks]
        eval_out = evaluator.evaluate_answer_against_evidence(
            question=question,
            answer=ans_res.answer,
            evidence_chunks=gold_passages,
            retrieved_chunks=ctx_texts,
            reference=ref_clean,
            retrieved_ids=retrieved_ids or None,
            relevant_ids=relevant_ids or None,
            strict=strict,
            is_rag_condition=True,
        )

    metrics = eval_out.get("metrics", {})
    details = eval_out.get("details", {})
    f_score = float(metrics.get("faithfulness", 0.0))
    b_flag = 1 if f_score >= f_threshold else 0

    gold_support = details.get("gold_evidence_factual_support")
    gold_b_flag = (1 if float(gold_support) >= f_threshold else 0) if gold_support is not None else None

    ctx_faith = details.get("retrieved_context_faithfulness")
    ctx_b_flag = (1 if float(ctx_faith) >= f_threshold else 0) if ctx_faith is not None else None
    ctx_applicable = bool(details.get("retrieved_context_applicable", key != "unaugmented_baseline"))

    claims = details.get("claims_analysis") or []
    if claims:
        unsupported_or_contradicted = sum(
            1
            for c in claims
            if str(c.get("status") or c.get("label") or "").lower()
            in ("unsupported", "contradicted", "contradiction")
        )
        unsupported_claim_rate = round(float(unsupported_or_contradicted / len(claims)), 4)
    else:
        unsupported_claim_rate = round(float(metrics.get("hallucination_rate", 1.0 - f_score)), 4)

    completeness = _compute_answer_completeness(ans_res.answer, ref_clean)
    est_cost_usd = _estimate_cost_usd(ans_res.backend, ans_res.model, ans_res.token_usage)

    rel_set = set(relevant_ids)
    hit_flag = 1.0 if (not rel_set or any(rid in rel_set for rid in retrieved_ids)) else 0.0
    mrr_val = 0.0
    for rank_idx, rid in enumerate(retrieved_ids, start=1):
        if rid in rel_set:
            mrr_val = round(1.0 / rank_idx, 4)
            break
    retrieval_quality = {
        "context_precision": round(float(metrics.get("context_precision", 0.0)), 4),
        "context_recall": round(float(metrics.get("context_recall", 0.0)), 4),
        "mrr": mrr_val if retrieved_ids else 0.0,
        "hit_rate": hit_flag if retrieved_ids else 0.0,
    }

    emb_meta = embedding_metadata or {}
    rr_meta = reranker_metadata or {}
    ev_meta = evaluator_metadata or evaluator.get_metadata()

    return {
        "condition": key,
        "condition_name": name,
        "answer": ans_res.answer,
        "latency_ms": ans_res.latency_ms,
        "token_usage": ans_res.token_usage,
        "estimated_cost_usd": est_cost_usd,
        "model": ans_res.model,
        "backend": ans_res.backend,
        "temperature": float(model_config.get("temperature", 0.0)),
        "max_tokens": int(model_config.get("max_tokens", 256)),
        "retrieval_parameters": {
            "top_k": top_k,
            "mode": mode,
            "use_reranking": rerank,
            "bm25_weight": bm25_w,
            "question_isolation": question_isolation,
        },
        "retrieval_quality": retrieval_quality,
        "unsupported_claim_rate": unsupported_claim_rate,
        "answer_completeness": completeness,
        "embedding_model": emb_meta.get("model_name"),
        "reranker_model": rr_meta.get("model_name") if rerank else None,
        "evaluation_model": ev_meta.get("nli_model_name"),
        "evaluation_version": ev_meta.get("evaluator_version"),
        "evaluation_thresholds": details.get("evaluation_thresholds", ev_meta.get("thresholds", {})),
        "fallback_status": {
            "llm_is_simulation": ans_res.backend.lower() in _SIMULATION_BACKENDS,
            "embedding_is_fallback": bool(emb_meta.get("is_fallback", False)),
            "reranker_is_fallback": bool(rr_meta.get("is_fallback", False)) if rerank else False,
            "evaluator_used_fallback": bool(details.get("used_heuristic_fallback", False)),
        },
        "errors": None,
        "retrieved_passage_ids": retrieved_ids,
        "retrieved_chunks": [
            {
                "chunk_id": c.chunk_id,
                "document_id": c.document_id,
                "question_id": getattr(c, "question_id", question_id),
                "provenance": getattr(c, "provenance", None) or "sourced",
                "filename": c.filename,
                "chunk_index": c.chunk_index,
                "content": c.content,
                "score": c.score,
                "rank": c.rank,
            }
            for c in retrieved_chunks
        ],
        "num_retrieved": len(retrieved_chunks),
        "metrics": metrics,
        "error_taxonomy": eval_out.get("error_taxonomy", {}),
        "details": details,
        "evidence_bases": {
            "gold_evidence_factual_support": details.get("gold_evidence_basis", details.get("evidence_basis")),
            "retrieved_context_faithfulness": details.get("retrieved_context_evidence_basis"),
            "retrieval_relevance": details.get("retrieval_evaluation_mode"),
            "answer_correctness": "reference_answer" if ref_clean else "unavailable",
        },
        "gold_evidence_factual_support": gold_support,
        "gold_evidence_faithful_binary": gold_b_flag,
        "retrieved_context_applicable": ctx_applicable,
        "retrieved_context_status": details.get("retrieved_context_status"),
        "retrieved_context_faithfulness": ctx_faith,
        "retrieved_context_faithful_binary": ctx_b_flag,
        "faithfulness": f_score,
        "faithful_binary": b_flag,
    }


def run_experiment_suite(
    ragtruth_path: Path,
    halueval_path: Path,
    output_dir: Path,
    backend: str = "groq",
    model: str = "llama3-8b-8192",
    max_items: Optional[int] = None,
    max_ragtruth: Optional[int] = None,
    max_halueval: Optional[int] = None,
    seed: int = 42,
    n_bootstraps: int = 2000,
    use_cache: bool = True,
    max_tokens: int = 256,
    strict: Optional[bool] = None,
    retrieval_scope: str = "shared_corpus",
    conditions: Optional[list[tuple[str, str, int, str, bool]]] = None,
) -> dict[str, Any]:
    """Execute the full closed-book vs RAG evaluation on real benchmark data."""
    settings = get_settings()
    f_threshold = float(settings.FAITHFULNESS_THRESHOLD)
    backend_norm = backend.lower().strip()
    is_sim_backend = backend_norm in _SIMULATION_BACKENDS
    effective_strict = (not is_sim_backend) if strict is None else bool(strict)
    scope_norm = retrieval_scope.lower().strip()
    if scope_norm not in ("isolated", "shared_corpus"):
        raise ValueError(f"Unsupported retrieval_scope '{retrieval_scope}'. Expected 'isolated' or 'shared_corpus'.")
    question_isolation = scope_norm == "isolated"
    active_conditions = conditions if conditions is not None else CONDITIONS

    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = "simulation_benchmark" if is_sim_backend else "real_benchmark"
    out_summary_file = output_dir / f"{prefix}_summary.json"
    raw_file = output_dir / f"{prefix}_raw.jsonl"

    experiment_config_hash = "uninitialized"
    controlled_settings: Dict[str, Any] = {
        "llm_backend": backend_norm,
        "llm_model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "strict_mode": effective_strict,
        "faithful_threshold": f_threshold,
        "retrieval_scope": scope_norm,
        "question_isolation": question_isolation,
    }
    processed_count = 0

    try:
        if effective_strict and is_sim_backend:
            raise LLMProviderError(
                "Simulation backend cannot be used when strict real-inference mode is active.",
                provider=backend_norm,
                model=model,
                error_status="simulation_disallowed",
            )

        cache_file = output_dir.parent / "cache" / "llm_cache.jsonl"
        cache = DiskCache(cache_file) if use_cache else None

        items, dataset_selection = sample_benchmark_items(
            ragtruth_path=ragtruth_path,
            halueval_path=halueval_path,
            max_items=max_items,
            max_ragtruth=max_ragtruth,
            max_halueval=max_halueval,
            seed=seed,
        )
        if not items:
            raise ValueError("No benchmark items loaded. Run prepare_real_benchmarks.py first.")

        for w_msg in dataset_selection["warnings"]:
            print(f"WARNING: {w_msg}")

        evaluated_benchmarks = dataset_selection["evaluated_benchmarks"]
        dataset_name = "+".join(evaluated_benchmarks) if evaluated_benchmarks else "None"
        evaluated_benchmark_files: list[str] = []
        if dataset_selection["selected_counts"]["RAGTruth"] > 0:
            evaluated_benchmark_files.append(to_repo_relative_path(ragtruth_path))
        if dataset_selection["selected_counts"]["HaluEval"] > 0:
            evaluated_benchmark_files.append(to_repo_relative_path(halueval_path))

        dataset_version = _sha256_json({
            "ragtruth_sha256": _file_sha256(ragtruth_path),
            "halueval_sha256": _file_sha256(halueval_path),
            "sampling": dataset_selection,
        })

        # Sampling controls generation cost. Do not shrink the shared search pool along with it.
        corpus = items if question_isolation else (
            _load_single_benchmark(ragtruth_path, "RAGTruth") +
            _load_single_benchmark(halueval_path, "HaluEval")
        )
        active_store = FAISSVectorStore.create_isolated()
        embedding_metadata = initialize_knowledge_base(corpus, strict=effective_strict, vector_store=active_store)
        indexed_passages = len(active_store.get_all_chunks())

        reranker = get_reranker(strict_mode=effective_strict)
        reranker_metadata = reranker.get_metadata(ensure_loaded=True, strict=effective_strict)

        evaluator = get_evaluator(strict_mode=effective_strict)
        evaluator_metadata = evaluator.get_metadata(ensure_loaded=True, strict=effective_strict)

        manager = get_embedding_manager(strict_mode=effective_strict)
        rag_pipeline = RAGPipeline(
            retriever=Retriever(vector_store=active_store, embedding_manager=manager, reranker=reranker),
            embedding_manager=manager,
        )
        model_config = {
            "backend": backend_norm,
            "model": model,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "strict_real_inference": effective_strict,
        }

        component_versions = get_component_versions()
        experiment_config = {
            "dataset_name": dataset_name,
            "dataset_version": dataset_version,
            "dataset_selection": dataset_selection,
            "total_questions": len(items),
            "strict_mode": effective_strict,
            "retrieval_scope": scope_norm,
            "question_isolation": question_isolation,
            "component_versions": component_versions,
            "llm": {
                "backend": backend_norm,
                "model": model,
                "temperature": 0.0,
                "max_tokens": max_tokens,
            },
            "embeddings": embedding_metadata,
            "reranker": reranker_metadata,
            "evaluator": evaluator_metadata,
            "faithful_threshold": f_threshold,
            "conditions": [
                {
                    "key": c[0],
                    "top_k": c[2],
                    "retrieval_mode": c[3],
                    "use_reranking": c[4],
                    "bm25_weight": settings.DEFAULT_BM25_WEIGHT if c[3] == "hybrid" else 0.0,
                    "question_isolation": question_isolation,
                }
                for c in active_conditions
            ],
        }
        experiment_config_hash = _sha256_json(experiment_config)

        controlled_settings = {
            "llm_provider": backend_norm,
            "llm_backend": backend_norm,
            "llm_model": model,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "strict_mode": effective_strict,
            "retrieval_scope": scope_norm,
            "question_isolation": question_isolation,
            "dataset_selection": dataset_selection,
            "embedding_model": embedding_metadata["model_name"],
            "embedding_implementation": embedding_metadata["implementation"],
            "embedding_version": embedding_metadata["version"],
            "embedding_is_fallback": embedding_metadata["is_fallback"],
            "reranker_model": reranker_metadata["model_name"],
            "reranker_implementation": reranker_metadata["implementation"],
            "reranker_version": reranker_metadata["version"],
            "reranker_is_fallback": reranker_metadata["is_fallback"],
            "evaluator_implementation": evaluator_metadata["evaluator_implementation"],
            "evaluator_version": evaluator_metadata["evaluator_version"],
            "nli_model_name": evaluator_metadata["nli_model_name"],
            "nli_model_version": evaluator_metadata["nli_model_version"],
            "nli_model_loaded": evaluator_metadata["nli_model_loaded"],
            "evaluation_thresholds": evaluator_metadata["thresholds"],
            "faithful_threshold": f_threshold,
            "component_versions": component_versions,
        }

        print("\n" + "=" * 75)
        print(
            f"{'SIMULATION' if is_sim_backend else 'REAL-MODEL'} RAG HALLUCINATION EVALUATION (N = {len(items)} questions: "
            f"RAGTruth={dataset_selection['selected_counts']['RAGTruth']}, "
            f"HaluEval={dataset_selection['selected_counts']['HaluEval']}, seed={seed})"
        )
        print(f"Backend: {backend_norm} | Model: {model} | Strict: {effective_strict} | Temp: 0.0 | MaxTokens: {max_tokens} | Scope: {scope_norm}")
        print(f"Embeddings: {embedding_metadata['model_name']} ({embedding_metadata['implementation']})")
        print(f"Reranker: {reranker_metadata['model_name']} ({reranker_metadata['implementation']})")
        print(f"Evaluator: {evaluator_metadata['evaluator_implementation']} (nli_loaded={evaluator_metadata['nli_model_loaded']})")
        print(f"ConfigHash: {experiment_config_hash[:16]}... | Caching: {cache_file.name if cache is not None else 'disabled'}")
        print("=" * 75 + "\n")

        condition_keys = [c[0] for c in active_conditions]
        condition_faithfulness: dict[str, list[float]] = {k: [] for k in condition_keys}
        condition_binary: dict[str, list[int]] = {k: [] for k in condition_keys}
        condition_gold_support: dict[str, list[float]] = {k: [] for k in condition_keys}
        condition_gold_qids: dict[str, list[str]] = {k: [] for k in condition_keys}
        condition_gold_binary: dict[str, list[int]] = {k: [] for k in condition_keys}
        condition_ctx_faithfulness: dict[str, list[float]] = {k: [] for k in condition_keys}
        condition_ctx_qids: dict[str, list[str]] = {k: [] for k in condition_keys}
        condition_empty_retrieval_count: dict[str, int] = {k: 0 for k in condition_keys}
        condition_ctx_unsupported_rate: dict[str, list[float]] = {k: [] for k in condition_keys}
        condition_abstention: dict[str, list[float]] = {k: [] for k in condition_keys}
        condition_appropriate_abstention: dict[str, list[float]] = {k: [] for k in condition_keys}
        condition_unnecessary_abstention: dict[str, list[float]] = {k: [] for k in condition_keys}
        condition_unsupported_claim_rate: dict[str, list[float]] = {k: [] for k in condition_keys}
        condition_answer_relevance: dict[str, list[float]] = {k: [] for k in condition_keys}
        condition_completeness: dict[str, list[float]] = {k: [] for k in condition_keys}
        condition_ctx_precision: dict[str, list[float]] = {k: [] for k in condition_keys}
        condition_ctx_recall: dict[str, list[float]] = {k: [] for k in condition_keys}
        condition_mrr: dict[str, list[float]] = {k: [] for k in condition_keys}
        condition_hit_rate: dict[str, list[float]] = {k: [] for k in condition_keys}
        condition_latency_ms: dict[str, list[float]] = {k: [] for k in condition_keys}
        condition_tokens: dict[str, list[int]] = {k: [] for k in condition_keys}
        condition_cost_usd: dict[str, list[float]] = {k: [] for k in condition_keys}
        question_ids: list[str] = []

        with open(raw_file, "w", encoding="utf-8") as raw_handle:
            for idx, it in enumerate(items):
                q_id = str(it.get("id") or f"q-{idx}")
                q_text = str(it.get("question", ""))
                ref_text = str(it.get("ground_truth_answer", "") or "")
                bench_name = str(it.get("benchmark", ""))
                dataset_split = str(it.get("split", "held_out_test"))
                gold_ctx = _flatten_passages(it.get("gold_context", []))
                question_ids.append(q_id)

                per_condition: dict[str, Any] = {}
                for condition in active_conditions:
                    key = condition[0]
                    cache_key = DiskCache.make_key(
                        question_id=q_id,
                        question=q_text,
                        benchmark=bench_name,
                        dataset_version=dataset_version,
                        dataset_split=dataset_split,
                        gold_context=gold_ctx,
                        reference=ref_text,
                        condition=condition,
                        backend=backend_norm,
                        model=model,
                        temperature=float(model_config["temperature"]),
                        max_tokens=max_tokens,
                        strict_mode=effective_strict,
                        embedding_metadata=embedding_metadata,
                        reranker_metadata=reranker_metadata,
                        evaluator_metadata=evaluator_metadata,
                        faithful_threshold=f_threshold,
                        component_versions=component_versions,
                        retrieval_scope=scope_norm,
                    )
                    cached = cache.get(cache_key) if cache is not None else None
                    if cached is not None:
                        result = dict(cached)
                        result["cached"] = True
                        result["cache_key"] = cache_key
                    else:
                        result = run_condition(
                            rag_pipeline=rag_pipeline,
                            evaluator=evaluator,
                            condition=condition,
                            question_id=q_id,
                            question=q_text,
                            reference=ref_text,
                            gold_context=gold_ctx,
                            model_config=model_config,
                            strict=effective_strict,
                            embedding_metadata=embedding_metadata,
                            reranker_metadata=reranker_metadata,
                            evaluator_metadata=evaluator_metadata,
                            faithful_threshold=f_threshold,
                            question_isolation=question_isolation,
                        )
                        result["cached"] = False
                        result["cache_key"] = cache_key
                        if cache is not None:
                            cache.set(cache_key, result)

                    f_score = float(result.get("faithfulness", 0.0))
                    b_flag = int(result.get("faithful_binary", 1 if f_score >= f_threshold else 0))
                    m_dict = result.get("metrics", {})
                    rq_dict = result.get("retrieval_quality", {})
                    condition_faithfulness[key].append(f_score)
                    condition_binary[key].append(b_flag)
                    g_val = result.get("gold_evidence_factual_support")
                    if g_val is not None:
                        condition_gold_support[key].append(float(g_val))
                        condition_gold_qids[key].append(q_id)
                        condition_gold_binary[key].append(
                            int(result.get("gold_evidence_faithful_binary", 1 if float(g_val) >= f_threshold else 0))
                        )
                    ctx_val = result.get("retrieved_context_faithfulness")
                    if ctx_val is not None:
                        condition_ctx_faithfulness[key].append(float(ctx_val))
                        condition_ctx_qids[key].append(q_id)
                        condition_ctx_unsupported_rate[key].append(
                            float(m_dict.get("retrieved_context_unsupported_claim_rate", 1.0 - float(ctx_val)))
                        )
                    if result.get("retrieved_context_status") == "empty_retrieval":
                        condition_empty_retrieval_count[key] += 1
                    condition_abstention[key].append(float(m_dict.get("abstention_rate", 0.0)))
                    condition_appropriate_abstention[key].append(float(m_dict.get("appropriate_abstention_rate", 0.0)))
                    condition_unnecessary_abstention[key].append(float(m_dict.get("unnecessary_abstention_rate", 0.0)))
                    condition_unsupported_claim_rate[key].append(float(result.get("unsupported_claim_rate", 1.0 - f_score)))
                    condition_answer_relevance[key].append(float(m_dict.get("answer_relevance", 0.0)))
                    if result.get("answer_completeness") is not None:
                        condition_completeness[key].append(float(result["answer_completeness"]))
                    condition_ctx_precision[key].append(float(rq_dict.get("context_precision", m_dict.get("context_precision", 0.0))))
                    condition_ctx_recall[key].append(float(rq_dict.get("context_recall", m_dict.get("context_recall", 0.0))))
                    condition_mrr[key].append(float(rq_dict.get("mrr", 0.0)))
                    condition_hit_rate[key].append(float(rq_dict.get("hit_rate", 0.0)))
                    condition_latency_ms[key].append(float(result.get("latency_ms", 0.0)))
                    tok_usage = result.get("token_usage") or {}
                    if tok_usage.get("total_tokens") is not None:
                        condition_tokens[key].append(int(tok_usage["total_tokens"]))
                    if result.get("estimated_cost_usd") is not None:
                        condition_cost_usd[key].append(float(result["estimated_cost_usd"]))
                    per_condition[key] = result

                raw_handle.write(
                    json.dumps(
                        {
                            "config_hash": experiment_config_hash,
                            "dataset_name": bench_name,
                            "dataset_version": dataset_version,
                            "dataset_split": dataset_split,
                            "question_id": q_id,
                            "question": q_text,
                            "reference": ref_text,
                            "gold_context": gold_ctx,
                            "benchmark": bench_name,
                            "task": it.get("task", ""),
                            "conditions": per_condition,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                raw_handle.flush()
                processed_count += 1
                if len(items) <= 25 or (idx + 1) % 25 == 0:
                    print(f"  Processed {idx + 1}/{len(items)} questions...")

        print(f"Logged {len(items)} raw evaluation trials to: {raw_file}")

        baseline_bin = condition_binary["unaugmented_baseline"]
        mcnemar_p_values: list[float] = []
        comparison_names: list[str] = []
        results_summary: list[dict[str, Any]] = []

        for key in condition_keys:
            f_scores = condition_faithfulness[key]
            b_scores = condition_binary[key]
            abs_scores = condition_abstention[key]
            app_abs_scores = condition_appropriate_abstention[key]
            unn_abs_scores = condition_unnecessary_abstention[key]

            boot_res = question_clustered_bootstrap(question_ids, f_scores, n_bootstraps=n_bootstraps)
            if key == "unaugmented_baseline":
                mcn_res = {
                    "p_value": 1.0,
                    "statistic": 0.0,
                    "significant_at_05": False,
                    "contingency_table": {},
                }
            else:
                mcn_res = mcnemar_test(baseline_bin, b_scores)
                mcnemar_p_values.append(mcn_res["p_value"])
                comparison_names.append(key)

            faith_mean = float(np.mean(f_scores)) if f_scores else 0.0
            halluc_rate = 1.0 - faith_mean

            gold_scores = condition_gold_support[key]
            gold_mean = float(np.mean(gold_scores)) if gold_scores else None
            gold_halluc = (1.0 - gold_mean) if gold_mean is not None else None
            gold_boot = (
                question_clustered_bootstrap(condition_gold_qids[key], gold_scores, n_bootstraps=n_bootstraps)
                if gold_scores
                else None
            )

            is_rag = key != "unaugmented_baseline"
            ctx_scores = condition_ctx_faithfulness[key]
            if is_rag and ctx_scores:
                ctx_boot = question_clustered_bootstrap(condition_ctx_qids[key], ctx_scores, n_bootstraps=n_bootstraps)
                ctx_mean = float(np.mean(ctx_scores))
                ctx_halluc = 1.0 - ctx_mean
                ctx_ci = [ctx_boot["ci_lower"], ctx_boot["ci_upper"]]
                ctx_formatted_ci = ctx_boot["formatted_percent_95ci"]
                ctx_unsup = round(float(np.mean(condition_ctx_unsupported_rate[key])), 4)
            else:
                ctx_mean = None
                ctx_halluc = None
                ctx_ci = None
                ctx_formatted_ci = "N/A (Closed-Book)" if not is_rag else "N/A"
                ctx_unsup = None

            abstention_rate = float(np.mean(abs_scores)) if abs_scores else 0.0
            appropriate_abstention_rate = float(np.mean(app_abs_scores)) if app_abs_scores else 0.0
            unnecessary_abstention_rate = float(np.mean(unn_abs_scores)) if unn_abs_scores else 0.0
            comp_vals = condition_completeness[key]
            tok_vals = condition_tokens[key]
            cost_vals = condition_cost_usd[key]
            lat_vals = condition_latency_ms[key]

            results_summary.append({
                "condition": key,
                "condition_name": next((c[1] for c in active_conditions if c[0] == key), key),
                "gold_evidence_factual_support_mean": round(gold_mean, 4) if gold_mean is not None else None,
                "gold_evidence_hallucination_rate": round(gold_halluc, 4) if gold_halluc is not None else None,
                "gold_evidence_bootstrap_95ci": [gold_boot["ci_lower"], gold_boot["ci_upper"]] if gold_boot else None,
                "gold_evidence_formatted_ci": gold_boot["formatted_percent_95ci"] if gold_boot else "N/A",
                "retrieved_context_applicable": is_rag,
                "retrieved_context_faithfulness_mean": round(ctx_mean, 4) if ctx_mean is not None else None,
                "retrieved_context_hallucination_rate": round(ctx_halluc, 4) if ctx_halluc is not None else None,
                "retrieved_context_unsupported_claim_rate": ctx_unsup,
                "retrieved_context_bootstrap_95ci": ctx_ci,
                "retrieved_context_formatted_ci": ctx_formatted_ci,
                "empty_retrieval_count": condition_empty_retrieval_count[key] if is_rag else 0,
                "faithfulness_mean": round(faith_mean, 4),
                "hallucination_rate": round(halluc_rate, 4),
                "unsupported_claim_rate": round(float(np.mean(condition_unsupported_claim_rate[key])), 4) if condition_unsupported_claim_rate[key] else 0.0,
                "answer_relevance_mean": round(float(np.mean(condition_answer_relevance[key])), 4) if condition_answer_relevance[key] else 0.0,
                "answer_completeness_mean": round(float(np.mean(comp_vals)), 4) if comp_vals else None,
                "context_precision_mean": round(float(np.mean(condition_ctx_precision[key])), 4) if condition_ctx_precision[key] else 0.0,
                "context_recall_mean": round(float(np.mean(condition_ctx_recall[key])), 4) if condition_ctx_recall[key] else 0.0,
                "mrr_mean": round(float(np.mean(condition_mrr[key])), 4) if condition_mrr[key] else 0.0,
                "hit_rate_mean": round(float(np.mean(condition_hit_rate[key])), 4) if condition_hit_rate[key] else 0.0,
                "avg_latency_ms": round(float(np.mean(lat_vals)), 2) if lat_vals else 0.0,
                "median_latency_ms": round(float(np.median(lat_vals)), 2) if lat_vals else 0.0,
                "total_tokens": int(sum(tok_vals)) if tok_vals else 0,
                "avg_tokens_per_query": round(float(np.mean(tok_vals)), 2) if tok_vals else 0.0,
                "estimated_cost_usd": round(float(sum(cost_vals)), 8) if cost_vals else None,
                "abstention_rate": round(abstention_rate, 4),
                "appropriate_abstention_rate": round(appropriate_abstention_rate, 4),
                "unnecessary_abstention_rate": round(unnecessary_abstention_rate, 4),
                "bootstrap_95ci": [boot_res["ci_lower"], boot_res["ci_upper"]],
                "formatted_ci": boot_res["formatted_percent_95ci"],
                "standard_error": boot_res["standard_error"],
                "n_questions": boot_res["n_questions"],
                "mcnemar_p_value": mcn_res.get("p_value", 1.0),
                "mcnemar_significant": mcn_res.get("significant_at_05", False),
                "mcnemar_contingency_table": mcn_res.get("contingency_table", {}),
            })

        adjusted_p = holm_bonferroni_correction(mcnemar_p_values)
        for adj, c_name in zip(adjusted_p, comparison_names):
            for item in results_summary:
                if item["condition"] == c_name:
                    item["holm_adjusted_p_value"] = adj["adjusted_p_value"]
                    item["holm_significant"] = adj["significant"]

        print("\n### Real-Model RAG Hallucination Benchmark: Empirical Findings\n")
        print(
            "| System Configuration | Gold Support (Mean) | Gold Support 95% CI | "
            "Retrieved-Context Faithfulness | Context 95% CI | Abstention Rate | McNemar p (Gold vs. Baseline) | Holm Adj. p |"
        )
        print("|---|---|---|---|---|---|---|---|")
        for r in results_summary:
            g_mean = r.get("gold_evidence_factual_support_mean")
            g_str = f"{g_mean * 100:.1f}%" if g_mean is not None else f"{r['faithfulness_mean'] * 100:.1f}%"
            g_ci = r.get("gold_evidence_formatted_ci") or r["formatted_ci"]
            c_mean = r.get("retrieved_context_faithfulness_mean")
            c_str = f"{c_mean * 100:.1f}%" if c_mean is not None else "N/A (Closed-Book)"
            c_ci = r.get("retrieved_context_formatted_ci") or "N/A (Closed-Book)"
            a_str = f"{r['abstention_rate'] * 100:.1f}%"
            if "holm_adjusted_p_value" in r:
                raw_p = f"{r['mcnemar_p_value']:.4f}"
                adj_p = (
                    f"**{r['holm_adjusted_p_value']:.4f}** (Sig)"
                    if r["holm_significant"]
                    else f"{r['holm_adjusted_p_value']:.4f}"
                )
            else:
                raw_p = "Ref"
                adj_p = "Ref"
            print(f"| {r['condition_name']} | {g_str} | {g_ci} | {c_str} | {c_ci} | {a_str} | {raw_p} | {adj_p} |")

        summary = {
            "status": "completed",
            "provenance": "offline_simulation" if is_sim_backend else "real_llm_experiment",
            "executed_at_utc": datetime.now(timezone.utc).isoformat(),
            "retrieval_scope": scope_norm,
            "prompt_version": rag_pipeline_mod.RAG_PROMPT_TEMPLATE_VERSION,
            "errors": [],
            "warnings": dataset_selection["warnings"],
            "fallback_status": {
                "llm_is_simulation": is_sim_backend,
                "embedding_is_fallback": bool(embedding_metadata.get("is_fallback", False)),
                "reranker_is_fallback": bool(reranker_metadata.get("is_fallback", False)),
                "evaluator_used_fallback": not bool(evaluator_metadata.get("nli_model_loaded", False)),
            },
            "config_hash": experiment_config_hash,
            "dataset_name": dataset_name,
            "evaluated_benchmarks": evaluated_benchmarks,
            "dataset_selection": dataset_selection,
            "dataset_version": dataset_version,
            "dataset_splits": sorted(list({str(it.get("split", "held_out_test")) for it in items})),
            "experiment_config": experiment_config,
            "benchmark_files": evaluated_benchmark_files,
            "configured_benchmark_files": [
                to_repo_relative_path(ragtruth_path),
                to_repo_relative_path(halueval_path),
            ],
            "indexed_passages": indexed_passages,
            "total_questions_evaluated": len(items),
            "controlled_settings": controlled_settings,
            "statistical_methods": {
                "resampling": f"Question-level clustered bootstrap (B={n_bootstraps} resamples)",
                "paired_hypothesis_test": "McNemar paired binary test vs. closed-book baseline",
                "fwer_control": "Holm-Bonferroni step-down correction",
            },
            "condition_results": results_summary,
        }
        with open(out_summary_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\nReproducible experiment report saved to: {out_summary_file}")
        return summary

    except Exception as exc:
        failure_summary = {
            "status": "failed",
            "error": str(exc),
            "error_type": type(exc).__name__,
            "errors": [{"error_type": type(exc).__name__, "message": str(exc)}],
            "config_hash": experiment_config_hash,
            "benchmark_files": [
                to_repo_relative_path(ragtruth_path),
                to_repo_relative_path(halueval_path),
            ],
            "completed_questions": processed_count,
            "controlled_settings": controlled_settings,
        }
        with open(out_summary_file, "w", encoding="utf-8") as f:
            json.dump(failure_summary, f, indent=2, ensure_ascii=False)
        print(f"\nEXPERIMENT FAILED ({type(exc).__name__}): {exc}")
        print(f"Failure summary recorded to: {out_summary_file}")
        raise


def _resolve_backend_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    if p.parts and p.parts[0] == backend_root.name:
        return (backend_root.parent / p).resolve()
    return (backend_root / p).resolve()


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run real-model closed-book vs RAG hallucination evaluation on sourced benchmarks."
    )
    parser.add_argument("--ragtruth", type=str, default="data/benchmarks/ragtruth_qa_real.json")
    parser.add_argument("--halueval", type=str, default="data/benchmarks/halueval_qa_real.json")
    parser.add_argument("--outdir", type=str, default="data/experiments")
    parser.add_argument(
        "--backend",
        type=str,
        required=True,
        choices=["groq", "openai", "ollama", "huggingface", "simulation"],
        help="Explicitly required LLM backend (simulation runs only when explicitly selected).",
    )
    parser.add_argument("--model", type=str, default="llama3-8b-8192", help="LLM model identifier")
    parser.add_argument("--max-items", type=int, default=None, help="Maximum total benchmark questions (balanced across datasets unless per-dataset limits are given)")
    parser.add_argument("--max-ragtruth", type=int, default=None, help="Maximum questions sampled from RAGTruth")
    parser.add_argument("--max-halueval", type=int, default=None, help="Maximum questions sampled from HaluEval")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed for dataset sampling")
    parser.add_argument("--n-bootstraps", type=int, default=2000)
    parser.add_argument("--max-tokens", type=int, default=256, help="Maximum generated tokens per response")
    parser.add_argument("--no-cache", action="store_true", help="Disable persistent disk cache")
    parser.add_argument(
        "--strict",
        dest="strict",
        action="store_true",
        default=None,
        help="Require strict real models for LLM, embeddings, reranker, and NLI evaluator.",
    )
    parser.add_argument(
        "--retrieval-scope",
        type=str,
        default="shared_corpus",
        choices=["isolated", "shared_corpus"],
        help="Whether RAG retrieval filters by question_id ('isolated') or searches the full corpus ('shared_corpus').",
    )
    parser.add_argument(
        "--allow-fallbacks",
        dest="strict",
        action="store_false",
        help="Allow simulation or fallback components when models/credentials are unavailable.",
    )
    args = parser.parse_args(argv)

    ragtruth_p = _resolve_backend_path(args.ragtruth)
    halueval_p = _resolve_backend_path(args.halueval)
    out_p = _resolve_backend_path(args.outdir)

    run_experiment_suite(
        ragtruth_path=ragtruth_p,
        halueval_path=halueval_p,
        output_dir=out_p,
        backend=args.backend,
        model=args.model,
        max_items=args.max_items,
        max_ragtruth=args.max_ragtruth,
        max_halueval=args.max_halueval,
        seed=args.seed,
        n_bootstraps=args.n_bootstraps,
        use_cache=not args.no_cache,
        max_tokens=args.max_tokens,
        strict=args.strict,
        retrieval_scope=args.retrieval_scope,
    )


if __name__ == "__main__":
    main()
