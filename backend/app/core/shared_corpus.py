"""Deterministic shared-corpus retrieval benchmark across BM25, Dense, Hybrid, and Reranked Hybrid."""

from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np

from app.core.embeddings import EmbeddingManager, get_embedding_manager
from app.core.reranker import Reranker, get_reranker
from app.core.retriever import Retriever
from app.core.vector_store import FAISSVectorStore
from app.utils.metrics_utils import (
    compute_hit_rate,
    compute_mrr,
    compute_ndcg,
    safe_divide,
)
from app.utils.statistical_tests import (
    holm_bonferroni_correction,
    mcnemar_test,
    question_clustered_bootstrap,
)
from app.utils.text_utils import clean_text, to_repo_relative_path

SHARED_CORPUS_BENCHMARK_VERSION = "1.0.0"

RETRIEVAL_STRATEGIES: List[Tuple[str, str, str, bool]] = [
    ("bm25", "BM25 Sparse Retrieval", "bm25", False),
    ("dense", "Dense Retrieval (BGE)", "semantic", False),
    ("hybrid", "Hybrid Retrieval (Dense + BM25)", "hybrid", False),
    ("hybrid_rerank", "Hybrid + Cross-Encoder Reranking", "hybrid", True),
]


def _normalize_text(text: str) -> str:
    return " ".join(clean_text(text).lower().split())


def _sha256_str(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_json(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return _sha256_str(canonical)


def _flatten_passages(raw_context: Any) -> List[str]:
    if not raw_context:
        return []
    if isinstance(raw_context, str):
        cleaned = raw_context.strip()
        return [cleaned] if cleaned else []
    out: List[str] = []
    if isinstance(raw_context, list):
        for entry in raw_context:
            out.extend(_flatten_passages(entry))
    return out


@dataclass
class SharedCorpusBenchmark:
    """Deterministic shared-corpus retrieval dataset with provenance and leakage verification."""

    corpus_chunks: List[Dict[str, Any]]
    queries: List[Dict[str, Any]]
    metadata: Dict[str, Any]


def build_shared_corpus_benchmark(
    benchmark_items: Sequence[Dict[str, Any]],
    exclusion_items: Optional[Sequence[Dict[str, Any]]] = None,
    synthetic_distractors: Optional[Sequence[Dict[str, Any]]] = None,
    seed: int = 42,
    max_queries: Optional[int] = None,
) -> SharedCorpusBenchmark:
    """
    Build a deterministic shared-corpus retrieval benchmark without query-ID filtering.

    Every unique sourced passage is deduplicated across questions and indexed into one
    shared pool. Each query retrieves against the entire corpus (relevant passages +
    cross-question competing/irrelevant passages). Synthetic distractors, if supplied,
    are explicitly labeled `provenance='synthetic'` and kept separate from sourced passages.
    """
    excluded_ids = {str(x.get("id", "")) for x in (exclusion_items or []) if x.get("id")}
    excluded_qs = {_normalize_text(str(x.get("question", ""))) for x in (exclusion_items or []) if x.get("question")}
    excluded_passages: set[str] = set()
    for ex in exclusion_items or []:
        for p in _flatten_passages(ex.get("context") or ex.get("gold_context")):
            norm_p = _normalize_text(p)
            if norm_p:
                excluded_passages.add(norm_p)

    # Sort deterministically before shuffling/selecting
    ordered_items = sorted(benchmark_items, key=lambda x: str(x.get("id", "")))
    if max_queries is not None and max_queries < len(ordered_items):
        rng = random.Random(seed)
        shuffled = list(ordered_items)
        rng.shuffle(shuffled)
        # Keep deterministic balanced benchmark order if both RAGTruth & HaluEval exist
        selected_items = sorted(shuffled[:max_queries], key=lambda x: str(x.get("id", "")))
    else:
        selected_items = ordered_items

    # Verify zero overlap against exclusion items (calibration / judge validation sets)
    leaking_ids: List[str] = []
    leaking_qs: List[str] = []
    for it in selected_items:
        qid = str(it.get("id", ""))
        qnorm = _normalize_text(str(it.get("question", "")))
        if qid in excluded_ids:
            leaking_ids.append(qid)
        if qnorm in excluded_qs:
            leaking_qs.append(qid)
    if leaking_ids or leaking_qs:
        raise ValueError(
            f"Leakage detected between shared-corpus evaluation queries and validation/calibration sets: "
            f"ids={leaking_ids[:5]}, questions={leaking_qs[:5]}"
        )

    content_hash_to_chunk: Dict[str, Dict[str, Any]] = {}
    corpus_chunks: List[Dict[str, Any]] = []
    queries: List[Dict[str, Any]] = []
    seen_q_norms: set[str] = set()
    source_ids: List[str] = []
    skipped_duplicates = 0

    for idx, it in enumerate(selected_items):
        qid = str(it.get("id") or f"query-{idx}")
        q_text = str(it.get("question", "")).strip()
        q_norm = _normalize_text(q_text)
        if not q_text or not q_norm or q_norm in seen_q_norms:
            continue

        passages = _flatten_passages(it.get("gold_context", []))
        if not passages:
            continue

        bench_name = str(it.get("benchmark", "sourced")).strip()
        source_doc_id = f"doc_{bench_name.lower()}_{qid}"
        source_ids.append(source_doc_id)
        seen_q_norms.add(q_norm)

        rel_ids: List[str] = []
        for p_idx, passage in enumerate(passages):
            norm_p = _normalize_text(passage)
            if not norm_p or norm_p in excluded_passages:
                continue
            p_hash = _sha256_str(norm_p)
            if p_hash in content_hash_to_chunk:
                skipped_duplicates += 1
                existing_cid = content_hash_to_chunk[p_hash]["id"]
                if existing_cid not in rel_ids:
                    rel_ids.append(existing_cid)
                continue

            chunk_id = f"sc_{p_hash[:12]}"
            chunk_rec = {
                "id": chunk_id,
                "chunk_id": chunk_id,
                "document_id": source_doc_id,
                "source_id": qid,
                "benchmark": bench_name,
                "provenance": "sourced",
                "filename": f"{bench_name.lower()}_{qid}.txt",
                "chunk_index": p_idx,
                "content": passage,
                "content_sha256": p_hash,
            }
            content_hash_to_chunk[p_hash] = chunk_rec
            corpus_chunks.append(chunk_rec)
            rel_ids.append(chunk_id)

        if rel_ids:
            queries.append({
                "question_id": qid,
                "question": q_text,
                "benchmark": bench_name,
                "split": str(it.get("split", "held_out_test")),
                "source_document_id": source_doc_id,
                "relevant_ids": rel_ids,
                "relevant_count": len(rel_ids),
            })

    # Optional explicitly labeled synthetic distractors (kept separate from sourced provenance)
    synthetic_count = 0
    for s_idx, syn in enumerate(synthetic_distractors or []):
        syn_text = str(syn.get("content", "")).strip()
        if not syn_text:
            continue
        norm_s = _normalize_text(syn_text)
        p_hash = _sha256_str(norm_s)
        if p_hash in content_hash_to_chunk:
            continue
        chunk_id = f"syn_{p_hash[:12]}"
        chunk_rec = {
            "id": chunk_id,
            "chunk_id": chunk_id,
            "document_id": str(syn.get("document_id") or f"synthetic_distractor_{s_idx}"),
            "source_id": str(syn.get("source_id") or f"synthetic-{s_idx}"),
            "benchmark": "synthetic_distractor",
            "provenance": "synthetic",
            "filename": f"synthetic_{s_idx}.txt",
            "chunk_index": 0,
            "content": syn_text,
            "content_sha256": p_hash,
        }
        content_hash_to_chunk[p_hash] = chunk_rec
        corpus_chunks.append(chunk_rec)
        synthetic_count += 1

    # Deterministic corpus shuffle so index order never encodes query groupings
    corpus_rng = random.Random(seed)
    corpus_chunks_shuffled = list(corpus_chunks)
    corpus_rng.shuffle(corpus_chunks_shuffled)

    sourced_count = sum(1 for c in corpus_chunks_shuffled if c["provenance"] == "sourced")
    benchmark_digest = _sha256_json({
        "version": SHARED_CORPUS_BENCHMARK_VERSION,
        "seed": seed,
        "chunk_ids": [c["id"] for c in corpus_chunks_shuffled],
        "query_ids": [q["question_id"] for q in queries],
    })

    metadata = {
        "benchmark_version": SHARED_CORPUS_BENCHMARK_VERSION,
        "benchmark_digest": benchmark_digest,
        "seed": seed,
        "query_id_filtering": False,
        "corpus_size": len(set(source_ids)),
        "chunk_count": len(corpus_chunks_shuffled),
        "query_count": len(queries),
        "duplicate_passages_deduplicated": skipped_duplicates,
        "source_ids_count": len(set(source_ids)),
        "source_ids_sample": sorted(set(source_ids))[:10],
        "provenance_breakdown": {
            "sourced_chunks": sourced_count,
            "synthetic_chunks": synthetic_count,
        },
        "benchmarks_represented": sorted({q["benchmark"] for q in queries}),
        "leakage_verification": {
            "excluded_reference_count": len(excluded_ids),
            "overlapping_ids": 0,
            "overlapping_questions": 0,
            "is_disjoint": True,
        },
    }
    return SharedCorpusBenchmark(
        corpus_chunks=corpus_chunks_shuffled,
        queries=queries,
        metadata=metadata,
    )


def evaluate_shared_corpus_retrieval(
    corpus_benchmark: SharedCorpusBenchmark,
    k_values: Sequence[int] = (1, 3, 5),
    strict: bool = True,
    n_bootstraps: int = 1000,
    seed: int = 42,
    raw_output_path: Optional[Path] = None,
    summary_output_path: Optional[Path] = None,
    embedding_manager: Optional[EmbeddingManager] = None,
    reranker: Optional[Reranker] = None,
) -> Dict[str, Any]:
    """
    Evaluate BM25, Dense, Hybrid, and Hybrid+CrossEncoder retrieval on the shared corpus
    without question_id filtering, reporting Recall@K, Precision@K, MRR@K, nDCG@K, HitRate@K.
    """
    k_sorted = sorted({int(k) for k in k_values if int(k) > 0})
    if not k_sorted:
        raise ValueError("k_values must contain at least one positive integer")
    max_k = max(k_sorted)

    em = embedding_manager or get_embedding_manager(strict_mode=strict)
    emb_meta = em.get_metadata(ensure_loaded=True, strict=strict)
    rr = reranker or get_reranker(strict_mode=strict)
    rr_meta = rr.get_metadata(ensure_loaded=True, strict=strict)

    vector_store = FAISSVectorStore.create_isolated()
    texts = [c["content"] for c in corpus_benchmark.corpus_chunks]
    embeddings = em.get_embeddings(texts, strict=strict)
    vector_store.add_chunks(
        corpus_benchmark.corpus_chunks,
        embeddings,
        document_id="shared_corpus",
    )
    retriever = Retriever(vector_store=vector_store, embedding_manager=em, reranker=rr)

    chunk_prov_map = {c["id"]: c["provenance"] for c in corpus_benchmark.corpus_chunks}
    raw_rows: List[Dict[str, Any]] = []
    # Collect per-(strategy, k) metric series across all queries
    series: Dict[Tuple[str, int], Dict[str, List[float]]] = {
        (strat_key, k): {
            "recall": [],
            "precision": [],
            "mrr": [],
            "ndcg": [],
            "hit_rate": [],
            "latency_ms": [],
        }
        for strat_key, _, _, _ in RETRIEVAL_STRATEGIES
        for k in k_sorted
    }
    q_ids_for_boot = [q["question_id"] for q in corpus_benchmark.queries]

    for q_rec in corpus_benchmark.queries:
        qid = q_rec["question_id"]
        q_text = q_rec["question"]
        rel_ids = list(q_rec["relevant_ids"])
        rel_set = set(rel_ids)
        total_rel = len(rel_set)

        q_row: Dict[str, Any] = {
            "question_id": qid,
            "question": q_text,
            "benchmark": q_rec["benchmark"],
            "relevant_ids": rel_ids,
            "strategies": {},
        }

        for strat_key, strat_name, mode, use_rerank in RETRIEVAL_STRATEGIES:
            strat_by_k: Dict[str, Any] = {}
            if not use_rerank:
                # Non-reranked retrievers are prefix-consistent, so fetch once at max_k
                t0 = time.perf_counter()
                retrieved = retriever.retrieve(
                    query=q_text,
                    top_k=max_k,
                    mode=mode,
                    use_reranking=False,
                    document_id=None,
                    question_id=None,
                )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                ret_ids = [c.chunk_id for c in retrieved]
                rels = [1 if cid in rel_set else 0 for cid in ret_ids]
                for k in k_sorted:
                    rels_k = rels[:k]
                    rec_k = safe_divide(sum(rels_k), total_rel)
                    prec_k = safe_divide(sum(rels_k), k)
                    mrr_k = compute_mrr(rels_k, k=k)
                    ndcg_k = compute_ndcg(rels_k, k=k, total_relevant=total_rel)
                    hit_k = compute_hit_rate(rels_k, k=k)
                    metrics_k = {
                        "recall": round(rec_k, 4),
                        "precision": round(prec_k, 4),
                        "mrr": round(mrr_k, 4),
                        "ndcg": round(ndcg_k, 4),
                        "hit_rate": round(hit_k, 4),
                        "latency_ms": latency_ms,
                    }
                    strat_by_k[str(k)] = {
                        "retrieved_ids": ret_ids[:k],
                        "retrieved_provenance": [chunk_prov_map.get(cid, "unknown") for cid in ret_ids[:k]],
                        "metrics": metrics_k,
                    }
                    for mk, mv in metrics_k.items():
                        series[(strat_key, k)][mk].append(mv)
            else:
                # Reranked hybrid uses fetch_k = 3 * k per target k
                for k in k_sorted:
                    t0 = time.perf_counter()
                    retrieved = retriever.retrieve(
                        query=q_text,
                        top_k=k,
                        mode=mode,
                        use_reranking=True,
                        document_id=None,
                        question_id=None,
                    )
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                    ret_ids = [c.chunk_id for c in retrieved]
                    rels_k = [1 if cid in rel_set else 0 for cid in ret_ids]
                    rec_k = safe_divide(sum(rels_k), total_rel)
                    prec_k = safe_divide(sum(rels_k), k)
                    mrr_k = compute_mrr(rels_k, k=k)
                    ndcg_k = compute_ndcg(rels_k, k=k, total_relevant=total_rel)
                    hit_k = compute_hit_rate(rels_k, k=k)
                    metrics_k = {
                        "recall": round(rec_k, 4),
                        "precision": round(prec_k, 4),
                        "mrr": round(mrr_k, 4),
                        "ndcg": round(ndcg_k, 4),
                        "hit_rate": round(hit_k, 4),
                        "latency_ms": latency_ms,
                    }
                    strat_by_k[str(k)] = {
                        "retrieved_ids": ret_ids,
                        "metrics": metrics_k,
                    }
                    for mk, mv in metrics_k.items():
                        series[(strat_key, k)][mk].append(mv)

            q_row["strategies"][strat_key] = strat_by_k
        raw_rows.append(q_row)

    strategy_summaries: List[Dict[str, Any]] = []
    for k in k_sorted:
        dense_hits = [int(h >= 1.0) for h in series[("dense", k)]["hit_rate"]]
        p_vals_vs_dense: List[float] = []
        comp_keys: List[str] = []
        per_k_entries: List[Dict[str, Any]] = []

        for strat_key, strat_name, mode, use_rerank in RETRIEVAL_STRATEGIES:
            s_data = series[(strat_key, k)]
            hit_bin = [int(h >= 1.0) for h in s_data["hit_rate"]]
            rec_boot = question_clustered_bootstrap(q_ids_for_boot, s_data["recall"], n_bootstraps=n_bootstraps, seed=seed)
            ndcg_boot = question_clustered_bootstrap(q_ids_for_boot, s_data["ndcg"], n_bootstraps=n_bootstraps, seed=seed)
            if strat_key != "dense":
                mcn = mcnemar_test(dense_hits, hit_bin)
                p_vals_vs_dense.append(mcn["p_value"])
                comp_keys.append(strat_key)
            else:
                mcn = {"p_value": 1.0, "significant_at_05": False}

            per_k_entries.append({
                "strategy": strat_key,
                "strategy_name": strat_name,
                "k": k,
                "query_count": len(q_ids_for_boot),
                "recall_at_k": round(float(np.mean(s_data["recall"])), 4),
                "recall_95ci": [rec_boot["ci_lower"], rec_boot["ci_upper"]],
                "precision_at_k": round(float(np.mean(s_data["precision"])), 4),
                "mrr_at_k": round(float(np.mean(s_data["mrr"])), 4),
                "ndcg_at_k": round(float(np.mean(s_data["ndcg"])), 4),
                "ndcg_95ci": [ndcg_boot["ci_lower"], ndcg_boot["ci_upper"]],
                "hit_rate_at_k": round(float(np.mean(s_data["hit_rate"])), 4),
                "avg_latency_ms": round(float(np.mean(s_data["latency_ms"])), 2),
                "mcnemar_hit_p_vs_dense": mcn["p_value"],
            })

        holm_adj = holm_bonferroni_correction(p_vals_vs_dense)
        for comp_idx, strat_key in enumerate(comp_keys):
            for entry in per_k_entries:
                if entry["strategy"] == strat_key:
                    entry["holm_adjusted_hit_p_vs_dense"] = holm_adj[comp_idx]["adjusted_p_value"]
                    entry["holm_significant_vs_dense"] = holm_adj[comp_idx]["significant"]
        strategy_summaries.extend(per_k_entries)

    summary = {
        "evaluation_type": "shared_corpus_retrieval",
        "is_simulation": False,
        "strict_mode": strict,
        "corpus_metadata": corpus_benchmark.metadata,
        "embedding_metadata": emb_meta,
        "reranker_metadata": rr_meta,
        "k_values": k_sorted,
        "results": strategy_summaries,
    }

    if raw_output_path is not None:
        raw_output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(raw_output_path, "w", encoding="utf-8") as f:
            for row in raw_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary["raw_output_file"] = to_repo_relative_path(raw_output_path)

    if summary_output_path is not None:
        summary_output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_output_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary
