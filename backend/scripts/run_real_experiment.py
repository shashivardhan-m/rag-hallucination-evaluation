#!/usr/bin/env python3
"""Real-model RAG hallucination evaluation on publicly sourced RAGTruth + HaluEval benchmarks.

Conditions (temperature=0.0, deterministic, shared bge-base-en-v1.5 embeddings):
  1. Unaugmented Baseline (Closed-Book)           -> rag_pipeline.answer_standard
  2. Dense RAG         (K=1)                      -> answer_with_rag(top_k=1, mode=semantic)
  3. Dense RAG         (K=3)                      -> answer_with_rag(top_k=3, mode=semantic)
  4. Dense RAG         (K=5)                      -> answer_with_rag(top_k=5, mode=semantic)
  5. Hybrid RAG        (K=5)                      -> answer_with_rag(top_k=5, mode=hybrid)
  6. Hybrid RAG + XEnc (K=5)                      -> answer_with_rag(top_k=5, mode=hybrid,
                                                    use_reranking=True)

Outputs: real_benchmark_raw.jsonl + real_benchmark_summary.json
with bootstrap CIs, McNemar paired tests, Holm-Bonferroni FWER correction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

backend_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_root))

from app.core.embeddings import get_embedding_manager
from app.core.evaluator import get_evaluator
from app.core.rag_pipeline import get_rag_pipeline
from app.core.vector_store import get_vector_store
from app.utils.statistical_tests import (
    holm_bonferroni_correction,
    mcnemar_test,
    question_clustered_bootstrap,
)

EXPERIMENTS_DIR = backend_root / "data" / "experiments"
BENCHMARK_DIR = backend_root / "data" / "benchmarks"

FAITHFUL_THRESHOLD = 0.70

CONDITIONS: list[tuple[str, str, int, str, bool]] = [
    ("unaugmented_baseline", "Unaugmented Baseline (Closed-Book)", 0, "semantic", False),
    ("dense_rag_k1", "Dense RAG (K=1)", 1, "semantic", False),
    ("dense_rag_k3", "Dense RAG (K=3)", 3, "semantic", False),
    ("dense_rag_k5", "Dense RAG (K=5)", 5, "semantic", False),
    ("hybrid_rag_k5", "Hybrid RAG (Dense+BM25, K=5)", 5, "hybrid", False),
    ("hybrid_reranker_k5", "Hybrid RAG + Cross-Encoder (K=5)", 5, "hybrid", True),
]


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
        condition_key: str,
        backend: str,
        model: str,
        temperature: float,
        question: str,
    ) -> str:
        payload = json.dumps(
            {
                "question_id": question_id,
                "condition": condition_key,
                "backend": backend,
                "model": model,
                "temperature": float(temperature),
                "question": question,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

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


def load_benchmark_items(
    ragtruth_path: Path, halueval_path: Path, max_items: Optional[int] = None
) -> list[dict[str, Any]]:
    """Load benchmark items from the real-sourced JSON files."""
    items: list[dict[str, Any]] = []
    for path in (ragtruth_path, halueval_path):
        if not path.exists():
            print(f"WARNING: benchmark file not found: {path}")
            continue
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for it in data:
            items.append(it)
    if max_items is not None:
        items = items[:max_items]
    return items


def initialize_knowledge_base(items: list[dict[str, Any]]) -> None:
    """Index benchmark gold-context passages into the vector store with question_id metadata."""
    vector_store = get_vector_store()
    vector_store.clear()
    embedding_manager = get_embedding_manager()
    chunks: list[dict[str, Any]] = []
    for item_idx, it in enumerate(items):
        q_id = str(it.get("id") or f"q-{item_idx}")
        bench = str(it.get("benchmark", "benchmark")).lower()
        document_id = f"benchmark_{bench}_{q_id}"
        filename = f"{bench}_{q_id}.txt"
        passages = _flatten_passages(it.get("gold_context", []))
        for idx, passage in enumerate(passages):
            chunks.append({
                "id": f"{q_id}_gold_{idx}",
                "document_id": document_id,
                "question_id": q_id,
                "filename": filename,
                "chunk_index": idx,
                "content": passage,
                "is_gold": True,
                "target_question": it.get("question", ""),
            })
    if not chunks:
        print("WARNING: no context chunks to index; RAG conditions will retrieve nothing.")
        return
    texts = [c["content"] for c in chunks]
    embeddings = embedding_manager.get_embeddings(texts)
    vector_store.add_chunks(chunks, embeddings, document_id="benchmark_corpus")
    print(f"Indexed {len(chunks)} benchmark context passages into vector store.")


def run_condition(
    rag_pipeline: Any,
    evaluator: Any,
    condition: tuple[str, str, int, str, bool],
    question_id: str,
    question: str,
    reference: str,
    gold_context: Optional[List[str]],
    model_config: dict[str, Any],
) -> dict[str, Any]:
    """Run a single retrieval condition for one question."""
    key, name, top_k, mode, rerank = condition
    gold_passages = _flatten_passages(gold_context)
    ref_clean = reference if reference and reference.strip() else None

    if key == "unaugmented_baseline":
        ans_res = rag_pipeline.answer_standard(question, model_config=model_config)
        retrieved_chunks: list[Any] = []
        ctx_texts: list[str] = []
        eval_out = evaluator.evaluate_answer_against_evidence(
            question=question,
            answer=ans_res.answer,
            evidence_chunks=gold_passages,
            retrieved_chunks=[],
            reference=ref_clean,
        )
    else:
        ans_res = rag_pipeline.answer_with_rag(
            question=question,
            top_k=top_k,
            retrieval_mode=mode,
            use_reranking=rerank,
            model_config=model_config,
            question_id=question_id,
        )
        retrieved_chunks = list(ans_res.retrieved_chunks or [])
        ctx_texts = [c.content for c in retrieved_chunks]
        eval_out = evaluator.evaluate_answer_against_evidence(
            question=question,
            answer=ans_res.answer,
            evidence_chunks=gold_passages if gold_passages else ctx_texts,
            retrieved_chunks=ctx_texts,
            reference=ref_clean,
        )

    metrics = eval_out.get("metrics", {})
    f_score = float(metrics.get("faithfulness", 0.0))
    b_flag = 1 if f_score >= FAITHFUL_THRESHOLD else 0

    return {
        "condition": key,
        "condition_name": name,
        "answer": ans_res.answer,
        "latency_ms": ans_res.latency_ms,
        "model": ans_res.model,
        "backend": ans_res.backend,
        "retrieved_chunks": [
            {
                "chunk_id": c.chunk_id,
                "document_id": c.document_id,
                "question_id": getattr(c, "question_id", question_id),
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
        "details": eval_out.get("details", {}),
        "faithfulness": f_score,
        "faithful_binary": b_flag,
    }


def run_experiment_suite(
    ragtruth_path: Path,
    halueval_path: Path,
    output_dir: Path,
    backend: str = "simulation",
    model: str = "llama3-8b-8192",
    max_items: Optional[int] = None,
    n_bootstraps: int = 2000,
    use_cache: bool = True,
    max_tokens: int = 256,
) -> dict[str, Any]:
    """Execute the full closed-book vs RAG evaluation on real benchmark data."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_file = output_dir.parent / "cache" / "llm_cache.jsonl"
    cache = DiskCache(cache_file) if use_cache else None

    items = load_benchmark_items(ragtruth_path, halueval_path, max_items=max_items)
    if not items:
        raise ValueError("No benchmark items loaded. Run prepare_real_benchmarks.py first.")

    initialize_knowledge_base(items)

    print("\n" + "=" * 75)
    print(f"REAL-MODEL RAG HALLUCINATION EVALUATION (N = {len(items)} questions)")
    print(f"Backend: {backend} | Model: {model} | Temperature: 0.0 (deterministic)")
    print(f"Conditions: {[c[1] for c in CONDITIONS]}")
    print(f"Caching: {cache_file.name if cache is not None else 'disabled'}")
    print("=" * 75 + "\n")

    rag_pipeline = get_rag_pipeline()
    evaluator = get_evaluator()
    model_config = {"backend": backend, "model": model, "temperature": 0.0, "max_tokens": max_tokens}

    condition_keys = [c[0] for c in CONDITIONS]
    condition_faithfulness: dict[str, list[float]] = {k: [] for k in condition_keys}
    condition_binary: dict[str, list[int]] = {k: [] for k in condition_keys}
    question_ids: list[str] = []

    raw_file = output_dir / "real_benchmark_raw.jsonl"
    with open(raw_file, "w", encoding="utf-8") as raw_handle:
        for idx, it in enumerate(items):
            q_id = str(it.get("id") or f"q-{idx}")
            q_text = str(it.get("question", ""))
            ref_text = str(it.get("ground_truth_answer", "") or "")
            gold_ctx = _flatten_passages(it.get("gold_context", []))
            question_ids.append(q_id)

            per_condition: dict[str, Any] = {}
            for condition in CONDITIONS:
                key = condition[0]
                cache_key = DiskCache.make_key(
                    question_id=q_id,
                    condition_key=key,
                    backend=backend,
                    model=model,
                    temperature=float(model_config.get("temperature", 0.0)),
                    question=q_text,
                )
                cached = cache.get(cache_key) if cache is not None else None
                if cached is not None:
                    result = dict(cached)
                    result["cached"] = True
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
                    )
                    result["cached"] = False
                    if cache is not None:
                        cache.set(cache_key, result)

                f_score = float(result.get("faithfulness", 0.0))
                b_flag = int(result.get("faithful_binary", 1 if f_score >= FAITHFUL_THRESHOLD else 0))
                condition_faithfulness[key].append(f_score)
                condition_binary[key].append(b_flag)
                per_condition[key] = result

            raw_handle.write(
                json.dumps(
                    {
                        "question_id": q_id,
                        "question": q_text,
                        "reference": ref_text,
                        "gold_context": gold_ctx,
                        "benchmark": it.get("benchmark", ""),
                        "task": it.get("task", ""),
                        "conditions": per_condition,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if (idx + 1) % 25 == 0:
                print(f"  Processed {idx + 1}/{len(items)} questions...")

    print(f"Logged {len(items)} raw evaluation trials to: {raw_file}")

    # Statistical analysis
    baseline_bin = condition_binary["unaugmented_baseline"]
    mcnemar_p_values: list[float] = []
    comparison_names: list[str] = []
    results_summary: list[dict[str, Any]] = []

    for key in condition_keys:
        f_scores = condition_faithfulness[key]
        b_scores = condition_binary[key]
        boot_res = question_clustered_bootstrap(question_ids, f_scores, n_bootstraps=n_bootstraps)
        if key == "unaugmented_baseline":
            mcn_res = {
                "p_value": 1.0,
                "statistic": 0.0,
                "significant_at_05": False,
                "contingency_table": {},
            }
        else:
            mcn_res = mcnemar_test(b_scores, baseline_bin, b_scores)
            mcnemar_p_values.append(mcn_res["p_value"])
            comparison_names.append(key)

        faith_mean = float(np.mean(f_scores)) if f_scores else 0.0
        halluc_rate = 1.0 - faith_mean
        results_summary.append({
            "condition": key,
            "condition_name": next((c[1] for c in CONDITIONS if c[0] == key), key),
            "faithfulness_mean": round(faith_mean, 4),
            "hallucination_rate": round(halluc_rate, 4),
            "bootstrap_95ci": [boot_res["ci_lower"], boot_res["ci_upper"]],
            "formatted_ci": boot_res["formatted_percent_95ci"],
            "standard_error": boot_res["standard_error"],
            "n_questions": boot_res["n_questions"],
            "mcnemar_p_value": mcn_res.get("p_value", 1.0),
            "mcnemar_significant": mcn_res.get("significant_at_05", False),
            "mcnemar_contingency_table": mcn_res.get("contingency_table", {}),
        })

    # Holm-Bonferroni FWER adjustment
    adjusted_p = holm_bonferroni_correction(mcnemar_p_values)
    for adj, c_name in zip(adjusted_p, comparison_names):
        for item in results_summary:
            if item["condition"] == c_name:
                item["holm_adjusted_p_value"] = adj["adjusted_p_value"]
                item["holm_significant"] = adj["significant"]

    # Print academic table
    print("\n### Real-Model RAG Hallucination Benchmark: Empirical Findings\n")
    print(
        "| System Configuration | Faithfulness (Mean) | Clustered Bootstrap 95% CI | "
        "Hallucination Rate | McNemar p vs. Baseline | Holm Adj. p |"
    )
    print("|---|---|---|---|---|---|")
    for r in results_summary:
        f_str = f"{r['faithfulness_mean'] * 100:.1f}%"
        h_str = f"{r['hallucination_rate'] * 100:.1f}%"
        ci_str = r["formatted_ci"]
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
        print(f"| {r['condition_name']} | {f_str} | {ci_str} | {h_str} | {raw_p} | {adj_p} |")

    summary = {
        "benchmark_files": [str(ragtruth_path), str(halueval_path)],
        "total_questions_evaluated": len(items),
        "controlled_settings": {
            "llm_backend": backend,
            "llm_model": model,
            "temperature": 0.0,
            "embedding_model": "BAAI/bge-base-en-v1.5 (or deterministic fallback)",
            "faithful_threshold": FAITHFUL_THRESHOLD,
        },
        "statistical_methods": {
            "resampling": f"Question-level clustered bootstrap (B={n_bootstraps} resamples)",
            "paired_hypothesis_test": "McNemar paired binary test vs. closed-book baseline",
            "fwer_control": "Holm-Bonferroni step-down correction",
        },
        "condition_results": results_summary,
    }
    out_summary_file = output_dir / "real_benchmark_summary.json"
    with open(out_summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nReproducible experiment report saved to: {out_summary_file}")
    return summary


def _resolve_backend_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    if p.parts and p.parts[0] == backend_root.name:
        return (backend_root.parent / p).resolve()
    return (backend_root / p).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run real-model closed-book vs RAG hallucination evaluation on sourced benchmarks."
    )
    parser.add_argument("--ragtruth", type=str, default="data/benchmarks/ragtruth_qa_real.json")
    parser.add_argument("--halueval", type=str, default="data/benchmarks/halueval_qa_real.json")
    parser.add_argument("--outdir", type=str, default="data/experiments")
    parser.add_argument(
        "--backend",
        type=str,
        default="simulation",
        help="LLM backend: simulation, groq, openai, ollama, huggingface",
    )
    parser.add_argument("--model", type=str, default="llama3-8b-8192", help="LLM model identifier")
    parser.add_argument("--max-items", type=int, default=None, help="Maximum number of benchmark questions")
    parser.add_argument("--n-bootstraps", type=int, default=2000)
    parser.add_argument("--max-tokens", type=int, default=256, help="Maximum generated tokens per response")
    parser.add_argument("--no-cache", action="store_true", help="Disable persistent disk cache")
    args = parser.parse_args()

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
        n_bootstraps=args.n_bootstraps,
        use_cache=not args.no_cache,
        max_tokens=args.max_tokens,
    )


if __name__ == "__main__":
    main()
