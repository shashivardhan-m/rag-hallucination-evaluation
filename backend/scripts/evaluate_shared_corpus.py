#!/usr/bin/env python3
"""Run deterministic shared-corpus retrieval evaluation across BM25, Dense, Hybrid, and Hybrid+Reranker."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

backend_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_root))

from app.core.shared_corpus import (
    build_shared_corpus_benchmark,
    evaluate_shared_corpus_retrieval,
)

BENCHMARK_DIR = backend_root / "data" / "benchmarks"
EXPERIMENTS_DIR = backend_root / "data" / "experiments"


def _load_json(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval strategies over a shared multi-question corpus.")
    parser.add_argument("--ragtruth", type=str, default=str(BENCHMARK_DIR / "ragtruth_qa_real.json"))
    parser.add_argument("--halueval", type=str, default=str(BENCHMARK_DIR / "halueval_qa_real.json"))
    parser.add_argument("--distractors", type=Path, default=BENCHMARK_DIR / "halueval_distractors.json")
    parser.add_argument("--bm25-only", action="store_true", help="Run just the sparse baseline without loading neural models.")
    parser.add_argument("--original-pool", action="store_true", help="Exclude extra HaluEval passages.")
    parser.add_argument("--outdir", type=str, default=str(EXPERIMENTS_DIR))
    parser.add_argument("--k-values", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-bootstraps", type=int, default=1000)
    parser.add_argument("--non-strict", action="store_true", help="Allow fallback embeddings/reranker (default strict).")
    args = parser.parse_args(argv)

    rt_items = _load_json(Path(args.ragtruth))
    he_items = _load_json(Path(args.halueval))
    all_items = rt_items + he_items

    exclusion_items: List[Dict[str, Any]] = []
    for val_name in (
        "ragtruth_calibration_real.json",
        "ragtruth_judge_validation_real.json",
        "ragtruth_judge_fresh.json",
        "judge_validation_100.json",
    ):
        exclusion_items.extend(_load_json(BENCHMARK_DIR / val_name))

    corpus_bench = build_shared_corpus_benchmark(
        benchmark_items=all_items,
        sourced_distractors=[] if args.original_pool else json.loads(args.distractors.read_text(encoding="utf8")),
        exclusion_items=exclusion_items,
        seed=args.seed,
        max_queries=args.max_queries,
    )
    out_dir = Path(args.outdir)
    prefix = "shared_corpus_bm25" if args.bm25_only else "shared_corpus_retrieval"
    summary = evaluate_shared_corpus_retrieval(
        bm25_only=args.bm25_only,
        corpus_benchmark=corpus_bench,
        k_values=args.k_values,
        strict=not args.non_strict,
        n_bootstraps=args.n_bootstraps,
        seed=args.seed,
        raw_output_path=out_dir / f"{prefix}_raw.jsonl",
        summary_output_path=out_dir / f"{prefix}_results.json",
    )

    meta = summary["corpus_metadata"]
    print("\n" + "=" * 78)
    print(f"SHARED-CORPUS RETRIEVAL EVALUATION (query_id_filtering={meta['query_id_filtering']})")
    print(
        f"Queries: {meta['query_count']} | Corpus Docs: {meta['corpus_size']} | "
        f"Chunks: {meta['chunk_count']} | Provenance: {meta['provenance_breakdown']}"
    )
    print("=" * 78)
    print("\n| K | Strategy | Recall@K | Precision@K | MRR@K | nDCG@K | HitRate@K | Latency (ms) |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|")
    for r in summary["results"]:
        print(
            f"| {r['k']} | {r['strategy_name']} | {r['recall_at_k']:.4f} | "
            f"{r['precision_at_k']:.4f} | {r['mrr_at_k']:.4f} | {r['ndcg_at_k']:.4f} | "
            f"{r['hit_rate_at_k']:.4f} | {r['avg_latency_ms']:.2f} |"
        )
    print(f"\nSaved summary -> {out_dir / (prefix + '_results.json')}")


if __name__ == "__main__":
    main()
