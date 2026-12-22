"""Convert real, publicly sourced RAGTruth and HaluEval benchmarks into the
project's standardized BenchmarkItem format with strict validation/test separation.

SOURCES (publicly available, no authentication required):
- RAGTruth-processed (test split): https://huggingface.co/datasets/wandb/RAGTruth-processed
    File: data/test-00000-of-00001.parquet
    Columns: id, query, context, output, task_type, quality, model, temperature,
    hallucination_labels, hallucination_labels_processed, input_str
    The ``hallucination_labels_processed`` dict contains expert human annotations
    with keys ``evident_conflict`` and ``baseless_info`` (>0 => human-labelled
    hallucination). These independently human-labelled records are used solely for
    judge calibration/validation and are strictly disjoint from the held-out test set.
- HaluEval QA: https://github.com/RUCAIBox/HaluEval (data/qa_data.json)
    JSONL records with fields: knowledge (context), question, right_answer,
    hallucinated_answer.

Outputs (written to backend/data/benchmarks/):
- ragtruth_qa_real.json               : Held-out BenchmarkItem records for main experiment
- halueval_qa_real.json               : Held-out BenchmarkItem records for main experiment
- ragtruth_judge_validation_real.json : Disjoint human-labelled records for NLI-judge validation
- sources.json                        : Dataset provenance, seeds, filtering, split counts, and class balance
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

BENCH_DIR = Path(__file__).resolve().parent.parent / "data" / "benchmarks"
RAGTRUTH_PARQUET = BENCH_DIR / "ragtruth_processed_test.parquet"
HALUEVAL_JSONL = BENCH_DIR / "halueval_qa_data.json"
DEFAULT_SEED = 42


def _file_sha256(path: Path) -> str:
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _split_context(context: str) -> list[str]:
    """Split context into gold passages on paragraph boundaries."""
    if not context or not context.strip():
        return []
    parts = context.strip().split("\n\n")
    parts = [p for p in parts if not p.startswith("## Corpus Protocol")]
    return parts if parts else [context.strip()]


def _normalize_question(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _row_human_label(row: Dict[str, Any]) -> int:
    """Return 0 when RAGTruth experts marked evident_conflict or baseless_info, else 1."""
    hl = row.get("hallucination_labels_processed")
    hl_dict = hl if isinstance(hl, dict) else {}
    has_hall = (hl_dict.get("evident_conflict", 0) or 0) > 0 or (hl_dict.get("baseless_info", 0) or 0) > 0
    return 0 if has_hall else 1


def _build_balanced_judge_record(
    candidates: List[Dict[str, Any]],
    split_name: str,
    n_faithful: int,
    n_hallucinated: int,
) -> tuple[dict[str, Any], int]:
    """Select one model output from a query group balancing faithful vs. hallucinated labels."""
    desired_label = 0 if n_hallucinated <= n_faithful else 1
    matching = [c for c in candidates if _row_human_label(c) == desired_label]
    row = matching[0] if matching else candidates[0]
    human_label = _row_human_label(row)
    htype = "none" if human_label == 1 else "baseless_info_or_evident_conflict"
    rec = {
        "id": f"ragtruth-qa-{row['id']}",
        "split": split_name,
        "domain": None,
        "question": str(row["query"]),
        "context": str(row["context"]),
        "answer": str(row["output"]),
        "human_ground_truth": int(human_label),
        "hallucination_type": htype,
        "annotation_notes": (
            f"RAGTruth expert annotation (evident_conflict / baseless_info) assigned to '{split_name}'. "
            "Independent human labels, strictly held out from held_out_test."
        ),
    }
    return rec, human_label


def load_ragtruth_three_way_splits(
    cal_size: int = 25,
    val_size: int = 25,
    test_size: int = 100,
    seed: int = DEFAULT_SEED,
) -> Tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Partition RAGTruth QA unique question groups into three strictly disjoint splits:
    (held_out_test_items, calibration_items, independent_validation_items).
    """
    df = pd.read_parquet(RAGTRUTH_PARQUET)
    df = df[(df["task_type"] == "QA") & (df["quality"] == "good")].copy()
    df = df.sort_values(by=["id"], kind="mergesort")

    groups: Dict[str, List[Dict[str, Any]]] = {}
    for _, r in df.iterrows():
        q_norm = _normalize_question(str(r["query"]))
        groups.setdefault(q_norm, []).append(r.to_dict())

    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    cal_items: list[dict[str, Any]] = []
    val_items: list[dict[str, Any]] = []
    test_items: list[dict[str, Any]] = []
    n_cal_f = n_cal_h = 0
    n_val_f = n_val_h = 0

    for q_key in group_keys:
        candidates = sorted(groups[q_key], key=lambda x: str(x["id"]))
        if len(cal_items) < cal_size:
            rec, lbl = _build_balanced_judge_record(candidates, "calibration", n_cal_f, n_cal_h)
            if lbl == 0:
                n_cal_h += 1
            else:
                n_cal_f += 1
            cal_items.append(rec)
        elif len(val_items) < val_size:
            rec, lbl = _build_balanced_judge_record(candidates, "judge_validation", n_val_f, n_val_h)
            if lbl == 0:
                n_val_h += 1
            else:
                n_val_f += 1
            val_items.append(rec)
        elif len(test_items) < test_size:
            row = candidates[0]
            ctx = str(row["context"])
            test_items.append({
                "id": f"ragtruth-qa-{row['id']}",
                "split": "held_out_test",
                "benchmark": "RAGTruth",
                "question": str(row["query"]),
                "gold_context": _split_context(ctx),
                "ground_truth_answer": "",
                "distractor_context": [],
                "irrelevant_context": [],
                "domain": None,
                "task": "question_answering",
                "hallucination_types": [],
                "_source_model": str(row["model"]),
                "_source_temperature": float(row["temperature"]),
                "_source_output": str(row["output"]),
                "_source_hallucination_labels": str(row["hallucination_labels"]),
            })
        else:
            break

    splits = [
        ("calibration", cal_items),
        ("judge_validation", val_items),
        ("held_out_test", test_items),
    ]
    for i in range(len(splits)):
        name_a, items_a = splits[i]
        ids_a = {x["id"] for x in items_a}
        qs_a = {_normalize_question(x["question"]) for x in items_a}
        for j in range(i + 1, len(splits)):
            name_b, items_b = splits[j]
            ids_b = {x["id"] for x in items_b}
            qs_b = {_normalize_question(x["question"]) for x in items_b}
            if ids_a & ids_b or qs_a & qs_b:
                raise AssertionError(f"Data leakage detected between RAGTruth {name_a} and {name_b} splits.")

    return test_items, cal_items, val_items


def load_ragtruth_qa(
    val_size: int = 50,
    test_size: int = 100,
    seed: int = DEFAULT_SEED,
    max_items: Optional[int] = None,
) -> Tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Backward-compatible 2-split helper returning (held_out_test_items, judge_validation_items).
    """
    if max_items is not None:
        val_size = max_items
        test_size = max_items
    test_items, _, val_items = load_ragtruth_three_way_splits(
        cal_size=0,
        val_size=val_size,
        test_size=test_size,
        seed=seed,
    )
    return test_items, val_items


def load_halueval_qa(
    max_items: Optional[int] = None,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Load HaluEval QA records as BenchmarkItems with reproducible seeded sampling."""
    records: list[dict[str, Any]] = []
    with open(HALUEVAL_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for r in records:
        knowledge = str(r["knowledge"])
        hash_input = knowledge + str(r["question"])
        hash_id = hashlib.sha256(hash_input.encode("utf-8")).hexdigest()[:8]
        item_id = f"halueval-qa-{hash_id}"
        if item_id in seen_ids:
            continue
        seen_ids.add(item_id)
        gold_context = _split_context(knowledge)
        items.append({
            "id": item_id,
            "split": "held_out_test",
            "benchmark": "HaluEval",
            "question": str(r["question"]),
            "gold_context": gold_context,
            "ground_truth_answer": str(r.get("right_answer", "")),
            "distractor_context": [],
            "irrelevant_context": [],
            "domain": None,
            "task": "question_answering",
            "hallucination_types": [],
            "_source_hallucinated_answer": str(r.get("hallucinated_answer", "")),
        })

    items.sort(key=lambda x: x["id"])
    rng = random.Random(seed)
    rng.shuffle(items)
    if max_items is not None:
        items = items[:max_items]
    return items


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare disjoint real-benchmark calibration, independent validation, and held-out test splits."
    )
    parser.add_argument("--cal-size", type=int, default=25)
    parser.add_argument("--val-size", type=int, default=25)
    parser.add_argument("--test-size", type=int, default=100)
    parser.add_argument("--halueval-size", type=int, default=150)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    rag_items, rag_cal, rag_judge = load_ragtruth_three_way_splits(
        cal_size=args.cal_size,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
    )
    if (len(rag_items), len(rag_cal), len(rag_judge)) != (args.test_size, args.cal_size, args.val_size):
        raise ValueError("Not enough unique QA groups for requested split sizes. Use prepare_extension.py for fresh validation.")
    rag_path = BENCH_DIR / "ragtruth_qa_real.json"
    with open(rag_path, "w", encoding="utf-8") as f:
        json.dump(rag_items, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(rag_items)} held-out RAGTruth QA test items -> {rag_path}")

    cal_path = BENCH_DIR / "ragtruth_calibration_real.json"
    with open(cal_path, "w", encoding="utf-8") as f:
        json.dump(rag_cal, f, indent=2, ensure_ascii=False)
    n_cal_hall = sum(1 for j in rag_cal if j["human_ground_truth"] == 0)
    n_cal_faith = sum(1 for j in rag_cal if j["human_ground_truth"] == 1)
    print(f"Wrote {len(rag_cal)} disjoint RAGTruth calibration/dev items -> {cal_path}")
    print(f"  Calibration faithful: {n_cal_faith} | hallucinated: {n_cal_hall}")

    judge_path = BENCH_DIR / "ragtruth_judge_validation_real.json"
    with open(judge_path, "w", encoding="utf-8") as f:
        json.dump(rag_judge, f, indent=2, ensure_ascii=False)
    n_hall = sum(1 for j in rag_judge if j["human_ground_truth"] == 0)
    n_faith = sum(1 for j in rag_judge if j["human_ground_truth"] == 1)
    n_total = len(rag_judge)
    print(f"Wrote {n_total} historical RAGTruth human-labelled validation items -> {judge_path}")
    print(f"  Validation faithful: {n_faith} | hallucinated: {n_hall}")

    hue_items = load_halueval_qa(max_items=args.halueval_size, seed=args.seed)
    hue_path = BENCH_DIR / "halueval_qa_real.json"
    with open(hue_path, "w", encoding="utf-8") as f:
        json.dump(hue_items, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(hue_items)} held-out HaluEval QA test items -> {hue_path}")

    cal_ids = {j["id"] for j in rag_cal}
    val_ids = {j["id"] for j in rag_judge}
    test_ids = {b["id"] for b in rag_items} | {b["id"] for b in hue_items}
    cal_qs = {_normalize_question(j["question"]) for j in rag_cal}
    val_qs = {_normalize_question(j["question"]) for j in rag_judge}
    test_qs = {_normalize_question(b["question"]) for b in rag_items} | {
        _normalize_question(b["question"]) for b in hue_items
    }

    sources = {
        "sampling_seed": args.seed,
        "leakage_verification": {
            "overlapping_ids_calibration_vs_validation": len(cal_ids & val_ids),
            "overlapping_questions_calibration_vs_validation": len(cal_qs & val_qs),
            "overlapping_ids_calibration_vs_test": len(cal_ids & test_ids),
            "overlapping_questions_calibration_vs_test": len(cal_qs & test_qs),
            "overlapping_ids_validation_vs_test": len(val_ids & test_ids),
            "overlapping_questions_validation_vs_test": len(val_qs & test_qs),
        },
        "ragtruth": {
            "name": "RAGTruth-processed (test split)",
            "source_url": "https://huggingface.co/datasets/wandb/RAGTruth-processed",
            "file": "data/test-00000-of-00001.parquet",
            "source_sha256": _file_sha256(RAGTRUTH_PARQUET),
            "split_provenance": (
                "The calibration, historical judge_validation, and held_out_test subsets are separately sampled "
                "from the same official RAGTruth source test file (data/test-00000-of-00001.parquet) "
                "using seeded disjoint question-group partitioning; they are not separate official dataset splits."
            ),
            "filtering": "task_type == 'QA' and quality == 'good'; grouped by normalized question before seeded disjoint sampling",
            "description": (
                "Expert-annotated RAG hallucination benchmark from which disjoint calibration, "
                "historical judge_validation, and held_out_test subsets are separately sampled."
            ),
            "calibration_count": len(rag_cal),
            "calibration_class_distribution": {
                "faithful_count": n_cal_faith,
                "hallucinated_count": n_cal_hall,
                "faithful_ratio": round(n_cal_faith / len(rag_cal), 4) if rag_cal else 0.0,
                "hallucinated_ratio": round(n_cal_hall / len(rag_cal), 4) if rag_cal else 0.0,
            },
            "judge_validation_count": n_total,
            "judge_validation_class_distribution": {
                "faithful_count": n_faith,
                "hallucinated_count": n_hall,
                "faithful_ratio": round(n_faith / n_total, 4) if n_total else 0.0,
                "hallucinated_ratio": round(n_hall / n_total, 4) if n_total else 0.0,
            },
            "held_out_test_count": len(rag_items),
        },
        "halueval": {
            "name": "HaluEval QA",
            "source_url": "https://github.com/RUCAIBox/HaluEval",
            "file": "data/qa_data.json",
            "source_sha256": _file_sha256(HALUEVAL_JSONL),
            "filtering": "deduplicated by sha256(knowledge + question) and sampled with fixed seed",
            "description": "Hallucination QA benchmark with knowledge context, question, right answer and hallucinated answer.",
            "held_out_test_count": len(hue_items),
        },
    }
    src_path = BENCH_DIR / "sources.json"
    with open(src_path, "w", encoding="utf-8") as f:
        json.dump(sources, f, indent=2, ensure_ascii=False)
    print(f"Wrote dataset source documentation -> {src_path}")


if __name__ == "__main__":
    main()
