"""Convert real, publicly sourced RAGTruth and HaluEval benchmarks into the
project's standardized BenchmarkItem format.

SOURCES (publicly available, no authentication required):
- RAGTruth-processed (test split): https://huggingface.co/datasets/wandb/RAGTruth-processed
  File: data/test-00000-of-00001.parquet
  Columns: id, query, context, output, task_type, quality, model, temperature,
  hallucination_labels, hallucination_labels_processed, input_str
  The ``hallucination_labels_processed`` dict contains expert human annotations
  with keys ``evident_conflict`` and ``baseless_info`` (>0 => human-labelled
  hallucination). These independently human-labelled records are used to
  validate the NLI judge (requirement #5).
- HaluEval QA: https://github.com/RUCAIBox/HaluEval (data/qa_data.json)
  JSONL records with fields: knowledge (context), question, right_answer,
  hallucinated_answer.

Outputs (written to backend/data/benchmarks/):
- ragtruth_qa_real.json          : 150 BenchmarkItem records for main experiment
- halueval_qa_real.json          : 150 BenchmarkItem records for main experiment
- ragtruth_judge_validation_real.json : 150 human-labelled records for NLI-judge validation
- sources.json                   : Dataset provenance with source URLs and descriptions
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import pandas as pd
BENCH_DIR = Path(__file__).resolve().parent.parent / "data" / "benchmarks"
RAGTRUTH_PARQUET = BENCH_DIR / "ragtruth_processed_test.parquet"
HALUEVAL_JSONL = BENCH_DIR / "halueval_qa_data.json"


def _split_context(context: str) -> list[str]:
    if not context or not context.strip():
        return []
    parts = [p.strip() for p in context.strip().split("\n\n

## Corpus Protocol

The evaluation uses a shared vector store indexing all gold contexts from all 
benchmark items (RAGTruth + HaluEval). Protocol:

1. **Indexing**: All `gold_context` passages from both datasets are embedded and 
   added to the FAISS vector store under the shared document ID `benchmark_corpus`.

2. **Retrieval**: All RAG conditions (Dense RAG, Hybrid RAG) query the same 
   vector store. No question-specific filtering or isolation is applied.

3. **Data Leakage Awareness**: Because all passages are in one index, it is 
   possible for a retrieved chunk to originate from a different benchmark item 
   than the current question. This is an intentional design choice for 
   evaluating faithfulness under realistic retrieval conditions, but users should 
   be aware that trivial answer retrieval from other questions is possible.

4. **Mitigation**: For stricter isolation, evaluate with `context_condition="none"` 
   (parametric generation) or use separate vector stores per question.

5. **Documentation**: The `sources.json` file records which items came from which 
   dataset and their original IDs for traceability.

This protocol is an intentional trade-off between experimental simplicity and 
strict isolation. For production or published experiments requiring zero leakage, 
initialize the vector store with a single question's contexts at a time.
\n\n") if p.strip()]
    return parts if parts else [context.strip()]


def load_ragtruth_qa(max_items: int | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load RAGTruth QA records. Returns (benchmark_items, judge_validation_items)."""
    df = pd.read_parquet(RAGTRUTH_PARQUET)
    df = df[(df["task_type"] == "QA") & (df["quality"] == "good")].copy()
    if max_items is not None:
        df = df.head(max_items)
    benchmark_items: list[dict[str, Any]] = []
    judge_items: list[dict[str, Any]] = []
    for _, r in df.iterrows():
        ctx = str(r["context"])
        gold_context = _split_context(ctx)
        item: dict[str, Any] = {
            "id": f"ragtruth-qa-{r['id']}", "benchmark": "RAGTruth",
            "question": str(r["query"]), "gold_context": gold_context,
            "ground_truth_answer": "",
            "distractor_context": [], "irrelevant_context": [],
            "domain": None, "task": "question_answering", "hallucination_types": [],
            "_source_model": str(r["model"]),
            "_source_temperature": float(r["temperature"]),
            "_source_output": str(r["output"]),
            "_source_hallucination_labels": str(r["hallucination_labels"]),
        }
        benchmark_items.append(item)
        hl = r["hallucination_labels_processed"]
        hl_dict = hl if isinstance(hl, dict) else {}
        human_label = 0 if (hl_dict.get("evident_conflict", 0) > 0 or hl_dict.get("baseless_info", 0) > 0) else 1
        htype = "none" if human_label == 1 else "baseless_info_or_evident_conflict"
        judge_items.append({
            "id": item["id"], "domain": None, "question": str(r["query"]),
            "context": ctx, "answer": str(r["output"]),
            "human_ground_truth": int(human_label), "hallucination_type": htype,
            "annotation_notes": "RAGTruth expert annotation (evident_conflict / baseless_info). Independent human labels, not model-generated.",
        })
    return benchmark_items, judge_items


def load_halueval_qa(max_items: int | None = None) -> list[dict[str, Any]]:
    """Load HaluEval QA records as BenchmarkItems. ground_truth_answer from right_answer."""
    records: list[dict[str, Any]] = []
    with open(HALUEVAL_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    items: list[dict[str, Any]] = []
    for r in records:
        knowledge = str(r["knowledge"])
        items.append({
                hash_input = knowledge + r["question"]
                hash_id = hashlib.sha256(hash_input.encode("utf-8")).hexdigest()[:8]
                f"halueval-qa-{hash_id}"
            "benchmark": "HaluEval", "question": str(r["question"]),
            "gold_context": [knowledge.strip()] if knowledge.strip() else [],
            "ground_truth_answer": str(r.get("right_answer", "")),
            "distractor_context": [], "irrelevant_context": [],
            "domain": None, "task": "question_answering", "hallucination_types": [],
            "_source_hallucinated_answer": str(r.get("hallucinated_answer", "")),
        })
    if max_items is not None:
        items = items[:max_items]
    return items


def main() -> None:
    from pathlib import Path
    BENCH_DIR = Path(__file__).resolve().parent.parent / "data" / "benchmarks"
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    rag_items, rag_judge = load_ragtruth_qa(max_items=150)
    rag_path = BENCH_DIR / "ragtruth_qa_real.json"
    with open(rag_path, "w", encoding="utf-8") as f:
        json.dump(rag_items, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(rag_items)} RAGTruth QA benchmark items -> {rag_path}")
    judge_path = BENCH_DIR / "ragtruth_judge_validation_real.json"
    with open(judge_path, "w", encoding="utf-8") as f:
        json.dump(rag_judge, f, indent=2, ensure_ascii=False)
    n_hall = sum(1 for j in rag_judge if j["human_ground_truth"] == 0)
    n_faith = sum(1 for j in rag_judge if j["human_ground_truth"] == 1)
    print(f"Wrote {len(rag_judge)} RAGTruth human-labelled judge-validation items -> {judge_path}")
    print(f"  Human-labelled faithful: {n_faith} | hallucinated: {n_hall}")
    hue_items = load_halueval_qa(max_items=150)
    hue_path = BENCH_DIR / "halueval_qa_real.json"
    with open(hue_path, "w", encoding="utf-8") as f:
        json.dump(hue_items, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(hue_items)} HaluEval QA benchmark items -> {hue_path}")
    sources = {
        "ragtruth": {
            "name": "RAGTruth-processed (test split)",
            "source_url": "https://huggingface.co/datasets/wandb/RAGTruth-processed",
            "file": "data/test-00000-of-00001.parquet",
            "description": "Expert-annotated RAG hallucination benchmark with query, retrieved context, "
                           "model output and human hallucination labels (evident_conflict / baseless_info).",
            "records_used": len(rag_items),
        },
        "halueval": {
            "name": "HaluEval QA",
            "source_url": "https://github.com/RUCAIBox/HaluEval",
            "file": "data/qa_data.json",
            "description": "Hallucination QA benchmark with knowledge context, question, right answer and "
                           "hallucinated answer.",
            "records_used": len(hue_items),
        },
    }
    src_path = BENCH_DIR / "sources.json"
    with open(src_path, "w", encoding="utf-8") as f:
        json.dump(sources, f, indent=2, ensure_ascii=False)
    print(f"Wrote dataset source documentation -> {src_path}")


if __name__ == "__main__":
    main()
