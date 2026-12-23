"""Check a completed run before publishing benchmark artifacts."""
import argparse
import json
import math
from pathlib import Path


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(task, folder, count=60):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf8"))

    def rows(name):
        return [json.loads(line) for line in (folder / name).read_text(encoding="utf8").splitlines()]

    if task == "judge":
        report = read("judge_validation_report.json")
        check(report["evaluator_metadata"]["nli_model_loaded"], "NLI missing")
        check(report["overlap_check"]["is_disjoint"], "Overlapping judge split")
        check(report["calibration"]["calibration_sample_size"] == 25, "Missing calibration")
        truth = json.loads((Path(__file__).resolve().parents[1] / "data/benchmarks/ragtruth_judge_fresh.json").read_text(encoding="utf8"))
        labels = {r["id"]: r["human_ground_truth"] for r in truth}
        details = report["detailed_evaluations"]
        check(len(details) == report["sample_size"] == len(labels) == 100, "Incomplete judge rows")
        check({r["id"]: r["human_label"] for r in details} == labels, "Wrong judge records")
        check(all(r["evaluator_implementation"] == "nli_cross_encoder" for r in details), "Fallback detected")
        accuracy = sum(r["human_label"] == r["judge_pred"] for r in details) / len(details)
        check(accuracy == report["metrics"]["accuracy"], "Incorrect accuracy")
    elif task in {"retrieval", "bm25"}:
        prefix = "shared_corpus_" + task
        report = read(prefix + "_results.json")
        raw = rows(prefix + "_raw.jsonl")
        meta = report["corpus_metadata"]
        check(len(raw) == len({r["question_id"] for r in raw}) == meta["query_count"] == 250, "Missing queries")
        check(meta["chunk_count"] == 2000 and not meta["query_id_filtering"], "Wrong pool")
        expected = {"bm25"}
        if task == "retrieval":
            expected.update(["dense", "hybrid", "hybrid_rerank"])
            check(not report["embedding_metadata"]["is_fallback"] and
                  not report["reranker_metadata"]["is_fallback"], "Fallback detected")
        check(len(report["results"]) == len(expected) * 3 and
              {(r["strategy"], r["k"]) for r in report["results"]} ==
              {(s, k) for s in expected for k in (1, 3, 5)}, "Missing or duplicate strategy or cutoff")
        for result in report["results"]:
            key, k = result["strategy"], str(result["k"])
            recalls = []
            for row in raw:
                relevant = set(row["relevant_ids"])
                ranked = row["strategies"][key][k]["retrieved_ids"]
                found = set(ranked)
                check(0 < len(relevant) and len(ranked) == len(found) <= int(k), "Invalid ranking")
                recalls.append(len(found & relevant) / len(relevant))
            check(abs(sum(recalls) / len(raw) - result["recall_at_k"]) < 0.00011, "Incorrect recall")
    else:
        report = read("real_benchmark_summary.json")
        raw = rows("real_benchmark_raw.jsonl")
        check(report["status"] == "completed" and report["controlled_settings"]["strict_mode"]
              and report["provenance"] == "real_llm_experiment", "Incomplete or simulated run")
        check(report["retrieval_scope"] == "shared_corpus" and report["indexed_passages"] == 450, "Wrong pool")
        check(len(raw) == len({r["question_id"] for r in raw}) == report["total_questions_evaluated"] == count,
              "Missing questions")
        expected = {"unaugmented_baseline", "dense_rag_k1", "dense_rag_k3", "dense_rag_k5",
                    "bm25_rag_k5", "hybrid_rag_k5", "hybrid_reranker_k5"}
        check(not any(report["fallback_status"].values()), "Fallback detected")
        check(len(report["condition_results"]) == len(expected) and
              {r["condition"] for r in report["condition_results"]} == expected, "Wrong conditions")
        gold_scores = {key: [] for key in expected}
        context_scores = {key: [] for key in expected}
        for row in raw:
            check(row["config_hash"] == report["config_hash"], "Run mismatch")
            check(set(row["conditions"]) == expected, "Missing answer")
            for key, item in row["conditions"].items():
                check(item["answer"].strip() and not any(item["fallback_status"].values()), "Invalid generation")
                gold = item["gold_evidence_factual_support"]
                ctx = item["retrieved_context_faithfulness"]
                check(isinstance(gold, (int, float)) and math.isfinite(gold) and 0 <= gold <= 1,
                      "Invalid gold score")
                gold_scores[key].append(gold)
                check((ctx is None) == (key == "unaugmented_baseline"), "Incorrect context score applicability")
                if ctx is not None:
                    check(isinstance(ctx, (int, float)) and math.isfinite(ctx) and 0 <= ctx <= 1,
                          "Invalid context score")
                    context_scores[key].append(ctx)
        for result in report["condition_results"]:
            key = result["condition"]
            check(abs(sum(gold_scores[key]) / count - result["gold_evidence_factual_support_mean"]) < 0.00011,
                  "Incorrect aggregate gold score")
            ctx_mean = result["retrieved_context_faithfulness_mean"]
            if key == "unaugmented_baseline":
                check(ctx_mean is None, "Closed-book context score must be null")
            else:
                check(abs(sum(context_scores[key]) / count - ctx_mean) < 0.00011,
                      "Incorrect aggregate context score")
    print(f"Verified {task} evidence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["judge", "retrieval", "bm25", "generation"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--count", type=int, default=60)
    verify(**vars(parser.parse_args()))
