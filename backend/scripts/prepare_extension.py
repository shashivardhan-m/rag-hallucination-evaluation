"""Build a new judge split plus sourced retrieval distractors from pinned inputs."""
import argparse
import json
import random
from pathlib import Path

import pandas as pd

from prepare_real_benchmarks import (
    BENCH_DIR, _build_balanced_judge_record, _file_sha256, _normalize_question, _split_context,
)

TRAIN_SHA = "c14ae31ff459c829edc860bda034ee2dbc0a11107b7511195a32bb4ab1ee8000"


def read(name):
    return json.loads((BENCH_DIR / name).read_text(encoding="utf8"))


def write(name, data):
    (BENCH_DIR / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def prepare(train, test, halu, seed=42):
    sources = read("sources.json")
    for path, expected in [(train, TRAIN_SHA), (test, sources["ragtruth"]["source_sha256"]),
                           (halu, sources["halueval"]["source_sha256"])]:
        if _file_sha256(path) != expected:
            raise ValueError(f"Wrong source checksum for {path}")

    previous = read("ragtruth_judge_validation_real.json")
    old = pd.read_parquet(test)
    questions = {f"ragtruth-qa-{r.id}": _normalize_question(str(r.query)) for r in old.itertuples()}
    audit = {}
    for filename in ["judge_validation_report_baseline.json", "judge_validation_report_v2_50item.json"]:
        ids = {r["id"] for r in read(filename)["detailed_evaluations"]}
        prior_questions = {questions[i] for i in ids}
        audit[filename] = {
            "reused_response_ids": sorted(i["id"] for i in previous if i["id"] in ids),
            "reused_question_count": sum(_normalize_question(i["question"]) in prior_questions for i in previous),
        }

    # Exclude the entire previous QA pool, including alternative answers to the same question.
    blocked_questions = set(questions.values())
    blocked_ids = set(questions)
    blocked_passages = set()
    for name in ["ragtruth_qa_real.json", "halueval_qa_real.json", "ragtruth_calibration_real.json",
                 "ragtruth_judge_validation_real.json", "judge_validation_100.json"]:
        for item in read(name):
            blocked_questions.add(_normalize_question(item["question"]))
            blocked_ids.add(item["id"])
            for p in item.get("gold_context") or _split_context(item["context"]):
                blocked_passages.add(_normalize_question(p))

    df = pd.read_parquet(train)
    groups = {}
    for row in df[(df.task_type == "QA") & (df.quality == "good")].sort_values("id").to_dict("records"):
        q = _normalize_question(row["query"])
        labels = row["hallucination_labels_processed"]
        if not isinstance(labels, dict) or not {"baseless_info", "evident_conflict"} <= labels.keys():
            continue
        if not q or q in blocked_questions or f"ragtruth-qa-{row['id']}" in blocked_ids:
            continue
        if any(_normalize_question(p) in blocked_passages for p in _split_context(row["context"])):
            continue
        groups.setdefault(q, []).append(row)

    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    fresh = []
    positives = 0
    for q in keys:
        record, label = _build_balanced_judge_record(groups[q], "judge_validation", positives, len(fresh)-positives)
        fresh.append(record)
        positives += label
        blocked_questions.add(q)
        blocked_passages.update(_normalize_question(p) for p in _split_context(record["context"]))
        if len(fresh) == 100:
            break

    extras = []
    records = [json.loads(line) for line in halu.read_text(encoding="utf8").splitlines() if line.strip()]
    indices = list(range(len(records)))
    random.Random(seed).shuffle(indices)
    for idx in indices:
        item = records[idx]
        if _normalize_question(item["question"]) in blocked_questions:
            continue
        for n, passage in enumerate(_split_context(item["knowledge"])):
            norm = _normalize_question(passage)
            if not norm or norm in blocked_passages:
                continue
            extras.append({"id": f"he-extra-{idx}-{n}", "content": passage,
                           "source_id": f"HaluEval/qa_data.json#{idx+1}"})
            blocked_passages.add(norm)
            if len(extras) == 1550:
                break
        if len(extras) == 1550:
            break
    if len(fresh) != 100 or len(extras) != 1550:
        raise ValueError("Insufficient unique examples after exclusions")
    write("ragtruth_judge_fresh.json", fresh)
    write("halueval_distractors.json", extras)
    write("extension_sources.json", {
        "seed": seed, "historical_validation_size": len(previous), "historical_overlap": audit,
        "ragtruth_train": {"url": "https://huggingface.co/datasets/wandb/RAGTruth-processed/resolve/main/data/train-00000-of-00001.parquet",
                           "sha256": TRAIN_SHA, "size": len(fresh), "faithful": positives,
                           "sampling": "One good QA response per new question, preferring the less represented label. Project holdout from train."},
        "ragtruth_test_sha256": _file_sha256(test), "halueval_sha256": _file_sha256(halu),
        "additional_passages": len(extras), "halueval_source": "https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/qa_data.json",
        "distractor_labels": "Unjudged competing passages. Other valid answers may exist.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["train", "test", "halu"]:
        parser.add_argument("--" + name, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
