"""Validates and optionally calibrates the NLI Faithfulness Judge against human-labelled validation outputs.

Computes:
- Judge Accuracy, Precision, Recall, Macro F1
- Inter-annotator agreement using Cohen's Kappa (κ) with 95% CI
- Per-hallucination-type error breakdown
- Validation class distribution and held-out test set leakage/overlap check
- Optional validation-only threshold calibration (--calibrate)
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

# Ensure backend root is on sys.path
backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.config import get_settings
from app.core.evaluator import EvaluatorModelLoadError, get_evaluator
from app.utils.statistical_tests import cohens_kappa, format_stat
from app.utils.text_utils import to_repo_relative_path


def resolve_default_validation_dataset(benchmarks_dir: Path) -> Path:
    """Prefer the fresh RAGTruth holdout. Retain historical fixtures for legacy checkouts."""
    fresh = benchmarks_dir / "ragtruth_judge_fresh.json"
    if fresh.exists():
        return fresh
    real_val = benchmarks_dir / "ragtruth_judge_validation_real.json"
    if real_val.exists():
        return real_val
    return benchmarks_dir / "judge_validation_100.json"


def _normalize_context(raw_context: Any) -> List[str]:
    if isinstance(raw_context, list):
        passages: List[str] = []
        for entry in raw_context:
            for p in re.split(r"\n{2,}", str(entry).strip()):
                if p.strip():
                    passages.append(p.strip())
        return passages
    if isinstance(raw_context, str) and raw_context.strip():
        return [p.strip() for p in re.split(r"\n{2,}", raw_context.strip()) if p.strip()]
    return []


def _normalize_question(text: Any) -> str:
    return " ".join(str(text or "").strip().lower().split())


def verify_no_test_overlap(
    validation_samples: List[Dict[str, Any]],
    test_benchmark_paths: List[Path],
    raise_on_overlap: bool = True,
) -> Dict[str, Any]:
    """Verify that validation samples do not overlap with held-out test sets by ID or normalized question."""
    val_ids = {str(s.get("id", "")) for s in validation_samples if s.get("id")}
    val_qs = {_normalize_question(s.get("question")) for s in validation_samples if s.get("question")}

    checked_files: List[str] = []
    overlapping_ids: set[str] = set()
    overlapping_questions: set[str] = set()

    for path in test_benchmark_paths:
        if not path.exists():
            continue
        checked_files.append(to_repo_relative_path(path))
        with open(path, "r", encoding="utf-8") as f:
            test_items = json.load(f)
        for item in test_items:
            tid = str(item.get("id", ""))
            tq = _normalize_question(item.get("question"))
            if tid and tid in val_ids:
                overlapping_ids.add(tid)
            if tq and tq in val_qs:
                overlapping_questions.add(tq)

    result = {
        "checked_test_files": checked_files,
        "overlapping_id_count": len(overlapping_ids),
        "overlapping_question_count": len(overlapping_questions),
        "is_disjoint": len(overlapping_ids) == 0 and len(overlapping_questions) == 0,
    }
    if raise_on_overlap and not result["is_disjoint"]:
        raise ValueError(
            f"Validation/test overlap detected: {len(overlapping_ids)} IDs, "
            f"{len(overlapping_questions)} questions."
        )
    return result


def calibrate_threshold_on_validation(
    y_true: List[int],
    continuous_scores: List[float],
    candidate_thresholds: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Calibrate decision threshold strictly on validation scores by maximizing Cohen's Kappa then Macro F1."""
    candidates = candidate_thresholds or [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    y_true_arr = np.asarray(y_true, dtype=int)
    best: Optional[Dict[str, Any]] = None
    sweep: List[Dict[str, Any]] = []

    for thr in candidates:
        y_pred = [1 if s >= thr else 0 for s in continuous_scores]
        y_pred_arr = np.asarray(y_pred, dtype=int)
        kappa_val = cohens_kappa(y_true, y_pred)["kappa"]
        tp = int(np.sum((y_true_arr == 1) & (y_pred_arr == 1)))
        tn = int(np.sum((y_true_arr == 0) & (y_pred_arr == 0)))
        fp = int(np.sum((y_true_arr == 0) & (y_pred_arr == 1)))
        fn = int(np.sum((y_true_arr == 1) & (y_pred_arr == 0)))
        pf = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rf = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_f = (2 * pf * rf) / (pf + rf) if (pf + rf) > 0 else 0.0
        ph = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        rh = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1_h = (2 * ph * rh) / (ph + rh) if (ph + rh) > 0 else 0.0
        macro_f1 = round((f1_f + f1_h) / 2.0, 4)
        acc = round(float(np.mean(y_true_arr == y_pred_arr)), 4) if len(y_true_arr) else 0.0
        row = {"threshold": thr, "kappa": kappa_val, "macro_f1": macro_f1, "accuracy": acc}
        sweep.append(row)
        if best is None or (row["kappa"], row["macro_f1"]) > (best["kappa"], best["macro_f1"]):
            best = row

    return {
        "calibration_split": "validation_only",
        "best_threshold": best["threshold"] if best else get_settings().FAITHFULNESS_THRESHOLD,
        "best_metrics": best,
        "sweep": sweep,
    }


def _wilson_ci(successes: int, total: int, z: float = 1.96) -> List[float]:
    """Compute Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return [0.0, 0.0]
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _bootstrap_f1_ci(
    y_true: List[int],
    y_pred: List[int],
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> Dict[str, List[float]]:
    """Bootstrap 95% confidence intervals for Faithful F1, Hallucinated F1, and Macro F1."""
    n = len(y_true)
    if n < 2:
        return {"faithful_f1": [0.0, 0.0], "hallucinated_f1": [0.0, 0.0], "macro_f1": [0.0, 0.0]}
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    rng = np.random.default_rng(seed)
    f_list: List[float] = []
    h_list: List[float] = []
    m_list: List[float] = []
    for _ in range(n_bootstraps):
        idx = rng.integers(0, n, size=n)
        bt, bp = yt[idx], yp[idx]
        tp = int(np.sum((bt == 1) & (bp == 1)))
        tn = int(np.sum((bt == 0) & (bp == 0)))
        fp = int(np.sum((bt == 0) & (bp == 1)))
        fn = int(np.sum((bt == 1) & (bp == 0)))
        pf = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rf = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_f = (2 * pf * rf) / (pf + rf) if (pf + rf) > 0 else 0.0
        ph = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        rh = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1_h = (2 * ph * rh) / (ph + rh) if (ph + rh) > 0 else 0.0
        f_list.append(f1_f)
        h_list.append(f1_h)
        m_list.append((f1_f + f1_h) / 2.0)
    return {
        "faithful_f1": [round(float(np.percentile(f_list, 2.5)), 4), round(float(np.percentile(f_list, 97.5)), 4)],
        "hallucinated_f1": [round(float(np.percentile(h_list, 2.5)), 4), round(float(np.percentile(h_list, 97.5)), 4)],
        "macro_f1": [round(float(np.percentile(m_list, 2.5)), 4), round(float(np.percentile(m_list, 97.5)), 4)],
    }


def _score_samples_with_judge(
    samples: List[Dict[str, Any]],
    evaluator: Any,
    strict: bool,
) -> Tuple[List[int], List[float], List[Dict[str, Any]]]:
    """Run strict claim-level NLI scoring over labeled samples."""
    y_true: List[int] = []
    continuous_scores: List[float] = []
    raw_breakdowns: List[Dict[str, Any]] = []
    for s in samples:
        ctx = _normalize_context(s.get("context") if s.get("context") is not None else s.get("gold_context"))
        breakdown = evaluator.compute_claim_breakdown(
            answer=s["answer"],
            context_chunks=ctx,
            question=s.get("question"),
            strict=strict,
        )
        if strict and (breakdown.get("used_heuristic_fallback") or not breakdown.get("nli_model_loaded")):
            raise EvaluatorModelLoadError(
                "Strict NLI validation failed: heuristic fallback was triggered instead of NLI inference."
            )
        y_true.append(int(s["human_ground_truth"]))
        continuous_scores.append(float(breakdown["faithfulness"]))
        raw_breakdowns.append(breakdown)
    return y_true, continuous_scores, raw_breakdowns


def validate_nli_judge(
    dataset_path: Path,
    decision_threshold: Optional[float] = None,
    output_path: Optional[Path] = None,
    strict: bool = True,
    test_benchmark_paths: Optional[List[Path]] = None,
    calibrate: bool = False,
    calibration_dataset_path: Optional[Path] = None,
):
    settings = get_settings()
    threshold = float(settings.FAITHFULNESS_THRESHOLD if decision_threshold is None else decision_threshold)

    with open(dataset_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    benchmarks_dir = dataset_path.parent
    held_out_paths = test_benchmark_paths if test_benchmark_paths is not None else [
        benchmarks_dir / "ragtruth_qa_real.json",
        benchmarks_dir / "halueval_qa_real.json",
    ]
    if dataset_path.name == "ragtruth_judge_fresh.json":
        legacy = benchmarks_dir / "ragtruth_judge_validation_real.json"
        held_out_paths = [*held_out_paths, legacy]
        calibration_dataset_path = calibration_dataset_path or benchmarks_dir / "ragtruth_calibration_real.json"
        for path in [*held_out_paths, calibration_dataset_path]:
            if not path.is_file():
                raise ValueError(f"Missing exclusion dataset: {path.name}")
        if len(samples) != len({_normalize_question(s["question"]) for s in samples}):
            raise ValueError("Repeated question in judge holdout")
    if calibration_dataset_path is not None and calibration_dataset_path.resolve() == dataset_path.resolve():
        raise ValueError("Calibration and validation must use separate datasets")
    if calibrate and calibration_dataset_path is None:
        raise ValueError("A separate calibration dataset is required for calibration")
    overlap_paths = list(held_out_paths)
    if calibration_dataset_path is not None and calibration_dataset_path.resolve() != dataset_path.resolve():
        overlap_paths.append(calibration_dataset_path)
    overlap_check = verify_no_test_overlap(samples, overlap_paths, raise_on_overlap=True)

    evaluator = get_evaluator(strict_mode=strict)
    eval_meta = evaluator.get_metadata(ensure_loaded=True, strict=strict)

    calibration_result: Optional[Dict[str, Any]] = None
    if calibrate:
        if calibration_dataset_path is not None:
            with open(calibration_dataset_path, "r", encoding="utf-8") as f:
                cal_samples = json.load(f)
            cal_overlap = verify_no_test_overlap(cal_samples, held_out_paths + [dataset_path], raise_on_overlap=True)
            cal_y_true, cal_scores, _ = _score_samples_with_judge(cal_samples, evaluator, strict)
            calibration_result = calibrate_threshold_on_validation(cal_y_true, cal_scores)
            calibration_result["calibration_split"] = "separate_calibration_dev"
            calibration_result["calibration_file"] = to_repo_relative_path(calibration_dataset_path)
            calibration_result["calibration_sample_size"] = len(cal_samples)
            calibration_result["calibration_overlap_check"] = cal_overlap
            if decision_threshold is None:
                threshold = float(calibration_result["best_threshold"])

    y_true, continuous_scores, raw_breakdowns = _score_samples_with_judge(samples, evaluator, strict)
    y_pred: List[int] = []
    detailed_results = []

    print(f"\n{'=' * 72}")
    print("VALIDATING NLI JUDGE ON HUMAN-LABELED VALIDATION SAMPLES")
    print(f"Dataset: {dataset_path.name} (N = {len(samples)})")
    print(f"Evaluator: {eval_meta['evaluator_implementation']} | NLI Loaded: {eval_meta['nli_model_loaded']}")
    print(f"Decision Threshold: Faithfulness >= {threshold:.2f} -> Faithful (1), else Hallucinated (0)")
    print(f"{'=' * 72}\n")

    window_claims_total = 0
    total_claims_eval = 0
    for s, faithfulness, breakdown in zip(samples, continuous_scores, raw_breakdowns):
        s_id = s["id"]
        human_label = int(s["human_ground_truth"])
        pred_label = 1 if faithfulness >= threshold else 0
        y_pred.append(pred_label)

        claims_list = breakdown.get("claims_analysis", [])
        total_claims_eval += len(claims_list)
        window_claims_total += sum(1 for c in claims_list if c.get("judge_source") == "nli_window")

        detailed_results.append({
            "id": s_id,
            "domain": s.get("domain", ""),
            "human_label": human_label,
            "judge_score": round(faithfulness, 3),
            "judge_pred": pred_label,
            "is_correct": bool(human_label == pred_label),
            "hallucination_type": s.get("hallucination_type", "none"),
            "evaluator_implementation": breakdown.get("evaluator_implementation"),
            "supported_claims_count": breakdown.get("supported_claims_count", 0),
            "contradiction_claims_count": breakdown.get("contradiction_claims_count", 0),
            "unsupported_claims_count": breakdown.get("unsupported_claims_count", 0),
            "total_claims": breakdown.get("total_claims", 0),
        })

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    n = len(y_true)
    accuracy = float(np.mean(y_true_arr == y_pred_arr)) if n > 0 else 0.0

    tn = int(np.sum((y_true_arr == 0) & (y_pred_arr == 0)))
    fp = int(np.sum((y_true_arr == 0) & (y_pred_arr == 1)))
    fn = int(np.sum((y_true_arr == 1) & (y_pred_arr == 0)))
    tp = int(np.sum((y_true_arr == 1) & (y_pred_arr == 1)))

    prec_faithful = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec_faithful = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_faithful = (2 * prec_faithful * rec_faithful) / (prec_faithful + rec_faithful) if (prec_faithful + rec_faithful) > 0 else 0.0

    prec_halluc = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    rec_halluc = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_halluc = (2 * prec_halluc * rec_halluc) / (prec_halluc + rec_halluc) if (prec_halluc + rec_halluc) > 0 else 0.0

    macro_f1 = (f1_faithful + f1_halluc) / 2.0
    kappa_stats = cohens_kappa(y_true, y_pred)
    f1_cis = _bootstrap_f1_ci(y_true, y_pred)

    h_types = sorted(list(set(s.get("hallucination_type", "none") for s in samples if s.get("hallucination_type") != "none")))
    type_breakdown = {}
    for ht in h_types:
        sub = [d for d in detailed_results if d["hallucination_type"] == ht]
        correct = sum(1 for d in sub if d["judge_pred"] == 0)
        type_breakdown[ht] = {
            "total": len(sub),
            "caught_as_hallucination": correct,
            "detection_rate": round(correct / len(sub), 3) if sub else 0.0,
        }

    true_faithful_count = int(np.sum(y_true_arr == 1))
    true_hallucinated_count = int(np.sum(y_true_arr == 0))
    if calibrate and calibration_result is None and n > 0:
        calibration_result = calibrate_threshold_on_validation(y_true, continuous_scores)

    uncertainty = {
        "faithfulness_score_mean": round(float(np.mean(continuous_scores)), 4) if continuous_scores else 0.0,
        "faithfulness_score_std": round(float(np.std(continuous_scores)), 4) if continuous_scores else 0.0,
        "borderline_predictions_within_0_10": sum(1 for sc in continuous_scores if abs(sc - threshold) <= 0.10),
        "total_claims_scored": total_claims_eval,
        "window_nli_claims_scored": window_claims_total,
    }

    report = {
        "benchmark_file": to_repo_relative_path(dataset_path),
        "sample_size": n,
        "true_faithful_count": true_faithful_count,
        "true_hallucinated_count": true_hallucinated_count,
        "class_distribution": {
            "faithful_ratio": round(true_faithful_count / n, 4) if n else 0.0,
            "hallucinated_ratio": round(true_hallucinated_count / n, 4) if n else 0.0,
        },
        "overlap_check": overlap_check,
        "evaluator_metadata": eval_meta,
        "decision_threshold": threshold,
        "threshold_source": (
            "calibrated_on_separate_dev_split"
            if (calibration_result and calibration_result.get("calibration_split") == "separate_calibration_dev" and decision_threshold is None)
            else "configured_default_or_explicit"
        ),
        "calibration": calibration_result,
        "uncertainty_summary": uncertainty,
        "confusion_matrix": {
            "true_negatives_correct_hallucination": tn,
            "false_positives_missed_hallucination": fp,
            "false_negatives_falsely_accused": fn,
            "true_positives_correct_faithful": tp,
        },
        "metrics": {
            "accuracy": round(accuracy, 3),
            "accuracy_95ci": _wilson_ci(tp + tn, n),
            "macro_f1": round(macro_f1, 3),
            "macro_f1_95ci": f1_cis["macro_f1"],
            "cohens_kappa": kappa_stats["kappa"],
            "cohens_kappa_95ci": kappa_stats["kappa_95ci"],
            "cohens_kappa_interpretation": kappa_stats["interpretation"],
            "observed_agreement": kappa_stats["observed_agreement"],
            "chance_agreement": kappa_stats["chance_agreement"],
            "faithful_class": {
                "precision": round(prec_faithful, 3),
                "precision_95ci": _wilson_ci(tp, tp + fp),
                "recall": round(rec_faithful, 3),
                "recall_95ci": _wilson_ci(tp, tp + fn),
                "f1": round(f1_faithful, 3),
                "f1_95ci": f1_cis["faithful_f1"],
            },
            "hallucinated_class": {
                "precision": round(prec_halluc, 3),
                "precision_95ci": _wilson_ci(tn, tn + fn),
                "recall": round(rec_halluc, 3),
                "recall_95ci": _wilson_ci(tn, tn + fp),
                "f1": round(f1_halluc, 3),
                "f1_95ci": f1_cis["hallucinated_f1"],
            },
        },
        "hallucination_type_detection": type_breakdown,
        "detailed_evaluations": detailed_results,
    }

    print(f"### NLI Judge Validation Results (Against N={n} Ground-Truth Human Labels)\n")
    print("| Metric | Value | 95% Confidence Interval | Scientific Interpretation |")
    print("|---|---|---|---|")
    print(f"| **Overall Accuracy** | **{format_stat(accuracy, as_percent=True)}** ({tp + tn}/{n}) | — | Correctly classified {tp + tn} of {n} benchmark items |")
    print(f"| **Cohen's Kappa (κ)** | **{kappa_stats['kappa']:.3f}** | [{kappa_stats['kappa_95ci'][0]:.3f}, {kappa_stats['kappa_95ci'][1]:.3f}] | **{kappa_stats['interpretation']}** |")
    print(f"| **Observed Agreement ($p_o$)** | {format_stat(kappa_stats['observed_agreement'], as_percent=True)} | — | Empirical human-judge agreement |")
    print(f"| **Chance Agreement ($p_e$)** | {format_stat(kappa_stats['chance_agreement'], as_percent=True)} | — | Expected agreement by random guessing |")
    print(f"| **Macro F1 Score** | **{macro_f1:.3f}** | — | Balanced performance across both classes |")
    print(f"| **Hallucination Detection F1** | **{f1_halluc:.3f}** | — | Recall: {format_stat(rec_halluc, as_percent=True)}, Precision: {format_stat(prec_halluc, as_percent=True)} |")
    print(f"| **Faithfulness F1** | **{f1_faithful:.3f}** | — | Recall: {format_stat(rec_faithful, as_percent=True)}, Precision: {format_stat(prec_faithful, as_percent=True)} |")

    print("\n### Confusion Matrix Breakdown")
    print(f"  • True Positives  (Faithful correctly validated)    : {tp}")
    print(f"  • True Negatives  (Hallucination correctly caught)  : {tn}")
    print(f"  • False Positives (Hallucination missed by judge)   : {fp}")
    print(f"  • False Negatives (Faithful falsely flagged)        : {fn}")

    if calibration_result:
        print(f"\n### Validation-Only Threshold Calibration")
        print(f"  Best Threshold: {calibration_result['best_threshold']:.2f} -> {calibration_result['best_metrics']}")

    print("\n### Detection Rate by Hallucination Taxonomy Category")
    for ht, data in type_breakdown.items():
        print(f"  • {ht:28s}: {data['caught_as_hallucination']}/{data['total']} detected ({data['detection_rate'] * 100:.1f}%)")

    report_name = "judge_validation_report.json" if dataset_path.name == "ragtruth_judge_fresh.json" and strict else "judge_validation_custom.json"
    out_file = output_path or (dataset_path.parent / report_name)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nValidation report saved to: {out_file}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the NLI Faithfulness Judge against human labels.")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to validation JSON file (prefers ragtruth_judge_fresh.json).",
    )
    parser.add_argument("--threshold", type=float, default=None, help="Faithfulness classification threshold (defaults to Settings.FAITHFULNESS_THRESHOLD).")
    parser.add_argument("--output", type=str, default=None, help="Output report JSON path.")
    parser.add_argument(
        "--strict",
        dest="strict",
        action="store_true",
        default=True,
        help="Require strict NLI model evaluation (default).",
    )
    parser.add_argument(
        "--allow-heuristic-fallback",
        dest="strict",
        action="store_false",
        help="Explicitly allow heuristic fallback if the NLI model is unavailable.",
    )
    parser.add_argument("--calibrate", action="store_true", help="Calibrate decision threshold on the calibration split before evaluating the validation split.")
    parser.add_argument(
        "--calibration-dataset",
        type=str,
        default=None,
        help="Optional calibration JSON path (defaults to ragtruth_calibration_real.json when present).",
    )
    args = parser.parse_args()

    benchmarks_dir = backend_dir / "data" / "benchmarks"
    if args.dataset:
        dataset_path = Path(args.dataset)
        if not dataset_path.is_absolute() and not dataset_path.exists():
            dataset_path = backend_dir / dataset_path
    else:
        dataset_path = resolve_default_validation_dataset(benchmarks_dir)
        if dataset_path.name == "judge_validation_100.json":
            print(
                "NOTE: ragtruth_judge_validation_real.json not found; "
                "using judge_validation_100.json."
            )

    cal_path: Optional[Path] = None
    if args.calibration_dataset:
        cal_path = Path(args.calibration_dataset)
        if not cal_path.is_absolute() and not cal_path.exists():
            cal_path = backend_dir / cal_path
    elif args.calibrate and (benchmarks_dir / "ragtruth_calibration_real.json").exists():
        cal_path = benchmarks_dir / "ragtruth_calibration_real.json"

    out_path = Path(args.output) if args.output else None
    validate_nli_judge(
        dataset_path=dataset_path,
        decision_threshold=args.threshold,
        output_path=out_path,
        strict=args.strict,
        calibrate=args.calibrate,
        calibration_dataset_path=cal_path,
    )


if __name__ == "__main__":
    main()
