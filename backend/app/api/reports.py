"""API endpoints for exporting evaluation research data (CSV, JSON, Markdown)."""

import csv
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, Response
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.config import get_settings, resolve_backend_path
from app.database import get_db
from app.models.db_models import (
    Document,
    DocumentChunk,
    EvaluationResult,
    Experiment,
    QASession,
)

router = APIRouter(prefix="/reports", tags=["Reports"])
settings = get_settings()


def _sanitize_floats(obj: Any) -> Any:
    """Recursively sanitize float('-inf'), float('inf'), and float('nan') for strict JSON compliance."""
    if isinstance(obj, float):
        if math.isinf(obj):
            return 999999.0 if obj > 0 else -999999.0
        if math.isnan(obj):
            return 0.0
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_floats(v) for v in obj]
    return obj


@router.get("/export/csv")
async def export_sessions_csv(db: Session = Depends(get_db)):
    """Export all QA sessions along with computed evaluation metrics as a downloadable CSV."""
    sessions = db.query(QASession).order_by(QASession.session_time.desc()).all()

    output = io.StringIO()
    fieldnames = [
        "session_id",
        "session_time",
        "question",
        "standard_answer",
        "rag_answer",
        "standard_latency_ms",
        "rag_latency_ms",
        "top_k",
        "model_used",
        "embedding_model",
        "documents_used",
        "faithfulness",
        "hallucination_rate",
        "answer_relevance",
        "context_precision",
        "retrieval_precision",
        "answer_correctness",
        "rouge_l_f1",
        "bertscore_f1",
    ]

    writer = csv.DictWriter(output, fieldnames=fieldnames, quoting=csv.QUOTE_MINIMAL)
    writer.writeheader()

    for s in sessions:
        eval_map = {e.metric_name: e.metric_value for e in s.evaluations}

        row = {
            "session_id": s.id,
            "session_time": s.session_time.isoformat() if s.session_time else "",
            "question": s.question,
            "standard_answer": s.standard_answer or "",
            "rag_answer": s.rag_answer or "",
            "standard_latency_ms": s.standard_latency_ms,
            "rag_latency_ms": s.rag_latency_ms,
            "top_k": s.top_k,
            "model_used": s.model_used,
            "embedding_model": s.embedding_model,
            "documents_used": s.documents_used or "[]",
            "faithfulness": eval_map.get("faithfulness", ""),
            "hallucination_rate": eval_map.get("hallucination_rate", ""),
            "answer_relevance": eval_map.get("answer_relevance", ""),
            "context_precision": eval_map.get("context_precision", ""),
            "retrieval_precision": eval_map.get("retrieval_precision", ""),
            "answer_correctness": eval_map.get("answer_correctness", ""),
            "rouge_l_f1": eval_map.get("rouge_l_f1", ""),
            "bertscore_f1": eval_map.get("bertscore_f1", ""),
        }
        writer.writerow(row)

    csv_data = output.getvalue()
    filename = f"rag_evaluation_export_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv"

    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@router.get("/export/json")
async def export_data_json(db: Session = Depends(get_db)):
    """Export the entire evaluation database as structured JSON."""
    docs = db.query(Document).all()
    sessions = db.query(QASession).all()
    experiments = db.query(Experiment).all()

    payload = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "documents": [
            {
                "id": d.id,
                "filename": d.filename,
                "file_type": d.file_type,
                "file_size": d.file_size,
                "num_chunks": d.num_chunks,
                "upload_time": d.upload_time.isoformat(),
            }
            for d in docs
        ],
        "qa_sessions": [
            {
                "id": s.id,
                "question": s.question,
                "standard_answer": s.standard_answer,
                "rag_answer": s.rag_answer,
                "standard_latency_ms": s.standard_latency_ms,
                "rag_latency_ms": s.rag_latency_ms,
                "model_used": s.model_used,
                "top_k": s.top_k,
                "session_time": s.session_time.isoformat(),
                "metrics": {e.metric_name: e.metric_value for e in s.evaluations},
            }
            for s in sessions
        ],
        "experiments": [
            {
                "id": exp.id,
                "name": exp.name,
                "status": exp.status,
                "config": json.loads(exp.config_json or "{}"),
                "results": json.loads(exp.results_json or "{}") if exp.results_json else None,
                "created_at": exp.created_at.isoformat(),
                "completed_at": exp.completed_at.isoformat() if exp.completed_at else None,
            }
            for exp in experiments
        ],
    }

    clean_payload = _sanitize_floats(payload)
    filename = f"rag_evaluation_dump_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
    return Response(
        content=json.dumps(clean_payload, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@router.get("/report/text")
async def generate_research_report(db: Session = Depends(get_db)):
    """Generate a factual, provenance-tagged research report from live DB state and verified artifacts."""
    total_docs = db.query(Document).count()
    total_chunks = db.query(DocumentChunk).count()
    total_qa = db.query(QASession).count()
    total_exps = db.query(Experiment).count()

    avg_faith = db.query(func.avg(EvaluationResult.metric_value)).filter(EvaluationResult.metric_name == "faithfulness").scalar()
    avg_halluc = db.query(func.avg(EvaluationResult.metric_value)).filter(EvaluationResult.metric_name == "hallucination_rate").scalar()

    exp_dir = resolve_backend_path(settings.EXPERIMENTS_PATH)
    bench_dir = exp_dir.parent / "benchmarks"

    def _read_json(p: Path) -> Optional[Dict[str, Any]]:
        if not p.exists():
            return None
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    shared_corpus = _read_json(exp_dir / "shared_corpus_retrieval_results.json")
    if not shared_corpus:
        shared_corpus = _read_json(exp_dir / "shared_corpus_bm25_results.json")
    judge_val = _read_json(bench_dir / "judge_validation_report.json")
    if judge_val and not judge_val.get("benchmark_file", "").endswith("ragtruth_judge_fresh.json"):
        judge_val = None
    real_llm = _read_json(exp_dir / "real_benchmark_summary.json")
    sim_data = _read_json(exp_dir / "comprehensive_research_summary.json")

    timestamp_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    sections: List[str] = [
        "# Empirical Research Report: RAG Hallucination Evaluation & Mitigation",
        "",
        f"**Generated:** {timestamp_str}  ",
        f"**Database State:** {total_docs} documents, {total_chunks} chunks, {total_qa} QA sessions, {total_exps} experiment runs  ",
    ]
    if avg_faith is not None:
        sections.append(f"**Live DB Averages:** Faithfulness = `{float(avg_faith):.4f}`, Hallucination Rate = `{float(avg_halluc or 0.0):.4f}`  ")

    sections.extend(["", "---", "", "## 1. Shared-Corpus Retrieval Evaluation (Non-LLM Real Models)"])
    if shared_corpus and shared_corpus.get("results"):
        meta = shared_corpus.get("corpus_metadata", {})
        sections.extend([
            f"- **Strategies:** {', '.join(sorted({r['strategy'] for r in shared_corpus['results']}))}",
            f"- **Query ID filtering:** {meta.get('query_id_filtering')} | **Strict mode:** {shared_corpus.get('strict_mode')}",
            f"- **Scale:** {meta.get('query_count', 0)} queries across {meta.get('corpus_size', 0)} source docs ({meta.get('chunk_count', 0)} chunks)",
            "",
            "| K | Strategy | Recall@K | Precision@K | MRR@K | nDCG@K | HitRate@K | Latency (ms) |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
        ])
        for row in shared_corpus["results"]:
            sections.append(
                f"| {row['k']} | {row['strategy_name']} | {row['recall_at_k']:.4f} | {row['precision_at_k']:.4f} | "
                f"{row['mrr_at_k']:.4f} | {row['ndcg_at_k']:.4f} | {row['hit_rate_at_k']:.4f} | {row['avg_latency_ms']:.2f} |"
            )
    else:
        sections.append("- Not executed yet (`shared_corpus_retrieval_results.json` not found).")

    sections.extend(["", "---", "", "## 2. NLI Faithfulness Judge Validation"])
    if judge_val and judge_val.get("metrics"):
        jm = judge_val["metrics"]
        sections.extend([
            f"- **Validation Set:** `{judge_val.get('benchmark_file')}` (N = {judge_val.get('sample_size')}, threshold = `{judge_val.get('decision_threshold')}`, source = `{judge_val.get('threshold_source')}`)",
            f"- **Accuracy:** `{jm.get('accuracy', 0.0):.3f}` | **Macro F1:** `{jm.get('macro_f1', 0.0):.3f}` | **Cohen's Kappa:** `{jm.get('cohens_kappa', 0.0):.3f}` ({jm.get('cohens_kappa_interpretation', '')})",
        ])
    else:
        sections.append("- Not executed yet (`judge_validation_report.json` not found).")

    sections.extend(["", "---", "", "## 3. End-to-End LLM Benchmark"])
    if real_llm and real_llm.get("status") == "completed" and not (real_llm.get("fallback_status") or {}).get("llm_is_simulation", False):
        sections.extend([
            f"- **Backend / Model:** `{real_llm.get('controlled_settings', {}).get('llm_backend')}` / `{real_llm.get('controlled_settings', {}).get('llm_model')}`",
            f"- **Questions Evaluated:** {real_llm.get('total_questions_evaluated', 0)}",
            "",
            "| Condition | Gold Support Mean | Gold 95% CI | Context Faithfulness | Context 95% CI | McNemar p (Gold vs Baseline) |",
            "|---|---:|---|---:|---|---:|",
        ])
        for r in real_llm.get("condition_results", []):
            g_mean = r.get("gold_evidence_factual_support_mean", r.get("faithfulness_mean", 0.0))
            g_ci = r.get("gold_evidence_formatted_ci") or r.get("formatted_ci", "N/A")
            c_mean = r.get("retrieved_context_faithfulness_mean")
            c_str = f"{c_mean:.4f}" if c_mean is not None else "N/A (Closed-Book)"
            c_ci = r.get("retrieved_context_formatted_ci") or "N/A"
            sections.append(
                f"| {r['condition_name']} | {g_mean:.4f} | {g_ci} | {c_str} | {c_ci} | {r.get('mcnemar_p_value', 1.0):.4f} |"
            )
    else:
        sections.append("- **Pending External Credentials / Ollama Model:** No completed real external-LLM benchmark summary is available yet.")

    if sim_data:
        sections.extend([
            "",
            "---",
            "",
            "## 4. Offline Simulation Archive (`is_simulation = true`)",
            "- *Note: The entries in `comprehensive_research_summary.json` come from deterministic template simulation and do not represent live LLM behavior.*",
        ])

    report_md = "\n".join(sections) + "\n"
    return Response(
        content=report_md,
        media_type="text/markdown",
        headers={"Content-Disposition": "inline; filename=rag_evaluation_report.md"},
    )
