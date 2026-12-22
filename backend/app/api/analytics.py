"""API endpoints for system-wide performance analytics, hallucination trends, and model comparisons."""

import math
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, Query
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.db_models import (
    Document,
    DocumentChunk,
    EvaluationResult,
    Experiment,
    QASession,
)
from app.models.schemas import (
    AnalyticsSummary,
    MetricTimeSeriesResponse,
    ModelComparison,
    TimeSeriesPoint,
)

router = APIRouter(prefix="/analytics", tags=["Analytics"])


def _sanitize_floats(obj: Any) -> Any:
    """Recursively replace inf, -inf, and nan with JSON-compliant numbers."""
    if isinstance(obj, float):
        if math.isinf(obj):
            return -999999.0 if obj < 0 else 999999.0
        if math.isnan(obj):
            return 0.0
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_floats(v) for v in obj]
    return obj


@router.get("/summary", response_model=AnalyticsSummary)
async def get_analytics_summary(db: Session = Depends(get_db)):
    """Aggregate high-level system metrics, counts, and average evaluation scores."""
    total_docs = db.query(Document).count()
    total_chunks = db.query(DocumentChunk).count()
    total_qa = db.query(QASession).count()
    total_evals = db.query(EvaluationResult).count()
    total_exps = db.query(Experiment).count()

    # Latencies
    std_lat = (
        db.query(func.avg(QASession.standard_latency_ms))
        .filter(QASession.standard_latency_ms > 0)
        .scalar()
        or 0.0
    )
    rag_lat = (
        db.query(func.avg(QASession.rag_latency_ms))
        .filter(QASession.rag_latency_ms > 0)
        .scalar()
        or 0.0
    )

    def _get_metric_avg(name: str) -> float:
        val = (
            db.query(func.avg(EvaluationResult.metric_value))
            .filter(EvaluationResult.metric_name == name)
            .scalar()
        )
        return round(float(val), 4) if val is not None else 0.0

    return AnalyticsSummary(
        total_documents=total_docs,
        total_chunks=total_chunks,
        total_qa_sessions=total_qa,
        total_evaluations=total_evals,
        total_experiments=total_exps,
        avg_standard_latency_ms=round(float(std_lat), 2),
        avg_rag_latency_ms=round(float(rag_lat), 2),
        avg_faithfulness=_get_metric_avg("faithfulness"),
        avg_hallucination_rate=_get_metric_avg("hallucination_rate"),
        avg_answer_relevance=_get_metric_avg("answer_relevance"),
        avg_answer_correctness=_get_metric_avg("answer_correctness"),
    )


@router.get("/model-comparison", response_model=ModelComparison)
async def compare_models(db: Session = Depends(get_db)):
    """Compare performance and hallucination metrics grouped by model used."""
    # Find distinct models used in sessions
    models = [r[0] for r in db.query(QASession.model_used).distinct().all() if r[0]]

    comparison: List[Dict[str, Any]] = []

    for m in models:
        session_query = db.query(QASession).filter(QASession.model_used == m)
        count = session_query.count()

        avg_std_lat = (
            db.query(func.avg(QASession.standard_latency_ms))
            .filter(QASession.model_used == m, QASession.standard_latency_ms > 0)
            .scalar()
            or 0.0
        )
        avg_rag_lat = (
            db.query(func.avg(QASession.rag_latency_ms))
            .filter(QASession.model_used == m, QASession.rag_latency_ms > 0)
            .scalar()
            or 0.0
        )

        # Evaluations for this model's sessions
        session_ids = [s.id for s in session_query.all()]
        metric_averages: Dict[str, float] = {}

        if session_ids:
            eval_rows = (
                db.query(
                    EvaluationResult.metric_name,
                    func.avg(EvaluationResult.metric_value),
                )
                .filter(EvaluationResult.qa_session_id.in_(session_ids))
                .group_by(EvaluationResult.metric_name)
                .all()
            )
            for m_name, avg_v in eval_rows:
                metric_averages[m_name] = round(float(avg_v), 4)

        if ":" in m:
            parsed_backend, display_model = m.split(":", 1)
        else:
            parsed_backend, display_model = ("simulation" if "sim" in m.lower() else "configured"), m

        comparison.append({
            "model_name": display_model,
            "model": m,
            "backend": parsed_backend,
            "is_simulation": parsed_backend == "simulation",
            "session_count": count,
            "num_sessions": count,
            "avg_standard_latency_ms": round(float(avg_std_lat), 2),
            "avg_rag_latency_ms": round(float(avg_rag_lat), 2),
            "avg_latency_ms": round(float(avg_rag_lat or avg_std_lat), 2),
            "faithfulness": metric_averages.get("faithfulness", 0.0),
            "avg_faithfulness": metric_averages.get("faithfulness", 0.0),
            "hallucination_rate": metric_averages.get("hallucination_rate", 0.0),
            "answer_relevance": metric_averages.get("answer_relevance", 0.0),
            "avg_relevance": metric_averages.get("answer_relevance", 0.0),
            "answer_correctness": metric_averages.get("answer_correctness", 0.0),
        })

    return ModelComparison(models=comparison)


@router.get("/metrics-over-time", response_model=MetricTimeSeriesResponse)
async def get_metrics_over_time(
    metric_name: str = Query("faithfulness"),
    limit: int = Query(200, ge=1, le=1000),
    db: Session = Depends(get_db),
):
    """Retrieve chronological time series data points for an evaluation metric."""
    results = (
        db.query(EvaluationResult)
        .filter(EvaluationResult.metric_name == metric_name)
        .order_by(EvaluationResult.computed_at.asc())
        .limit(limit)
        .all()
    )

    points = [
        TimeSeriesPoint(
            timestamp=r.computed_at.isoformat(),
            value=round(float(r.metric_value), 4),
        )
        for r in results
    ]

    return MetricTimeSeriesResponse(metric_name=metric_name, points=points)


@router.get("/hallucination-trend", response_model=MetricTimeSeriesResponse)
async def get_hallucination_trend(
    limit: int = Query(200, ge=1, le=1000),
    db: Session = Depends(get_db),
):
    """Retrieve chronologically ordered hallucination rate measurements."""
    results = (
        db.query(EvaluationResult)
        .filter(EvaluationResult.metric_name == "hallucination_rate")
        .order_by(EvaluationResult.computed_at.asc())
        .limit(limit)
        .all()
    )

    points = [
        TimeSeriesPoint(
            timestamp=r.computed_at.isoformat(),
            value=round(float(r.metric_value), 4),
        )
        for r in results
    ]

    return MetricTimeSeriesResponse(metric_name="hallucination_rate", points=points)


def _load_json_if_exists(path: Any) -> Optional[Dict[str, Any]]:
    import json
    from pathlib import Path

    p = Path(path)
    if not p.exists():
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            return _sanitize_floats(json.load(f))
    except Exception:
        return None


@router.get("/hallucination-taxonomy")
async def get_hallucination_taxonomy(db: Session = Depends(get_db)):
    """Retrieve fine-grained error taxonomy breakdown from completed experiments (or simulation if clearly flagged)."""
    from app.config import get_settings, resolve_backend_path

    settings = get_settings()
    exp_dir = resolve_backend_path(settings.EXPERIMENTS_PATH)

    real_summary = _load_json_if_exists(exp_dir / "real_benchmark_summary.json")
    sim_summary = _load_json_if_exists(exp_dir / "comprehensive_research_summary.json")

    taxonomy_counts: Dict[str, float] = {
        "intrinsic_contradiction": 0.0,
        "extrinsic_extrapolation": 0.0,
        "entity_fabulation": 0.0,
        "cross_chunk_confusion": 0.0,
        "refusal_failure": 0.0,
    }
    provenance = "none"
    is_simulation = False

    if real_summary and real_summary.get("status") == "completed" and not (
        real_summary.get("fallback_status") or {}
    ).get("llm_is_simulation", False):
        acc: Dict[str, List[float]] = {}
        for cond in real_summary.get("condition_results", []):
            tax = cond.get("error_taxonomy", {})
            for k, v in tax.items():
                acc.setdefault(k, []).append(float(v))
        if acc:
            taxonomy_counts = {k: round(float(sum(vals) / len(vals)), 4) for k, vals in acc.items()}
            provenance = "real_llm_experiment"
            is_simulation = False
    elif sim_summary:
        acc = {}
        for study in sim_summary.values():
            if not isinstance(study, dict):
                continue
            for cond in study.get("conditions", []):
                tax = cond.get("error_taxonomy", {})
                for k, v in tax.items():
                    acc.setdefault(k, []).append(float(v))
        if acc:
            taxonomy_counts = {k: round(float(sum(vals) / len(vals)), 4) for k, vals in acc.items()}
            provenance = "offline_simulation"
            is_simulation = True

    return {
        "status": "success" if provenance != "none" else "no_data",
        "provenance": provenance,
        "is_simulation": is_simulation,
        "taxonomy": taxonomy_counts,
        "descriptions": {
            "intrinsic_contradiction": "Directly contradicts explicit facts in retrieved context",
            "extrinsic_extrapolation": "Introduces ungrounded assertions not mentioned in context",
            "entity_fabulation": "Fabricated names, dates, metrics, or non-existent identifiers",
            "cross_chunk_confusion": "Erroneously combining subjects/predicates across distinct chunks",
            "refusal_failure": "Failing to abstain when context is uninformative/irrelevant",
        },
    }


@router.get("/research-findings")
async def get_research_findings():
    """Retrieve available experimental findings, strictly separating real non-LLM / LLM results from offline simulations."""
    from app.config import get_settings, resolve_backend_path

    settings = get_settings()
    exp_dir = resolve_backend_path(settings.EXPERIMENTS_PATH)

    shared_corpus_data = _load_json_if_exists(exp_dir / "shared_corpus_retrieval_results.json")
    if not shared_corpus_data:
        shared_corpus_data = _load_json_if_exists(exp_dir / "shared_corpus_bm25_results.json")
    real_llm_data = _load_json_if_exists(exp_dir / "real_benchmark_summary.json")
    sim_data = _load_json_if_exists(exp_dir / "comprehensive_research_summary.json")

    real_llm_completed = bool(
        real_llm_data
        and real_llm_data.get("status") == "completed"
        and not (real_llm_data.get("fallback_status") or {}).get("llm_is_simulation", False)
    )

    answers: Dict[str, Any] = {}
    if shared_corpus_data and shared_corpus_data.get("results"):
        k5_rows = [r for r in shared_corpus_data["results"] if r.get("k") == 5]
        best_recall_row = max(k5_rows, key=lambda r: r.get("recall_at_k", 0.0), default=None)
        best_mrr_row = max(k5_rows, key=lambda r: r.get("mrr_at_k", 0.0), default=None)
        answers["shared_corpus_retrieval"] = {
            "question": "Which retrieval strategy ranks gold evidence highest in a shared un-filtered corpus (K=5)?",
            "provenance": "sparse_only" if not shared_corpus_data.get("embedding_metadata") else "retrieval_evaluation",
            "is_simulation": False,
            "conclusion": (
                f"Across N={shared_corpus_data.get('corpus_metadata', {}).get('query_count', 0)} held-out queries "
                f"and {shared_corpus_data.get('corpus_metadata', {}).get('chunk_count', 0)} shared chunks without question_id filtering: "
                f"among the {len(k5_rows)} evaluated strategies, highest Recall@5 was {best_recall_row['strategy_name']} ({best_recall_row['recall_at_k']:.4f}), "
                f"while highest MRR@5 was {best_mrr_row['strategy_name']} ({best_mrr_row['mrr_at_k']:.4f})."
                if best_recall_row and best_mrr_row
                else "Shared-corpus retrieval results loaded."
            ),
        }
    else:
        answers["shared_corpus_retrieval"] = {
            "question": "Which retrieval strategy ranks gold evidence highest in a shared un-filtered corpus?",
            "provenance": "not_run",
            "is_simulation": False,
            "conclusion": "Shared-corpus retrieval evaluation has not been executed yet.",
        }

    answers["real_llm_comparison"] = {
        "question": "How do closed-book vs BM25/Dense/Hybrid/Reranked RAG affect faithfulness under a live real LLM?",
        "provenance": "real_llm_experiment" if real_llm_completed else "pending_provider_credentials",
        "is_simulation": False,
        "status": "completed" if real_llm_completed else "unavailable",
        "conclusion": (
            f"Completed LLM run across {real_llm_data.get('total_questions_evaluated', 0)} questions."
            if real_llm_completed
            else "Run run_real_experiment.py --strict with a local or hosted model to generate a comparison."
        ),
    }

    if sim_data:
        answers["offline_simulation_archive"] = {
            "question": "What patterns were explored in the offline deterministic simulation archive?",
            "provenance": "offline_simulation",
            "is_simulation": True,
            "conclusion": "Offline simulation archive exists in comprehensive_research_summary.json. Simulation metrics must not be interpreted as real LLM performance.",
        }

    return {
        "status": "success",
        "has_real_llm_results": real_llm_completed,
        "has_shared_corpus_retrieval": bool(shared_corpus_data),
        "has_simulation_archive": bool(sim_data),
        "shared_corpus_retrieval": shared_corpus_data,
        "real_llm_summary": real_llm_data if real_llm_completed else None,
        "simulation_summary": sim_data,
        "answers": answers,
    }
