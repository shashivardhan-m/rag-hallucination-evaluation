"""Regressions for data isolation, validation leakage and benchmark provenance."""
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.config import get_settings
from app.core.shared_corpus import build_shared_corpus_benchmark
from app.main import app
from scripts import validate_judge

DATA = Path(__file__).resolve().parents[1] / "data" / "benchmarks"


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf8"))


def test_workspace_boundary(monkeypatch):
    settings = get_settings()
    remote = TestClient(app, base_url="https://research.example", client=("192.0.2.1", 12345))
    local = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 12345))
    monkeypatch.setattr(settings, "WORKSPACE_PASSWORD", "")
    monkeypatch.setattr(settings, "LOCAL_DEVELOPMENT", False)
    assert remote.get("/health").json() == {"status": "healthy"}
    assert local.get("/api/settings/").status_code == 403
    monkeypatch.setattr(settings, "LOCAL_DEVELOPMENT", True)
    assert remote.get("/api/settings/").status_code == 403
    assert local.get("/api/settings/").status_code == 200
    monkeypatch.setattr(settings, "WORKSPACE_PASSWORD", "test-workspace-password")
    for path in ("/api/documents/", "/api/documents/1/chunks", "/api/qa/sessions",
                 "/api/retrieval/search", "/api/reports/export/json", "/api/settings/",
                 "/api/health", "/uploads/report.txt"):
        assert remote.get(path).status_code == 401
    assert local.get("/api/settings/").status_code == 401
    assert remote.get("/api/settings/", auth=("researcher", "wrong")).status_code == 401
    auth = ("researcher", settings.WORKSPACE_PASSWORD)
    assert remote.get("/api/settings/", auth=auth).status_code == 200
    assert remote.get("/uploads/report.txt", auth=auth).status_code == 404
    assert remote.patch("/api/settings/", auth=auth, json={"top_k": 4},
                        headers={"Origin": "https://other.example"}).status_code == 403


@pytest.mark.parametrize("bad", [
    {"retrieval_mode": "wrong"}, {"chunk_size": 128, "chunk_overlap": 128},
    {"default_llm_backend": "invalid"}, {"embedding_model": "   "},
])
def test_failed_patch_is_atomic(monkeypatch, bad):
    settings = get_settings()
    monkeypatch.setattr(settings, "WORKSPACE_PASSWORD", "testing")
    before = settings.model_dump()
    payload = {"debug": not settings.DEBUG, "top_k": 37, "llm_model": "changed", **bad}
    res = TestClient(app).patch("/api/settings/", json=payload, auth=("researcher", "testing"))
    assert res.status_code == 400
    assert settings.model_dump() == before


def test_fresh_holdout_and_extended_retrieval():
    fresh = read("ragtruth_judge_fresh.json")
    assert validate_judge.resolve_default_validation_dataset(DATA).name == "ragtruth_judge_fresh.json"
    assert len(fresh) == len({r["id"] for r in fresh}) == 100
    assert len({" ".join(r["question"].lower().split()) for r in fresh}) == 100
    assert sum(r["human_ground_truth"] for r in fresh) == 50
    for name in ("judge_validation_report_baseline.json", "judge_validation_report_v2_50item.json"):
        historical = read(name)["detailed_evaluations"]
        assert {r["id"] for r in historical}.isdisjoint(r["id"] for r in fresh)
        audit = read("extension_sources.json")["historical_overlap"][name]
        assert len(audit["reused_response_ids"]) == 15
        assert audit["reused_question_count"] == 25
    files = ["ragtruth_qa_real.json", "halueval_qa_real.json", "ragtruth_calibration_real.json",
             "ragtruth_judge_validation_real.json"]
    assert validate_judge.verify_no_test_overlap(fresh, [DATA / f for f in files])["is_disjoint"]
    corpus = build_shared_corpus_benchmark(read(files[0]) + read(files[1]),
        exclusion_items=fresh + read(files[2]) + read(files[3]) + read("judge_validation_100.json"),
        sourced_distractors=read("halueval_distractors.json"), max_queries=2)
    assert len(corpus.queries) == 2
    assert len(corpus.corpus_chunks) == 2000
    assert corpus.metadata["sourced_distractor_count"] == 1550


def test_reranker_candidate_budget_and_sparse_cache(monkeypatch):
    from unittest.mock import Mock
    from app.core import retriever as module

    store = Mock()
    store.get_all_chunks.return_value = [
        {"id": str(i), "content": f"example {i}"} for i in range(20)
    ]
    scorer = Mock()
    scorer.rerank.side_effect = lambda query, chunks, top_n: chunks[:top_n]
    retriever = module.Retriever(vector_store=store, reranker=scorer)
    factory = Mock(wraps=module.BM25Okapi)
    monkeypatch.setattr(module, "BM25Okapi", factory)
    for budget in (1, 2, 3):
        results = retriever.retrieve("example", top_k=5, mode="bm25", use_reranking=True,
                                     rerank_multiplier=budget)
        assert len(results) == 5
        assert len(scorer.rerank.call_args.kwargs["chunks"]) == 5 * budget
    assert factory.call_count == 1
    store.get_all_chunks.return_value[0]["content"] = "Edited document"
    retriever.retrieve("edited", mode="bm25")
    assert factory.call_count == 2


def test_upload_and_pagination_bounds(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "WORKSPACE_PASSWORD", "testing")
    client = TestClient(app)
    auth = ("researcher", "testing")
    for params in ("page=0", "page_size=0", "page_size=201"):
        response = client.get(f"/api/documents/missing/chunks?{params}", auth=auth)
        assert response.status_code == 422
    for data in ({"chunk_size": 8193}, {"chunk_size": 8192, "chunk_overlap": 4097}):
        response = client.post("/api/documents/upload", auth=auth,
                               files={"file": ("bounds.txt", b"sample", "text/plain")}, data=data)
        assert response.status_code == 400
