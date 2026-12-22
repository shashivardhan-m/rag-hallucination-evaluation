"""Tests covering Phase 2 (shared-corpus retrieval), Phase 3 (3-way splits & validation),
Phase 4 (LLM timeouts, retries, API error propagation, validation), and Phase 5 (5-way comparison).
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.config import get_settings
from app.core import llm_client as llm_mod
from app.core.llm_client import LLMClient, LLMProviderError
from app.core.rag_pipeline import RAGPipeline
from app.core.shared_corpus import build_shared_corpus_benchmark, evaluate_shared_corpus_retrieval
from app.core.vector_store import FAISSVectorStore
from app.main import app


client = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000))


@pytest.fixture(autouse=True)
def local_workspace(monkeypatch):
    from app.config import get_settings
    monkeypatch.setattr(get_settings(), "LOCAL_DEVELOPMENT", True)
    monkeypatch.setattr(get_settings(), "WORKSPACE_PASSWORD", "")
BENCHMARK_DIR = Path(__file__).resolve().parent.parent / "data" / "benchmarks"


def test_historical_judge_reports_preserved_and_splits_disjoint():
    """Verify baseline and 50-item post-fix reports are preserved and 3-way splits are disjoint."""
    baseline = BENCHMARK_DIR / "judge_validation_report_baseline.json"
    v2_50 = BENCHMARK_DIR / "judge_validation_report_v2_50item.json"
    cal_file = BENCHMARK_DIR / "ragtruth_calibration_real.json"
    val_file = BENCHMARK_DIR / "ragtruth_judge_validation_real.json"
    test_rag = BENCHMARK_DIR / "ragtruth_qa_real.json"
    test_halu = BENCHMARK_DIR / "halueval_qa_real.json"

    assert baseline.exists(), "Baseline 56% report must remain preserved."
    assert v2_50.exists(), "Post-fix 50-item 88% report must remain preserved."

    base_data = json.loads(baseline.read_text(encoding="utf-8"))
    assert base_data["metrics"]["accuracy"] < 0.65

    for p in (cal_file, val_file, test_rag, test_halu):
        assert p.exists(), f"Missing benchmark split file: {p}"

    cal_items = json.loads(cal_file.read_text(encoding="utf-8"))
    val_items = json.loads(val_file.read_text(encoding="utf-8"))
    test_items = json.loads(test_rag.read_text(encoding="utf-8"))

    assert len(cal_items) == 25
    assert len(val_items) == 25
    assert len(test_items) == 100

    cal_ids = {it["id"] for it in cal_items}
    val_ids = {it["id"] for it in val_items}
    test_ids = {it["id"] for it in test_items}
    assert cal_ids.isdisjoint(val_ids)
    assert cal_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    cal_qs = {" ".join(it["question"].lower().split()) for it in cal_items}
    val_qs = {" ".join(it["question"].lower().split()) for it in val_items}
    test_qs = {" ".join(it["question"].lower().split()) for it in test_items}
    assert cal_qs.isdisjoint(val_qs)
    assert cal_qs.isdisjoint(test_qs)
    assert val_qs.isdisjoint(test_qs)


def test_shared_corpus_build_dedup_and_evaluation():
    """Verify deterministic shared corpus construction (dedup, provenance) and 4-strategy retrieval."""
    shared_passage = "FAISS IndexFlatIP performs exact inner product similarity search over unit vectors."
    items = [
        {
            "id": "r-1",
            "question": "How does FAISS IndexFlatIP compute similarity?",
            "gold_context": [shared_passage],
            "ground_truth_answer": "Exact inner product similarity.",
            "benchmark": "RAGTruth",
            "split": "held_out_test",
        },
        {
            "id": "r-2",
            "question": "What does BM25 measure?",
            "gold_context": ["BM25 scores sparse lexical term frequency and inverse document frequency."],
            "ground_truth_answer": "Lexical term overlap.",
            "benchmark": "RAGTruth",
            "split": "held_out_test",
        },
        {
            "id": "h-1",
            "question": "What is the role of IndexFlatIP in vector lookup?",
            "gold_context": [shared_passage],  # intentional duplicate across items
            "ground_truth_answer": "Exact inner product vector search.",
            "benchmark": "HaluEval",
            "split": "held_out_test",
        },
        {
            "id": "h-leak",
            "question": "What is a leaked validation question?",
            "gold_context": ["Should be excluded."],
            "ground_truth_answer": "Excluded.",
            "benchmark": "HaluEval",
            "split": "validation",
        },
    ]
    excl_items = [{"id": "h-leak", "question": "What is a leaked validation question?"}]

    # Fail-closed leakage guard must reject overlapping IDs/questions
    with pytest.raises(ValueError, match="Leakage detected"):
        build_shared_corpus_benchmark(
            benchmark_items=items,
            exclusion_items=excl_items,
            seed=42,
        )

    clean_items = [it for it in items if it["id"] != "h-leak"]
    corpus = build_shared_corpus_benchmark(
        benchmark_items=clean_items,
        exclusion_items=excl_items,
        seed=42,
    )
    # Duplicate passage across r-1 and h-1 must be deduplicated into 1 chunk mapped to both queries
    assert corpus.metadata["duplicate_passages_deduplicated"] >= 1
    assert corpus.metadata["query_id_filtering"] is False
    assert corpus.metadata["provenance_breakdown"]["synthetic_chunks"] == 0
    assert corpus.metadata["provenance_breakdown"]["sourced_chunks"] == len(corpus.corpus_chunks)
    assert corpus.metadata["leakage_verification"]["is_disjoint"] is True

    # Mock deterministic embeddings and reranker for fast unit verification
    class _FakeEM:
        def get_embeddings(self, texts, strict=False, **kwargs):
            vecs = []
            for t in texts:
                tl = t.lower()
                v = np.array([
                    1.0 if "faiss" in tl or "indexflatip" in tl else 0.0,
                    1.0 if "bm25" in tl or "lexical" in tl else 0.0,
                    0.1,
                ], dtype=np.float32)
                v = v / (np.linalg.norm(v) + 1e-8)
                vecs.append(v)
            return np.vstack(vecs)

        def get_embedding(self, text, strict=False):
            return self.get_embeddings([text])[0]

        def get_query_embedding(self, text, strict=False):
            return self.get_embeddings([text])[0]

        def get_metadata(self, **kwargs):
            return {"model_name": "fake-emb", "implementation": "test", "is_fallback": False}

    class _FakeRR:
        def rerank(self, query, chunks, top_n=5, top_k=None, strict=False):
            ql = query.lower()
            limit = top_n if top_k is None else top_k
            scored = []
            for c in chunks:
                score = 1.0 if any(w in c.get("content", "").lower() for w in ql.split() if len(w) > 3) else 0.1
                cc = dict(c)
                cc["rerank_score"] = score
                cc["score"] = score
                scored.append(cc)
            scored.sort(key=lambda x: x["score"], reverse=True)
            return scored[:limit]

        def get_metadata(self, **kwargs):
            return {"model_name": "fake-rr", "implementation": "test", "is_fallback": False}

    summary = evaluate_shared_corpus_retrieval(
        corpus_benchmark=corpus,
        k_values=[1, 3],
        strict=False,
        n_bootstraps=50,
        embedding_manager=_FakeEM(),
        reranker=_FakeRR(),
    )
    assert summary["is_simulation"] is False
    assert summary["corpus_metadata"]["query_id_filtering"] is False
    strategies = {row["strategy"] for row in summary["results"]}
    assert strategies == {"bm25", "dense", "hybrid", "hybrid_rerank"}


def test_llm_client_bounded_retries_and_no_retry_on_auth(monkeypatch):
    """Transient timeouts retry up to max_retries; auth/missing creds fail immediately."""
    monkeypatch.setattr(llm_mod.time, "sleep", lambda _s: None)

    attempts = {"count": 0}
    fake_groq_mod = types.ModuleType("groq")

    class _FlakyGroq:
        def __init__(self, api_key, timeout=60.0, max_retries=0):
            self.api_key = api_key
            self.timeout = timeout
            self.chat = self
            self.completions = self

        def create(self, **kwargs):
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise TimeoutError("Temporary read timeout")
            msg = types.SimpleNamespace(content="Recovered after two transient timeouts.")
            choice = types.SimpleNamespace(message=msg)
            usage = types.SimpleNamespace(prompt_tokens=10, completion_tokens=6, total_tokens=16)
            return types.SimpleNamespace(choices=[choice], usage=usage)

    fake_groq_mod.Groq = _FlakyGroq
    monkeypatch.setitem(sys.modules, "groq", fake_groq_mod)

    client_ok = LLMClient(backend="groq", model="llama3-8b-8192", api_key="k", max_retries=2, timeout=5.0)
    ans, _lat = client_ok.generate("Hi")
    assert "Recovered" in ans
    assert attempts["count"] == 3

    # Missing credentials must not retry and must raise immediately
    client_no_key = LLMClient(backend="groq", model="llama3-8b-8192", api_key="", max_retries=3)
    with pytest.raises(LLMProviderError) as err:
        client_no_key.generate("Hi")
    assert err.value.error_status == "missing_credentials"


def test_rag_pipeline_resolves_settings_credentials_per_backend(monkeypatch):
    """RAGPipeline._resolve_client must resolve credentials from Settings when switching backend."""
    monkeypatch.setattr(get_settings(), "OPENAI_API_KEY", "sk-fresh-openai-key")
    pipeline = RAGPipeline(llm_client=LLMClient(backend="simulation", model="sim"))
    resolved = pipeline._resolve_client({"backend": "openai", "model": "gpt-4o-mini"})
    assert resolved.backend == "openai"
    assert resolved.api_key == "sk-fresh-openai-key"


def test_qa_endpoint_returns_http_error_instead_of_fake_answer(monkeypatch):
    """/api/qa/ask must return 5xx/4xx HTTP error on missing credentials instead of saving fake answer."""
    before_res = client.get("/api/qa/sessions").json()["total"]
    monkeypatch.setattr(get_settings(), "GROQ_API_KEY", "")

    res = client.post(
        "/api/qa/ask",
        json={
            "question": "What is FAISS?",
            "llm_backend": "groq",
            "llm_model": "llama3-8b-8192",
            "run_standard": True,
            "run_rag": False,
        },
    )
    assert res.status_code == 503
    after_res = client.get("/api/qa/sessions").json()["total"]
    assert after_res == before_res, "Failed QA calls must not persist bogus QASession rows."


def test_settings_and_documents_validation_zero_overlap_and_sanitization():
    """Verify chunk_overlap=0 preservation, invalid overlap rejection, and filename sanitization."""
    # Patch chunk_overlap=0 via alias
    patch_res = client.patch(
        "/api/settings",
        json={
            "chunk_size": 256,
            "chunk_overlap": 0,
            "retrieval_mode": "bm25",
            "use_reranking": True,
        },
    )
    assert patch_res.status_code == 200
    pdata = patch_res.json()
    assert pdata["default_chunk_overlap"] == 0
    assert pdata["retrieval_mode"] == "bm25"
    assert pdata["use_reranking"] is True

    # Invalid chunk_overlap >= chunk_size rejected
    bad_patch = client.patch("/api/settings", json={"chunk_size": 128, "chunk_overlap": 128})
    assert bad_patch.status_code == 400

    # Reset settings defaults cleanly
    client.patch(
        "/api/settings",
        json={"chunk_size": 512, "chunk_overlap": 128, "retrieval_mode": "semantic", "use_reranking": False},
    )

    # Path traversal filename sanitized + chunk_overlap=0 honored on upload
    up_res = client.post(
        "/api/documents/upload",
        files={"file": ("../../traversal_test.txt", b"FAISS enables dense similarity search efficiently across vectors.", "text/plain")},
        data={"chunk_size": "128", "chunk_overlap": "0"},
    )
    assert up_res.status_code == 201
    up_data = up_res.json()
    assert up_data["filename"] == "traversal_test.txt"
    doc_id = up_data["id"]

    # Bad overlap on upload rejected
    bad_up = client.post(
        "/api/documents/upload",
        files={"file": ("bad.txt", b"Some text", "text/plain")},
        data={"chunk_size": "100", "chunk_overlap": "100"},
    )
    assert bad_up.status_code == 400

    client.delete(f"/api/documents/{doc_id}")


def test_analytics_and_reports_do_not_present_simulation_as_real_llm():
    """Verify analytics research-findings & report/text separate real evidence from simulation."""
    findings = client.get("/api/analytics/research-findings")
    assert findings.status_code == 200
    fdata = findings.json()
    assert "has_real_llm_results" in fdata
    if not fdata["has_real_llm_results"]:
        assert fdata["answers"]["real_llm_comparison"]["status"] == "unavailable"
    if fdata.get("has_simulation_archive"):
        assert fdata["answers"]["offline_simulation_archive"]["is_simulation"] is True

    rep = client.get("/api/reports/report/text")
    assert rep.status_code == 200
    assert "Offline Simulation Archive" in rep.text or "Pending External Credentials" in rep.text


def test_fair_five_way_comparison_and_empty_retrieval(tmp_path: Path, monkeypatch):
    """Verify Phase 5 runner executes 5-way comparison including bm25_rag_k5 in shared_corpus mode."""
    import scripts.run_real_experiment as runner

    assert any(c[0] == "bm25_rag_k5" and c[3] == "bm25" for c in runner.CONDITIONS)

    rag_f = tmp_path / "rag.json"
    halu_f = tmp_path / "halu.json"
    out_d = tmp_path / "out"

    rag_f.write_text(
        json.dumps([
            {
                "id": "q-fair-1",
                "question": "Which algorithm computes exact inner product?",
                "gold_context": ["FAISS IndexFlatIP computes the exact inner product across dense vectors."],
                "ground_truth_answer": "FAISS IndexFlatIP computes the exact inner product.",
                "benchmark": "RAGTruth",
                "split": "held_out_test",
            }
        ]),
        encoding="utf-8",
    )
    halu_f.write_text(
        json.dumps([
            {
                "id": "q-fair-2",
                "question": "How does BM25 score terms?",
                "gold_context": ["BM25 weights query term frequency with inverse document frequency saturation."],
                "ground_truth_answer": "BM25 weights term frequency and inverse document frequency.",
                "benchmark": "HaluEval",
                "split": "held_out_test",
            }
        ]),
        encoding="utf-8",
    )

    fake_groq_mod = types.ModuleType("groq")

    class _MockGroq:
        def __init__(self, api_key, timeout=60.0, max_retries=0):
            self.chat = self
            self.completions = self

        def create(self, **kwargs):
            content = "FAISS IndexFlatIP computes exact inner product similarity across vectors."
            msg = types.SimpleNamespace(content=content)
            choice = types.SimpleNamespace(message=msg)
            usage = types.SimpleNamespace(prompt_tokens=25, completion_tokens=12, total_tokens=37)
            return types.SimpleNamespace(choices=[choice], usage=usage)

    fake_groq_mod.Groq = _MockGroq
    monkeypatch.setitem(sys.modules, "groq", fake_groq_mod)
    monkeypatch.setattr(get_settings(), "GROQ_API_KEY", "test-key")

    subset_conditions = [
        ("unaugmented_baseline", "Unaugmented Baseline (Closed-Book)", 0, "semantic", False),
        ("dense_rag_k5", "Dense RAG (K=5)", 5, "semantic", False),
        ("bm25_rag_k5", "BM25 RAG (K=5)", 5, "bm25", False),
        ("hybrid_rag_k5", "Hybrid RAG (Dense+BM25, K=5)", 5, "hybrid", False),
        ("hybrid_reranker_k5", "Hybrid RAG + Cross-Encoder (K=5)", 5, "hybrid", True),
    ]

    summary = runner.run_experiment_suite(
        ragtruth_path=rag_f,
        halueval_path=halu_f,
        output_dir=out_d,
        backend="groq",
        model="llama3-8b-8192",
        max_items=2,
        seed=42,
        n_bootstraps=50,
        use_cache=False,
        strict=True,
        retrieval_scope="shared_corpus",
        conditions=subset_conditions,
    )

    assert summary["status"] == "completed"
    assert summary["retrieval_scope"] == "shared_corpus"
    assert summary["controlled_settings"]["question_isolation"] is False
    cond_keys = [c["condition"] for c in summary["condition_results"]]
    assert cond_keys == [c[0] for c in subset_conditions]
    for cond in summary["condition_results"]:
        assert "unsupported_claim_rate" in cond
        assert "answer_relevance_mean" in cond
        assert "avg_latency_ms" in cond
        assert cond["total_tokens"] > 0

    # Empty retrieval safety check on an empty vector store
    empty_store = FAISSVectorStore.create_isolated()
    assert empty_store.get_stats()["total_documents"] == 0
    assert empty_store.search(np.zeros(768, dtype=np.float32), top_k=5) == []


def test_unsupported_claim_rate_and_simulation_session_tagging():
    """Verify unsupported_claim_rate reflects claim status and simulation sessions are tagged."""
    import scripts.run_real_experiment as runner
    from app.core.evaluator import get_evaluator

    evaluator = get_evaluator()
    class _StubPipeline:
        def answer_standard(self, question, model_config=None):
            from app.models.schemas import AnswerResult
            return AnswerResult(
                answer="Paris was founded in 1999 by astronauts on Mars.",
                latency_ms=1.0,
                model="stub-model",
                backend="groq",
                retrieved_chunks=None,
                token_usage={"prompt_tokens": 5, "completion_tokens": 8, "total_tokens": 13},
            )

    res = runner.run_condition(
        rag_pipeline=_StubPipeline(),
        evaluator=evaluator,
        condition=("unaugmented_baseline", "Unaugmented Baseline (Closed-Book)", 0, "semantic", False),
        question_id="q-unsup-1",
        question="What is the capital of France?",
        reference="Paris is the capital of France.",
        gold_context=["France is a country in Western Europe whose capital is Paris."],
        model_config={"backend": "groq", "model": "stub-model", "temperature": 0.0, "max_tokens": 64},
        strict=True,
    )
    assert res["unsupported_claim_rate"] > 0.0

    # Simulation QA session must be tagged as backend='simulation' in model comparison
    sim_qa = client.post(
        "/api/qa/ask",
        json={
            "question": "What is FAISS?",
            "llm_backend": "simulation",
            "llm_model": "llama3-8b-8192",
            "run_standard": True,
            "run_rag": False,
        },
    )
    assert sim_qa.status_code == 200
    comp = client.get("/api/analytics/model-comparison").json()["models"]
    sim_rows = [m for m in comp if m["model"] == "simulation:llama3-8b-8192"]
    assert sim_rows, f"Expected simulation:llama3-8b-8192 in model comparison, got {comp}"
    assert sim_rows[0]["backend"] == "simulation"
    assert sim_rows[0]["is_simulation"] is True


def test_separated_gold_support_vs_retrieved_context_faithfulness():
    """Verify independent Gold-Evidence Factual Support vs Retrieved-Context Faithfulness across all 5 cases."""
    from app.core.evaluator import get_evaluator

    ev = get_evaluator(strict_mode=True)
    gold = ["Remdesivir is metabolized into its active nucleoside triphosphate form GS-443902."]
    distractor_retrieved = ["Raft is a consensus algorithm designed as an alternative to Paxos."]

    # 1. Answer supported by gold evidence, NOT supported by retrieved context
    ans_gold_only = "Remdesivir is metabolized into its active form GS-443902."
    res_gold_only = ev.evaluate_answer_against_evidence(
        question="What is Remdesivir metabolized into?",
        answer=ans_gold_only,
        evidence_chunks=gold,
        retrieved_chunks=distractor_retrieved,
        retrieved_ids=["dist-0"],
        relevant_ids=["gold-0"],
        strict=True,
        is_rag_condition=True,
    )
    assert res_gold_only["metrics"]["gold_evidence_factual_support"] == 1.0
    assert res_gold_only["metrics"]["retrieved_context_faithfulness"] == 0.0
    assert res_gold_only["details"]["gold_evidence_basis"] == "gold_evidence"
    assert res_gold_only["details"]["retrieved_context_evidence_basis"] == "retrieved_context"
    assert res_gold_only["details"]["retrieved_context_status"] == "evaluated"

    # 2. Answer supported by BOTH gold evidence and retrieved context
    res_both = ev.evaluate_answer_against_evidence(
        question="What is Remdesivir metabolized into?",
        answer=ans_gold_only,
        evidence_chunks=gold,
        retrieved_chunks=gold,
        retrieved_ids=["gold-0"],
        relevant_ids=["gold-0"],
        strict=True,
        is_rag_condition=True,
    )
    assert res_both["metrics"]["gold_evidence_factual_support"] == 1.0
    assert res_both["metrics"]["retrieved_context_faithfulness"] == 1.0

    # 3. Answer unsupported by BOTH gold evidence and retrieved context
    ans_neither = "Remdesivir is a synthetic polymer discovered in Antarctica in 1812."
    res_neither = ev.evaluate_answer_against_evidence(
        question="What is Remdesivir metabolized into?",
        answer=ans_neither,
        evidence_chunks=gold,
        retrieved_chunks=gold,
        retrieved_ids=["gold-0"],
        relevant_ids=["gold-0"],
        strict=True,
        is_rag_condition=True,
    )
    assert res_neither["metrics"]["gold_evidence_factual_support"] == 0.0
    assert res_neither["metrics"]["retrieved_context_faithfulness"] == 0.0

    # 4. Empty retrieved context for a RAG condition (must NOT substitute gold evidence)
    res_empty_ret = ev.evaluate_answer_against_evidence(
        question="What is Remdesivir metabolized into?",
        answer=ans_gold_only,
        evidence_chunks=gold,
        retrieved_chunks=[],
        retrieved_ids=[],
        relevant_ids=["gold-0"],
        strict=True,
        is_rag_condition=True,
    )
    assert res_empty_ret["metrics"]["gold_evidence_factual_support"] == 1.0
    assert res_empty_ret["metrics"]["retrieved_context_faithfulness"] == 0.0
    assert res_empty_ret["details"]["retrieved_context_status"] == "empty_retrieval"
    assert res_empty_ret["details"]["retrieved_context_evidence_basis"] == "empty_retrieved_context"

    # 5. Closed-book baseline: retrieved-context faithfulness must be N/A (not invented)
    res_closed = ev.evaluate_answer_against_evidence(
        question="What is Remdesivir metabolized into?",
        answer=ans_gold_only,
        evidence_chunks=gold,
        retrieved_chunks=None,
        retrieved_ids=None,
        relevant_ids=["gold-0"],
        strict=True,
        is_rag_condition=False,
    )
    assert res_closed["metrics"]["gold_evidence_factual_support"] == 1.0
    assert "retrieved_context_faithfulness" not in res_closed["metrics"]
    assert "context_faithfulness" not in res_closed["metrics"]
    assert res_closed["details"]["retrieved_context_applicable"] is False
    assert res_closed["details"]["retrieved_context_status"] == "not_applicable_closed_book"
    assert res_closed["details"]["retrieved_context_faithfulness"] is None


def test_run_condition_and_suite_separate_metrics_and_provenance(tmp_path):
    """Verify run_condition and run_experiment_suite report independent metrics, provenance, and empty retrieval."""
    import scripts.run_real_experiment as runner
    from app.core.evaluator import get_evaluator
    from app.models.schemas import AnswerResult, RetrievedChunk

    evaluator = get_evaluator(strict_mode=True)
    gold = ["FAISS IndexFlatIP computes exact inner product similarity across unit vectors."]

    class _MockPipeline:
        def answer_standard(self, question, model_config=None):
            return AnswerResult(
                answer="FAISS IndexFlatIP computes exact inner product similarity.",
                latency_ms=1.0,
                model="mock-model",
                backend="groq",
                retrieved_chunks=None,
            )

        def answer_with_rag(self, question, top_k=5, retrieval_mode="semantic", use_reranking=False, model_config=None, question_id=None):
            if retrieval_mode == "bm25":
                # Simulate empty retrieval
                return AnswerResult(
                    answer="FAISS IndexFlatIP computes exact inner product similarity.",
                    latency_ms=1.0,
                    model="mock-model",
                    backend="groq",
                    retrieved_chunks=[],
                )
            return AnswerResult(
                answer="FAISS IndexFlatIP computes exact inner product similarity.",
                latency_ms=1.0,
                model="mock-model",
                backend="groq",
                retrieved_chunks=[
                    RetrievedChunk(
                        chunk_id="q-sep-1_gold_0",
                        document_id="doc_1",
                        question_id="q-sep-1",
                        provenance="sourced",
                        filename="ragtruth_q-sep-1.txt",
                        chunk_index=0,
                        content="Unrelated distractor chunk about ocean currents.",
                        score=0.25,
                        rank=1,
                    )
                ],
            )

    pipe = _MockPipeline()

    # Closed-book baseline
    base_res = runner.run_condition(
        rag_pipeline=pipe,
        evaluator=evaluator,
        condition=("unaugmented_baseline", "Unaugmented Baseline (Closed-Book)", 0, "semantic", False),
        question_id="q-sep-1",
        question="What does FAISS IndexFlatIP compute?",
        reference="Exact inner product similarity.",
        gold_context=gold,
        model_config={"backend": "groq", "model": "mock-model", "temperature": 0.0, "max_tokens": 64},
        strict=True,
    )
    assert base_res["gold_evidence_factual_support"] == 1.0
    assert base_res["retrieved_context_applicable"] is False
    assert base_res["retrieved_context_faithfulness"] is None
    assert base_res["retrieved_passage_ids"] == []

    # RAG with distractor chunk -> supported by gold, unsupported by retrieved context
    rag_dist = runner.run_condition(
        rag_pipeline=pipe,
        evaluator=evaluator,
        condition=("dense_rag_k5", "Dense RAG (K=5)", 5, "semantic", False),
        question_id="q-sep-1",
        question="What does FAISS IndexFlatIP compute?",
        reference="Exact inner product similarity.",
        gold_context=gold,
        model_config={"backend": "groq", "model": "mock-model", "temperature": 0.0, "max_tokens": 64},
        strict=True,
    )
    assert rag_dist["gold_evidence_factual_support"] == 1.0
    assert rag_dist["retrieved_context_applicable"] is True
    assert rag_dist["retrieved_context_faithfulness"] == 0.0
    assert rag_dist["retrieved_passage_ids"] == ["q-sep-1_gold_0"]
    assert rag_dist["retrieved_chunks"][0]["provenance"] == "sourced"

    # RAG with empty retrieval -> must NOT substitute gold context
    rag_empty = runner.run_condition(
        rag_pipeline=pipe,
        evaluator=evaluator,
        condition=("bm25_rag_k5", "BM25 RAG (K=5)", 5, "bm25", False),
        question_id="q-sep-1",
        question="What does FAISS IndexFlatIP compute?",
        reference="Exact inner product similarity.",
        gold_context=gold,
        model_config={"backend": "groq", "model": "mock-model", "temperature": 0.0, "max_tokens": 64},
        strict=True,
    )
    assert rag_empty["gold_evidence_factual_support"] == 1.0
    assert rag_empty["retrieved_context_faithfulness"] == 0.0
    assert rag_empty["retrieved_context_status"] == "empty_retrieval"

    # End-to-end suite in simulation mode preserves independent summary metrics & simulation flag
    rag_f = tmp_path / "rag.json"
    halu_f = tmp_path / "halu.json"
    out_d = tmp_path / "out_sep"
    rag_f.write_text(
        json.dumps([
            {
                "id": "q-suite-1",
                "split": "held_out_test",
                "benchmark": "RAGTruth",
                "question": "What does FAISS IndexFlatIP compute?",
                "gold_context": gold,
                "ground_truth_answer": "Exact inner product similarity.",
            }
        ]),
        encoding="utf-8",
    )
    halu_f.write_text("[]", encoding="utf-8")

    summary = runner.run_experiment_suite(
        ragtruth_path=rag_f,
        halueval_path=halu_f,
        output_dir=out_d,
        backend="simulation",
        model="llama3-8b-8192",
        max_items=1,
        n_bootstraps=20,
        use_cache=False,
        strict=False,
        conditions=[
            ("unaugmented_baseline", "Unaugmented Baseline (Closed-Book)", 0, "semantic", False),
            ("dense_rag_k5", "Dense RAG (K=5)", 5, "semantic", False),
        ],
    )
    assert summary["provenance"] == "offline_simulation"
    assert summary["fallback_status"]["llm_is_simulation"] is True
    base_sum, rag_sum = summary["condition_results"]
    assert base_sum["retrieved_context_applicable"] is False
    assert base_sum["retrieved_context_faithfulness_mean"] is None
    assert base_sum["gold_evidence_factual_support_mean"] is not None
    assert rag_sum["retrieved_context_applicable"] is True
    assert rag_sum["retrieved_context_faithfulness_mean"] is not None
    assert rag_sum["gold_evidence_factual_support_mean"] is not None
