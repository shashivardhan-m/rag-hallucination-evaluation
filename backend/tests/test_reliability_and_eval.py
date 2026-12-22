"""Tests for strict real-inference reliability, explicit fallbacks, cache invalidation, dataset separation, retrieval proxies, thresholds, and abstention scoring."""
import inspect
import json
from pathlib import Path
import sys
import types
from unittest.mock import MagicMock

import httpx
import pandas as pd
import pytest

BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_ROOT))

import app.core.embeddings as embeddings_mod
import app.core.evaluator as evaluator_mod
import app.core.llm_client as llm_mod
import app.core.rag_pipeline as rag_pipeline_mod
import app.core.reranker as reranker_mod
import app.core.retriever as retriever_mod
from app.config import get_settings
from app.core.embeddings import EmbeddingLoadError, EmbeddingManager
from app.core.evaluator import EvaluatorModelLoadError, HallucinationEvaluator
from app.core.llm_client import LLMClient, LLMProviderError
from app.core.reranker import Reranker, RerankerLoadError
from app.utils.statistical_tests import holm_bonferroni_correction, mcnemar_test
from scripts import prepare_real_benchmarks, run_real_experiment, validate_judge


@pytest.fixture
def isolated_singletons():
    """Preserve and reset core singletons around tests that mutate model state."""
    orig_em = EmbeddingManager._instance
    orig_rr = Reranker._instance
    orig_ev = HallucinationEvaluator._instance
    EmbeddingManager._instance = None
    Reranker._instance = None
    HallucinationEvaluator._instance = None
    try:
        yield
    finally:
        EmbeddingManager._instance = orig_em
        Reranker._instance = orig_rr
        HallucinationEvaluator._instance = orig_ev


# ---------------------------------------------------------------------------
# 1. Real LLM Provider Reliability
# ---------------------------------------------------------------------------

def test_llm_missing_credentials_raises_without_simulation(monkeypatch):
    sim_spy = MagicMock(side_effect=AssertionError("Simulation must never run for real providers"))
    monkeypatch.setattr(LLMClient, "_generate_simulation", sim_spy)

    groq_client = LLMClient(backend="groq", model="llama3-8b-8192", api_key="")
    with pytest.raises(LLMProviderError) as exc_info:
        groq_client.generate("Hello")
    assert exc_info.value.provider == "groq"
    assert exc_info.value.error_status == "missing_credentials"
    assert groq_client.last_call_metadata["error_status"] == "missing_credentials"

    openai_client = LLMClient(backend="openai", model="gpt-4o-mini", api_key="")
    with pytest.raises(LLMProviderError) as exc_info2:
        openai_client.generate("Hello")
    assert exc_info2.value.provider == "openai"
    assert exc_info2.value.error_status == "missing_credentials"
    assert sim_spy.call_count == 0


def test_llm_provider_failures_raise_without_simulation(monkeypatch):
    sim_spy = MagicMock(side_effect=AssertionError("Simulation must never run for real providers"))
    monkeypatch.setattr(LLMClient, "_generate_simulation", sim_spy)

    # Groq timeout
    fake_groq_mod = types.ModuleType("groq")

    class _TimeoutGroq:
        def __init__(self, api_key):
            self.chat = self
            self.completions = self

        def create(self, **kwargs):
            raise TimeoutError("Groq request timed out")

    fake_groq_mod.Groq = _TimeoutGroq
    monkeypatch.setitem(sys.modules, "groq", fake_groq_mod)

    groq_client = LLMClient(backend="groq", model="llama3-8b-8192", api_key="test-key")
    with pytest.raises(LLMProviderError) as groq_err:
        groq_client.generate("Hello")
    assert groq_err.value.error_status == "timeout"

    # OpenAI API error
    fake_openai_mod = types.ModuleType("openai")

    class _FailingOpenAI:
        def __init__(self, **kwargs):
            self.chat = self
            self.completions = self

        def create(self, **kwargs):
            raise RuntimeError("Upstream OpenAI 503 service unavailable")

    fake_openai_mod.OpenAI = _FailingOpenAI
    monkeypatch.setitem(sys.modules, "openai", fake_openai_mod)

    openai_client = LLMClient(backend="openai", model="gpt-4o-mini", api_key="test-key")
    with pytest.raises(LLMProviderError) as openai_err:
        openai_client.generate("Hello")
    assert openai_err.value.error_status == "api_error"

    # Ollama connection error, timeout, and HTTP 500
    def _mock_ollama_client(exc_to_raise):
        class _Client:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def post(self, *args, **kwargs):
                raise exc_to_raise

        return _Client

    monkeypatch.setattr(llm_mod.httpx, "Client", _mock_ollama_client(httpx.ConnectError("Connection refused")))
    ollama_client = LLMClient(backend="ollama", model="llama3", base_url="http://localhost:11434")
    with pytest.raises(LLMProviderError) as ollama_conn_err:
        ollama_client.generate("Hello")
    assert ollama_conn_err.value.error_status == "connection_error"

    monkeypatch.setattr(llm_mod.httpx, "Client", _mock_ollama_client(httpx.ReadTimeout("Ollama timed out")))
    with pytest.raises(LLMProviderError) as ollama_to_err:
        ollama_client.generate("Hello")
    assert ollama_to_err.value.error_status == "timeout"

    req = httpx.Request("POST", "http://localhost:11434/api/generate")
    resp = httpx.Response(500, request=req)
    monkeypatch.setattr(
        llm_mod.httpx,
        "Client",
        _mock_ollama_client(httpx.HTTPStatusError("Server error", request=req, response=resp)),
    )
    with pytest.raises(LLMProviderError) as ollama_http_err:
        ollama_client.generate("Hello")
    assert ollama_http_err.value.error_status == "http_500"

    # HuggingFace model load failure & generation failure
    fake_tf = types.ModuleType("transformers")

    def _failing_pipeline(*args, **kwargs):
        raise OSError("Model weights unavailable offline")

    fake_tf.pipeline = _failing_pipeline
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setattr(LLMClient, "_hf_pipeline_cache", {})

    hf_client = LLMClient(backend="huggingface", model="nonexistent/model")
    with pytest.raises(LLMProviderError) as hf_err:
        hf_client.generate("Hello")
    assert hf_err.value.error_status == "model_load_error"

    class _BrokenPipe:
        tokenizer = MagicMock(eos_token_id=0)
        model = MagicMock(config=MagicMock(max_position_embeddings=1024))

        def __call__(self, *args, **kwargs):
            raise RuntimeError("CUDA OOM during generation")

    fake_tf.pipeline = lambda *args, **kwargs: _BrokenPipe()
    monkeypatch.setattr(LLMClient, "_hf_pipeline_cache", {})
    hf_client2 = LLMClient(backend="huggingface", model="broken/gen")
    with pytest.raises(LLMProviderError) as hf_gen_err:
        hf_client2.generate("Hello")
    assert hf_gen_err.value.error_status == "generation_error"
    assert sim_spy.call_count == 0


def test_simulation_disallowed_in_strict_mode():
    with pytest.raises(LLMProviderError) as exc_info:
        LLMClient(backend="simulation", strict_real_inference=True)
    assert exc_info.value.error_status == "simulation_disallowed"

    sim_client = LLMClient(backend="simulation")
    ans, _ = sim_client.generate("What is RAG?")
    assert isinstance(ans, str) and len(ans) > 0
    assert sim_client.last_call_metadata["is_simulation"] is True


# ---------------------------------------------------------------------------
# 2. Cross-Encoder Reranker Reliability
# ---------------------------------------------------------------------------

def test_reranker_strict_and_explicit_fallback(monkeypatch, isolated_singletons):
    def _failing_cross_encoder(*args, **kwargs):
        raise OSError("Cannot load CrossEncoder")

    monkeypatch.setattr(reranker_mod, "CrossEncoder", _failing_cross_encoder)
    monkeypatch.setattr(reranker_mod, "_CROSS_ENCODER_AVAILABLE", True)

    strict_rr = Reranker(strict_mode=True)
    with pytest.raises(RerankerLoadError):
        strict_rr.rerank("query", [{"content": "doc 1"}, {"content": "doc 2"}])

    permissive_rr = Reranker(strict_mode=False)
    out = permissive_rr.rerank("query", [{"content": "query match"}, {"content": "other text"}], top_n=2)
    meta = permissive_rr.get_metadata()
    assert meta["implementation"] == "fallback_lexical"
    assert meta["is_fallback"] is True
    assert "Cannot load CrossEncoder" in (meta["load_error"] or "")
    assert out[0]["reranker_implementation"] == "fallback_lexical"
    assert out[0]["reranker_is_fallback"] is True

    with pytest.raises(RerankerLoadError):
        permissive_rr.rerank("query", [{"content": "doc 1"}], strict=True)


# ---------------------------------------------------------------------------
# 3. Embedding Model Reliability
# ---------------------------------------------------------------------------

def test_embeddings_strict_and_explicit_fallback(monkeypatch, isolated_singletons):
    def _failing_st(*args, **kwargs):
        raise OSError("Cannot load BGE model")

    monkeypatch.setattr(embeddings_mod, "SentenceTransformer", _failing_st)
    monkeypatch.setattr(embeddings_mod, "_ST_AVAILABLE", True)

    strict_em = EmbeddingManager(strict_mode=True)
    with pytest.raises(EmbeddingLoadError):
        strict_em.get_query_embedding("test query")

    permissive_em = EmbeddingManager(strict_mode=False)
    vec = permissive_em.get_query_embedding("test query")
    assert vec.shape == (768,)
    meta = permissive_em.get_metadata()
    assert meta["implementation"] == "fallback_hashing"
    assert meta["is_fallback"] is True
    assert meta["version"] == "fallback-hashing-768d"
    assert "Cannot load BGE model" in (meta["load_error"] or "")

    with pytest.raises(EmbeddingLoadError):
        permissive_em.get_query_embedding("test query", strict=True)


# ---------------------------------------------------------------------------
# 4. Experiment Cache Correctness & Config Hash
# ---------------------------------------------------------------------------

def test_experiment_cache_invalidates_on_max_tokens_context_and_model(tmp_path):
    rag_file = tmp_path / "rag.json"
    halu_file = tmp_path / "halu.json"
    out_dir = tmp_path / "experiments"

    def _write_bench(context_text: str):
        rag_file.write_text(
            json.dumps([
                {
                    "id": "q-cache-1",
                    "split": "held_out_test",
                    "benchmark": "RAGTruth",
                    "question": "What does FAISS IndexFlatIP compute?",
                    "gold_context": [context_text],
                    "ground_truth_answer": "Exact inner product similarity.",
                    "task": "question_answering",
                }
            ]),
            encoding="utf-8",
        )
        halu_file.write_text("[]", encoding="utf-8")

    _write_bench("FAISS IndexFlatIP computes exact inner product similarity between query and stored vectors.")

    s1 = run_real_experiment.run_experiment_suite(
        ragtruth_path=rag_file,
        halueval_path=halu_file,
        output_dir=out_dir,
        backend="simulation",
        model="llama3-8b-8192",
        max_items=1,
        n_bootstraps=20,
        use_cache=True,
        max_tokens=256,
        strict=False,
    )
    raw_file = out_dir / "simulation_benchmark_raw.jsonl"
    row1 = json.loads(raw_file.read_text(encoding="utf-8").strip())
    assert s1["status"] == "completed"
    assert row1["config_hash"] == s1["config_hash"]
    assert all(not c["cached"] for c in row1["conditions"].values())

    # Identical config hits cache
    run_real_experiment.run_experiment_suite(
        ragtruth_path=rag_file,
        halueval_path=halu_file,
        output_dir=out_dir,
        backend="simulation",
        model="llama3-8b-8192",
        max_items=1,
        n_bootstraps=20,
        use_cache=True,
        max_tokens=256,
        strict=False,
    )
    row_hit = json.loads(raw_file.read_text(encoding="utf-8").strip())
    assert all(c["cached"] for c in row_hit["conditions"].values())

    # Changing max_tokens invalidates cache & changes config_hash
    s_tokens = run_real_experiment.run_experiment_suite(
        ragtruth_path=rag_file,
        halueval_path=halu_file,
        output_dir=out_dir,
        backend="simulation",
        model="llama3-8b-8192",
        max_items=1,
        n_bootstraps=20,
        use_cache=True,
        max_tokens=64,
        strict=False,
    )
    row_tokens = json.loads(raw_file.read_text(encoding="utf-8").strip())
    assert s_tokens["config_hash"] != s1["config_hash"]
    assert all(not c["cached"] for c in row_tokens["conditions"].values())

    # Changing model invalidates cache & changes config_hash
    s_model = run_real_experiment.run_experiment_suite(
        ragtruth_path=rag_file,
        halueval_path=halu_file,
        output_dir=out_dir,
        backend="simulation",
        model="mixtral-8x7b-32768",
        max_items=1,
        n_bootstraps=20,
        use_cache=True,
        max_tokens=64,
        strict=False,
    )
    row_model = json.loads(raw_file.read_text(encoding="utf-8").strip())
    assert s_model["config_hash"] != s_tokens["config_hash"]
    assert all(not c["cached"] for c in row_model["conditions"].values())

    # Changing gold_context invalidates cache & changes config_hash
    _write_bench("Updated context: FAISS IndexFlatIP computes exact L2-normalized dot products.")
    s_ctx = run_real_experiment.run_experiment_suite(
        ragtruth_path=rag_file,
        halueval_path=halu_file,
        output_dir=out_dir,
        backend="simulation",
        model="mixtral-8x7b-32768",
        max_items=1,
        n_bootstraps=20,
        use_cache=True,
        max_tokens=64,
        strict=False,
    )
    row_ctx = json.loads(raw_file.read_text(encoding="utf-8").strip())
    assert s_ctx["config_hash"] != s_model["config_hash"]
    assert all(not c["cached"] for c in row_ctx["conditions"].values())


# ---------------------------------------------------------------------------
# 5. NLI Evaluator Fallback Transparency
# ---------------------------------------------------------------------------

def test_evaluator_missing_nli_model_transparency_and_strict_mode(monkeypatch, isolated_singletons):
    def _failing_nli(*args, **kwargs):
        raise OSError("NLI model unavailable")

    monkeypatch.setattr(evaluator_mod, "CrossEncoder", _failing_nli)
    monkeypatch.setattr(evaluator_mod, "_CROSS_ENCODER_AVAILABLE", True)

    strict_ev = HallucinationEvaluator(strict_mode=True)
    with pytest.raises(EvaluatorModelLoadError):
        strict_ev.evaluate_answer_against_evidence(
            question="What is Paris?",
            answer="Paris is the capital of France.",
            evidence_chunks=["France's capital is Paris."],
        )

    permissive_ev = HallucinationEvaluator(strict_mode=False)
    out = permissive_ev.evaluate_answer_against_evidence(
        question="What is Paris?",
        answer="Paris is the capital of France.",
        evidence_chunks=["France's capital is Paris."],
    )
    meta = permissive_ev.get_metadata()
    assert meta["evaluator_implementation"] == "heuristic_fallback"
    assert meta["nli_model_loaded"] is False
    assert "NLI model unavailable" in (meta["nli_load_error"] or "")
    assert out["details"]["evaluator_implementation"] == "heuristic_fallback"
    assert out["details"]["nli_model_loaded"] is False
    assert out["details"]["used_heuristic_fallback"] is True


# ---------------------------------------------------------------------------
# 6. Abstention Scoring (Correct vs Unnecessary Abstention)
# ---------------------------------------------------------------------------

def test_abstention_scoring_correct_vs_unnecessary():
    ev = HallucinationEvaluator()
    abstention_answer = "I cannot find sufficient information in the provided documents to answer this question."

    correct_res = ev.evaluate_answer_against_evidence(
        question="What is the boiling point of liquid helium in Kelvin?",
        answer=abstention_answer,
        evidence_chunks=["Arthur's Magazine was an American literary periodical published in Philadelphia."],
        retrieved_chunks=["Arthur's Magazine was an American literary periodical published in Philadelphia."],
    )
    cm = correct_res["metrics"]
    assert cm["faithfulness"] == 1.0
    assert cm["abstention_rate"] == 1.0
    assert cm["appropriate_abstention_rate"] == 1.0
    assert cm["unnecessary_abstention_rate"] == 0.0
    assert correct_res["details"]["abstention_status"] == "appropriate_abstention"

    unnecessary_res = ev.evaluate_answer_against_evidence(
        question="What is the capital of France?",
        answer=abstention_answer,
        evidence_chunks=["France is a country in Western Europe. Its capital and largest city is Paris."],
        retrieved_chunks=["France is a country in Western Europe. Its capital and largest city is Paris."],
        reference="Paris",
    )
    um = unnecessary_res["metrics"]
    assert um["faithfulness"] == 0.0
    assert um["hallucination_rate"] == 1.0
    assert um["abstention_rate"] == 1.0
    assert um["appropriate_abstention_rate"] == 0.0
    assert um["unnecessary_abstention_rate"] == 1.0
    assert unnecessary_res["details"]["abstention_status"] == "unnecessary_abstention"
    assert unnecessary_res["error_taxonomy"]["unnecessary_abstention"] == 1.0


# ---------------------------------------------------------------------------
# 7. Dataset Separation, Reproducibility & Threshold Calibration
# ---------------------------------------------------------------------------

def test_prepare_real_benchmarks_disjoint_validation_and_test(tmp_path, monkeypatch):
    parquet_path = tmp_path / "ragtruth_processed_test.parquet"
    rows = []
    for i in range(6):
        # Two model outputs per question to verify question-group separation prevents leakage
        for model_idx, model_name in enumerate(("gpt-3.5-turbo", "llama-2-7b")):
            rows.append({
                "id": f"{i}_{model_idx}",
                "query": f"Question {i} about topic {i}?",
                "context": f"Context paragraph for topic {i}.",
                "output": f"Answer for topic {i}.",
                "task_type": "QA",
                "quality": "good",
                "model": model_name,
                "temperature": 0.0,
                "hallucination_labels": "[]",
                "hallucination_labels_processed": {"evident_conflict": 1 if i % 2 == 0 else 0, "baseless_info": 0},
                "input_str": "",
            })
    pd.DataFrame(rows).to_parquet(parquet_path)
    monkeypatch.setattr(prepare_real_benchmarks, "RAGTRUTH_PARQUET", parquet_path)

    test_items_a, val_items_a = prepare_real_benchmarks.load_ragtruth_qa(val_size=3, test_size=3, seed=42)
    test_items_b, val_items_b = prepare_real_benchmarks.load_ragtruth_qa(val_size=3, test_size=3, seed=42)

    assert len(val_items_a) == 3
    assert len(test_items_a) == 3
    # Deterministic seeded sampling
    assert [x["id"] for x in val_items_a] == [x["id"] for x in val_items_b]
    assert [x["id"] for x in test_items_a] == [x["id"] for x in test_items_b]

    # Strict disjointness on both ID and normalized question
    val_ids = {x["id"] for x in val_items_a}
    test_ids = {x["id"] for x in test_items_a}
    val_qs = {x["question"].strip().lower() for x in val_items_a}
    test_qs = {x["question"].strip().lower() for x in test_items_a}
    assert not (val_ids & test_ids)
    assert not (val_qs & test_qs)
    assert all(x["split"] == "judge_validation" for x in val_items_a)
    assert all(x["split"] == "held_out_test" for x in test_items_a)

    # validate_judge overlap check catches leakage if test set overlaps validation set
    test_file = tmp_path / "held_out.json"
    test_file.write_text(json.dumps(test_items_a), encoding="utf-8")
    disjoint_check = validate_judge.verify_no_test_overlap(val_items_a, [test_file], raise_on_overlap=True)
    assert disjoint_check["is_disjoint"] is True

    leaking_file = tmp_path / "leaking.json"
    leaking_file.write_text(json.dumps([{"id": val_items_a[0]["id"], "question": val_items_a[0]["question"]}]), encoding="utf-8")
    with pytest.raises(ValueError):
        validate_judge.verify_no_test_overlap(val_items_a, [leaking_file], raise_on_overlap=True)

    # Validation-only threshold calibration
    cal = validate_judge.calibrate_threshold_on_validation(
        y_true=[1, 1, 0, 0],
        continuous_scores=[0.90, 0.72, 0.40, 0.25],
    )
    assert cal["calibration_split"] == "validation_only"
    assert cal["best_metrics"]["kappa"] == 1.0


# ---------------------------------------------------------------------------
# 8 & 9. Retrieval Proxy vs Ground-Truth Metrics & Centralized Thresholds
# ---------------------------------------------------------------------------

def test_retrieval_ground_truth_vs_proxy_metrics_and_thresholds():
    ev = HallucinationEvaluator()
    settings = get_settings()
    thresholds = ev.get_thresholds()
    assert thresholds["faithfulness_threshold"] == settings.FAITHFULNESS_THRESHOLD
    assert thresholds["nli_entailment_threshold"] == settings.NLI_ENTAILMENT_THRESHOLD

    # Ground-truth ID path
    gt_res = ev.evaluate_answer_against_evidence(
        question="What is FAISS?",
        answer="FAISS is a library for vector similarity search.",
        evidence_chunks=["FAISS is a library for vector similarity search."],
        retrieved_chunks=["FAISS is a library for vector similarity search.", "Unrelated noise chunk."],
        retrieved_ids=["q1_gold_0", "noise_1"],
        relevant_ids=["q1_gold_0"],
    )
    assert gt_res["details"]["retrieval_evaluation_mode"] == "ground_truth_ids"
    assert gt_res["details"]["is_retrieval_proxy"] is False
    assert gt_res["metrics"]["ground_truth_retrieval_precision"] == 0.5
    assert gt_res["metrics"]["retrieval_recall"] == 1.0
    assert gt_res["metrics"]["mrr"] == 1.0
    assert gt_res["details"]["retrieval_metric_classification"]["mrr"] == "ground_truth_ids"
    assert gt_res["details"]["retrieval_metric_classification"]["context_precision"] == "embedding_similarity_proxy"

    # Proxy path when IDs are absent
    proxy_res = ev.evaluate_answer_against_evidence(
        question="What is FAISS?",
        answer="FAISS is a library for vector similarity search.",
        evidence_chunks=["FAISS is a library for vector similarity search."],
        retrieved_chunks=["FAISS is a library for vector similarity search."],
    )
    assert proxy_res["details"]["retrieval_evaluation_mode"] == "embedding_similarity_proxy"
    assert proxy_res["details"]["is_retrieval_proxy"] is True
    assert "proxy_mrr" in proxy_res["metrics"]
    assert "proxy_context_similarity" in proxy_res["metrics"]


# ---------------------------------------------------------------------------
# 10 & 11. Paired Statistical Comparisons & Mocked Real-Inference Integration
# ---------------------------------------------------------------------------

def test_paired_mcnemar_and_holm_bonferroni_across_conditions():
    baseline = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
    rag_k1 = [1, 1, 0, 0, 0, 0, 0, 0, 1, 1]
    rag_k5 = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    m1 = mcnemar_test(baseline, rag_k1)
    m2 = mcnemar_test(baseline, rag_k5)
    adj = holm_bonferroni_correction([m1["p_value"], m2["p_value"]])
    assert adj[1]["significant"] is True
    assert adj[1]["adjusted_p_value"] < 0.05


def test_mocked_real_inference_experiment_and_failure_marking(tmp_path, monkeypatch):
    rag_file = tmp_path / "rag.json"
    halu_file = tmp_path / "halu.json"
    out_dir = tmp_path / "exp_real_mocked"

    rag_file.write_text(
        json.dumps([
            {
                "id": "rt-mock-1",
                "split": "held_out_test",
                "benchmark": "RAGTruth",
                "question": "What does FAISS IndexFlatIP compute?",
                "gold_context": [
                    "FAISS IndexFlatIP performs exhaustive exact search by calculating the inner product between vectors."
                ],
                "ground_truth_answer": "Exact inner product between query and index vectors.",
                "task": "question_answering",
            }
        ]),
        encoding="utf-8",
    )
    halu_file.write_text("[]", encoding="utf-8")

    # Failure path: missing credentials in strict mode must raise and mark summary status="failed"
    monkeypatch.setattr(get_settings(), "GROQ_API_KEY", "")
    with pytest.raises(LLMProviderError):
        run_real_experiment.run_experiment_suite(
            ragtruth_path=rag_file,
            halueval_path=halu_file,
            output_dir=out_dir,
            backend="groq",
            model="llama3-8b-8192",
            max_items=1,
            n_bootstraps=20,
            use_cache=False,
            strict=True,
        )
    failed_summary = json.loads((out_dir / "real_benchmark_summary.json").read_text(encoding="utf-8"))
    assert failed_summary["status"] == "failed"
    assert failed_summary["error_type"] == "LLMProviderError"

    # Success path: mocked Groq real-inference integration (no external network / paid API call)
    fake_groq_mod = types.ModuleType("groq")

    class _MockGroqClient:
        def __init__(self, api_key):
            self.chat = self
            self.completions = self

        def create(self, **kwargs):
            msg = types.SimpleNamespace(
                content="FAISS IndexFlatIP calculates the exact inner product between query and index vectors."
            )
            choice = types.SimpleNamespace(message=msg)
            usage = types.SimpleNamespace(prompt_tokens=20, completion_tokens=14, total_tokens=34)
            return types.SimpleNamespace(choices=[choice], usage=usage)

    fake_groq_mod.Groq = _MockGroqClient
    monkeypatch.setitem(sys.modules, "groq", fake_groq_mod)
    monkeypatch.setattr(get_settings(), "GROQ_API_KEY", "mock-groq-key")

    summary = run_real_experiment.run_experiment_suite(
        ragtruth_path=rag_file,
        halueval_path=halu_file,
        output_dir=out_dir,
        backend="groq",
        model="llama3-8b-8192",
        max_items=1,
        n_bootstraps=20,
        use_cache=False,
        max_tokens=128,
        strict=True,
    )
    assert summary["status"] == "completed"
    assert summary["fallback_status"]["llm_is_simulation"] is False
    assert summary["controlled_settings"]["strict_mode"] is True
    assert "config_hash" in summary

    raw_row = json.loads((out_dir / "real_benchmark_raw.jsonl").read_text(encoding="utf-8").strip())
    assert raw_row["dataset_split"] == "held_out_test"
    rag_k5 = raw_row["conditions"]["dense_rag_k5"]
    assert rag_k5["backend"] == "groq"
    assert rag_k5["token_usage"] == {"prompt_tokens": 20, "completion_tokens": 14, "total_tokens": 34}
    assert rag_k5["details"]["retrieval_evaluation_mode"] == "ground_truth_ids"
    assert rag_k5["fallback_status"]["llm_is_simulation"] is False


# ---------------------------------------------------------------------------
# 12. Regression Tests: Explicit Backend, Strict Judge Default, Versioned Cache, Provenance
# ---------------------------------------------------------------------------

def test_run_real_experiment_prevents_accidental_simulation(tmp_path):
    # CLI must require explicit --backend selection instead of silently running simulation
    with pytest.raises(SystemExit) as exc_info:
        run_real_experiment.main([])
    assert exc_info.value.code != 0

    # Programmatic default backend must be a real provider, never simulation
    sig = inspect.signature(run_real_experiment.run_experiment_suite)
    assert sig.parameters["backend"].default == "groq"

    # Explicit simulation selection still works when explicitly passed via CLI
    rag_file = tmp_path / "rag.json"
    halu_file = tmp_path / "halu.json"
    out_dir = tmp_path / "sim_explicit"
    rag_file.write_text(
        json.dumps([
            {
                "id": "sim-1",
                "split": "held_out_test",
                "benchmark": "RAGTruth",
                "question": "What is FAISS?",
                "gold_context": ["FAISS is a library for efficient similarity search."],
                "ground_truth_answer": "A similarity search library.",
                "task": "question_answering",
            }
        ]),
        encoding="utf-8",
    )
    halu_file.write_text("[]", encoding="utf-8")

    run_real_experiment.main([
        "--ragtruth", str(rag_file),
        "--halueval", str(halu_file),
        "--outdir", str(out_dir),
        "--backend", "simulation",
        "--n-bootstraps", "10",
        "--no-cache",
    ])
    summary = json.loads((out_dir / "simulation_benchmark_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert summary["fallback_status"]["llm_is_simulation"] is True
    assert summary["retrieval_scope"] == "shared_corpus"
    assert not (out_dir / "real_benchmark_summary.json").exists()


def test_validate_judge_defaults_to_strict_nli_and_stops_on_failure(tmp_path, monkeypatch, isolated_singletons):
    sig = inspect.signature(validate_judge.validate_nli_judge)
    assert sig.parameters["strict"].default is True

    val_file = tmp_path / "val.json"
    val_file.write_text(
        json.dumps([
            {
                "id": "v1",
                "question": "What orbits Earth?",
                "context": "The Moon orbits Earth.",
                "answer": "The Moon orbits Earth.",
                "human_ground_truth": 1,
                "hallucination_type": "none",
            }
        ]),
        encoding="utf-8",
    )

    # 1. NLI model load failure must stop validation by default
    def _failing_nli(*args, **kwargs):
        raise OSError("NLI model unavailable")

    monkeypatch.setattr(evaluator_mod, "CrossEncoder", _failing_nli)
    monkeypatch.setattr(evaluator_mod, "_CROSS_ENCODER_AVAILABLE", True)

    with pytest.raises(EvaluatorModelLoadError):
        validate_judge.validate_nli_judge(val_file, test_benchmark_paths=[])

    # 2. NLI prediction failure mid-validation must also stop validation
    HallucinationEvaluator._instance = None

    class _BrokenPredictNLI:
        def predict(self, pairs):
            raise RuntimeError("NLI forward pass failed")

    monkeypatch.setattr(evaluator_mod, "CrossEncoder", lambda *a, **k: _BrokenPredictNLI())
    with pytest.raises(EvaluatorModelLoadError):
        validate_judge.validate_nli_judge(val_file, test_benchmark_paths=[])


def test_cache_invalidates_on_prompt_retrieval_pipeline_and_experiment_versions(tmp_path, monkeypatch):
    rag_file = tmp_path / "rag.json"
    halu_file = tmp_path / "halu.json"
    out_dir = tmp_path / "versioned_cache"
    rag_file.write_text(
        json.dumps([
            {
                "id": "q-ver-1",
                "split": "held_out_test",
                "benchmark": "RAGTruth",
                "question": "What does BM25 measure?",
                "gold_context": ["BM25 scores lexical term frequency and inverse document frequency."],
                "ground_truth_answer": "Lexical TF-IDF relevance.",
                "task": "question_answering",
            }
        ]),
        encoding="utf-8",
    )
    halu_file.write_text("[]", encoding="utf-8")

    raw_file = out_dir / "simulation_benchmark_raw.jsonl"
    base_summary = run_real_experiment.run_experiment_suite(
        ragtruth_path=rag_file,
        halueval_path=halu_file,
        output_dir=out_dir,
        backend="simulation",
        model="llama3-8b-8192",
        max_items=1,
        n_bootstraps=10,
        use_cache=True,
        strict=False,
    )
    seen_hashes = {base_summary["config_hash"]}

    # Verify cache hit before version bumps
    run_real_experiment.run_experiment_suite(
        ragtruth_path=rag_file,
        halueval_path=halu_file,
        output_dir=out_dir,
        backend="simulation",
        model="llama3-8b-8192",
        max_items=1,
        n_bootstraps=10,
        use_cache=True,
        strict=False,
    )
    hit_row = json.loads(raw_file.read_text(encoding="utf-8").strip())
    assert all(c["cached"] for c in hit_row["conditions"].values())

    # Each version change must invalidate cached results and yield a distinct config_hash
    version_targets = [
        (rag_pipeline_mod, "RAG_PROMPT_TEMPLATE_VERSION", "1.0.1"),
        (retriever_mod, "RETRIEVAL_ALGORITHM_VERSION", "1.0.1"),
        (rag_pipeline_mod, "RAG_PIPELINE_VERSION", "1.0.1"),
        (run_real_experiment, "EXPERIMENT_IMPLEMENTATION_VERSION", "1.0.1"),
    ]
    for mod, attr, new_val in version_targets:
        monkeypatch.setattr(mod, attr, new_val)
        s = run_real_experiment.run_experiment_suite(
            ragtruth_path=rag_file,
            halueval_path=halu_file,
            output_dir=out_dir,
            backend="simulation",
            model="llama3-8b-8192",
            max_items=1,
            n_bootstraps=10,
            use_cache=True,
            strict=False,
        )
        assert s["config_hash"] not in seen_hashes, f"config_hash did not change when {attr} changed"
        seen_hashes.add(s["config_hash"])
        row = json.loads(raw_file.read_text(encoding="utf-8").strip())
        assert all(not c["cached"] for c in row["conditions"].values()), f"Cache did not invalidate for {attr}"


def test_sources_json_and_ci_makefile_strict_validation():
    repo_root = BACKEND_ROOT.parent
    sources_data = json.loads((BACKEND_ROOT / "data" / "benchmarks" / "sources.json").read_text(encoding="utf-8"))
    provenance = sources_data["ragtruth"]["split_provenance"].lower()
    assert "same official" in provenance
    assert "not separate official" in provenance

    makefile_txt = (repo_root / "Makefile").read_text(encoding="utf-8")
    assert "validate_judge.py --strict" in makefile_txt

    ci_txt = (repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "validate_judge.py --strict" in ci_txt


def _make_dataset(path: Path, benchmark: str, count: int, prefix: str) -> None:
    items = [
        {
            "id": f"{prefix}-{i:03d}",
            "split": "held_out_test",
            "benchmark": benchmark,
            "question": f"{benchmark} question {i} about retrieval?",
            "gold_context": [f"{benchmark} passage {i} explaining vector retrieval."],
            "ground_truth_answer": f"Answer {i}.",
            "task": "question_answering",
        }
        for i in range(count)
    ]
    path.write_text(json.dumps(items), encoding="utf-8")


def test_balanced_seeded_dataset_sampling_includes_both_datasets(tmp_path):
    rag_file = tmp_path / "ragtruth.json"
    halu_file = tmp_path / "halueval.json"
    _make_dataset(rag_file, "RAGTruth", 40, "rt")
    _make_dataset(halu_file, "HaluEval", 40, "he")

    # REAL_MAX_ITEMS=60 selects 30 RAGTruth + 30 HaluEval deterministically
    items_a, stats_a = run_real_experiment.sample_benchmark_items(
        ragtruth_path=rag_file, halueval_path=halu_file, max_items=60, seed=42
    )
    items_b, _ = run_real_experiment.sample_benchmark_items(
        ragtruth_path=rag_file, halueval_path=halu_file, max_items=60, seed=42
    )
    items_diff, _ = run_real_experiment.sample_benchmark_items(
        ragtruth_path=rag_file, halueval_path=halu_file, max_items=60, seed=99
    )

    assert len(items_a) == 60
    assert stats_a["selected_counts"] == {"RAGTruth": 30, "HaluEval": 30}
    assert stats_a["evaluated_benchmarks"] == ["RAGTruth", "HaluEval"]
    assert [x["id"] for x in items_a] == [x["id"] for x in items_b]
    assert [x["id"] for x in items_a] != [x["id"] for x in items_diff]
    assert all(x["split"] == "held_out_test" for x in items_a)
    assert sum(1 for x in items_a if x["benchmark"] == "RAGTruth") == 30
    assert sum(1 for x in items_a if x["benchmark"] == "HaluEval") == 30

    # Explicit separate limits
    items_sep, stats_sep = run_real_experiment.sample_benchmark_items(
        ragtruth_path=rag_file, halueval_path=halu_file, max_ragtruth=2, max_halueval=4, seed=42
    )
    assert stats_sep["selected_counts"] == {"RAGTruth": 2, "HaluEval": 4}
    assert len(items_sep) == 6

    # End-to-end limited experiment records counts in both experiment_config and summary
    out_dir = tmp_path / "exp_balanced"
    summary = run_real_experiment.run_experiment_suite(
        ragtruth_path=rag_file,
        halueval_path=halu_file,
        output_dir=out_dir,
        backend="simulation",
        model="llama3-8b-8192",
        max_items=6,
        seed=42,
        n_bootstraps=10,
        use_cache=False,
        strict=False,
    )
    assert summary["dataset_name"] == "RAGTruth+HaluEval"
    assert summary["evaluated_benchmarks"] == ["RAGTruth", "HaluEval"]
    assert summary["dataset_selection"]["selected_counts"] == {"RAGTruth": 3, "HaluEval": 3}
    assert summary["experiment_config"]["dataset_selection"]["selected_counts"] == {"RAGTruth": 3, "HaluEval": 3}
    raw_rows = [json.loads(l) for l in (out_dir / "simulation_benchmark_raw.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(raw_rows) == 6
    assert {r["benchmark"] for r in raw_rows} == {"RAGTruth", "HaluEval"}


def test_dataset_sampling_when_one_dataset_has_fewer_records(tmp_path):
    rag_file = tmp_path / "ragtruth_small.json"
    halu_file = tmp_path / "halueval_large.json"
    _make_dataset(rag_file, "RAGTruth", 2, "rt")
    _make_dataset(halu_file, "HaluEval", 10, "he")

    # Requesting 8 total backfills the remaining 6 from HaluEval when RAGTruth has only 2
    items_bal, stats_bal = run_real_experiment.sample_benchmark_items(
        ragtruth_path=rag_file, halueval_path=halu_file, max_items=8, seed=42
    )
    assert len(items_bal) == 8
    assert stats_bal["available_counts"] == {"RAGTruth": 2, "HaluEval": 10}
    assert stats_bal["selected_counts"] == {"RAGTruth": 2, "HaluEval": 6}

    # Explicit per-dataset limit exceeding available count caps cleanly at available count
    items_exp, stats_exp = run_real_experiment.sample_benchmark_items(
        ragtruth_path=rag_file, halueval_path=halu_file, max_ragtruth=5, max_halueval=3, seed=42
    )
    assert len(items_exp) == 5
    assert stats_exp["selected_counts"] == {"RAGTruth": 2, "HaluEval": 3}


def test_dataset_sampling_zero_records_not_misrepresented(tmp_path):
    rag_file = tmp_path / "ragtruth.json"
    halu_empty = tmp_path / "halueval_empty.json"
    halu_nonempty = tmp_path / "halueval_nonempty.json"
    _make_dataset(rag_file, "RAGTruth", 2, "rt")
    halu_empty.write_text("[]", encoding="utf-8")
    _make_dataset(halu_nonempty, "HaluEval", 5, "he")

    # Case 1: Empty HaluEval file -> report must NOT claim HaluEval was evaluated
    out_dir_1 = tmp_path / "exp_empty_he"
    s1 = run_real_experiment.run_experiment_suite(
        ragtruth_path=rag_file,
        halueval_path=halu_empty,
        output_dir=out_dir_1,
        backend="simulation",
        model="llama3-8b-8192",
        max_items=4,
        n_bootstraps=10,
        use_cache=False,
        strict=False,
    )
    assert s1["dataset_name"] == "RAGTruth"
    assert s1["evaluated_benchmarks"] == ["RAGTruth"]
    assert s1["dataset_selection"]["selected_counts"] == {"RAGTruth": 2, "HaluEval": 0}
    assert s1["benchmark_files"] == [str(rag_file)]
    assert any("HaluEval" in w and "0" in w for w in s1["warnings"])

    # Case 2: max_halueval=0 on non-empty HaluEval file -> same honest single-dataset reporting
    out_dir_2 = tmp_path / "exp_zero_he"
    s2 = run_real_experiment.run_experiment_suite(
        ragtruth_path=rag_file,
        halueval_path=halu_nonempty,
        output_dir=out_dir_2,
        backend="simulation",
        model="llama3-8b-8192",
        max_ragtruth=2,
        max_halueval=0,
        n_bootstraps=10,
        use_cache=False,
        strict=False,
    )
    assert s2["dataset_name"] == "RAGTruth"
    assert s2["evaluated_benchmarks"] == ["RAGTruth"]
    assert s2["dataset_selection"]["selected_counts"] == {"RAGTruth": 2, "HaluEval": 0}
    assert s2["benchmark_files"] == [str(rag_file)]


def test_passage_and_window_nli_avoids_concatenation_and_truncation():
    ev = HallucinationEvaluator(strict_mode=True)
    # Multi-passage context with >512 tokens total where supporting fact sits past token 512
    filler = " ".join(["Unrelated archival historical commentary about municipal waterworks."] * 55)
    passages = [
        f"Passage 1: Breathing out (exhalation) occurs when the diaphragm relaxes and moves upward. {filler}",
        "Passage 2: Breathing in (inhalation) occurs when the diaphragm contracts and pulls downward. The intercostal muscles contract to expand the ribcage.",
        "Passage 3: Additional unrelated digestive enzyme overview text.",
    ]
    answer = "When inhaling, the diaphragm contracts and pulls downward."
    res = ev.compute_claim_breakdown(answer=answer, context_chunks=passages, strict=True)
    assert res["nli_model_loaded"] is True
    assert res["used_heuristic_fallback"] is False
    assert res["judge_granularity"] == "passage_and_sentence_window"
    assert res["faithfulness"] == 1.0
    assert res["supported_claims_count"] == 1


def test_bullet_and_multiline_claim_splitting():
    from app.utils.text_utils import split_into_sentences

    multiline = (
        "Summary of temperatures:\n"
        "* Average high temperature: 79 F\n"
        "* Average low temperature: 56 F\n"
        "Average temperature difference: 23 F"
    )
    claims = split_into_sentences(multiline)
    assert len(claims) == 4
    assert claims[1] == "Average high temperature: 79 F"
    assert claims[3] == "Average temperature difference: 23 F"


def test_portable_repo_relative_report_paths(tmp_path):
    from app.utils.text_utils import to_repo_relative_path

    repo_root = BACKEND_ROOT.parent
    bench_file = repo_root / "backend" / "data" / "benchmarks" / "sources.json"
    assert to_repo_relative_path(bench_file, repo_root=repo_root) == "backend/data/benchmarks/sources.json"
    outside_file = tmp_path / "local.json"
    assert to_repo_relative_path(outside_file, repo_root=repo_root) == str(outside_file)

    val_report = json.loads((BACKEND_ROOT / "data" / "benchmarks" / "judge_validation_report_legacy25.json").read_text(encoding="utf-8"))
    assert not str(val_report["benchmark_file"]).startswith("/")
    assert all(not str(p).startswith("/") for p in val_report["overlap_check"]["checked_test_files"])

    sim_summary = json.loads((BACKEND_ROOT / "data" / "experiments" / "benchmark_summary.json").read_text(encoding="utf-8"))
    assert not str(sim_summary["benchmark_dataset"]).startswith("/")


