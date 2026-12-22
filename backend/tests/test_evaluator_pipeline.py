"""Pytest suite for the RAG hallucination evaluator pipeline."""
import json
from pathlib import Path
import sys

import pytest

BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.core.embeddings import get_embedding_manager
from app.core.evaluator import get_evaluator
from app.core.llm_client import LLMClient
from app.core.rag_pipeline import RAGPipeline, get_rag_pipeline
from app.core.reranker import Reranker
from app.core.retriever import Retriever
from app.core.vector_store import get_vector_store
from scripts import prepare_real_benchmarks, run_real_experiment, validate_judge


@pytest.fixture(scope="session")
def embedding_manager():
    """Fixture providing an EmbeddingManager instance."""
    return get_embedding_manager()


@pytest.fixture(scope="session")
def evaluator():
    """Fixture providing an Evaluator instance."""
    return get_evaluator()


@pytest.fixture(scope="session")
def rag_pipeline():
    """Fixture providing an RAGPipeline instance."""
    return get_rag_pipeline()


@pytest.fixture
def vector_store():
    """Fixture providing a clean VectorStore instance per test."""
    vs = get_vector_store()
    vs.clear()
    yield vs
    vs.clear()


@pytest.fixture(scope="session")
def sample_questions():
    """Fixture providing sample questions for testing."""
    return [
        "What is the capital of France?",
        "How does gravity work?",
        "What is quantum mechanics?",
        "Who wrote Hamlet?",
        "What is the theory of relativity?",
    ]


@pytest.fixture(scope="session")
def sample_answers():
    """Fixture providing sample answers for testing."""
    return [
        "The capital of France is Paris.",
        "Gravity is the force that attracts objects toward the center of the Earth.",
        "Quantum mechanics describes the behavior of particles at the atomic and subatomic scale.",
        "Hamlet was written by William Shakespeare.",
        "Relativity describes the relationship between space and time.",
    ]


@pytest.fixture(scope="session")
def sample_contexts():
    """Fixture providing sample contexts for testing."""
    return [
        "France is a country in Europe. Its capital is Paris.",
        "Gravity is a fundamental force of nature that attracts objects with mass.",
        "Quantum mechanics emerged in the early 20th century with contributions from Niels Bohr and others.",
        "Shakespeare's Hamlet is a tragedy about the Prince of Denmark.",
        "Einstein's theory of relativity revolutionized our understanding of space, time, and gravity.",
    ]


def test_fair_common_evaluation_baseline_vs_rag(evaluator, sample_questions, sample_answers, sample_contexts):
    """Closed-book baseline and RAG answers must both be evaluated fairly against shared evidence."""
    q = sample_questions[0]
    gold = [sample_contexts[0]]
    accurate_baseline_ans = sample_answers[0]
    hallucinated_baseline_ans = "The capital of France is Berlin, founded in 1995."

    # Accurate closed-book answer (no retrieved chunks) should NOT be penalized to 0.0
    base_good = evaluator.evaluate_answer_against_evidence(
        question=q,
        answer=accurate_baseline_ans,
        evidence_chunks=gold,
        retrieved_chunks=[],
        reference="Paris",
    )
    assert base_good["details"]["evidence_basis"] == "gold_evidence"
    assert base_good["details"]["num_context_chunks"] == 0
    assert base_good["metrics"]["faithfulness"] > 0.5

    # Contradictory closed-book answer should be caught as unfaithful
    base_bad = evaluator.evaluate_answer_against_evidence(
        question=q,
        answer=hallucinated_baseline_ans,
        evidence_chunks=gold,
        retrieved_chunks=[],
        reference="Paris",
    )
    assert base_bad["metrics"]["faithfulness"] < base_good["metrics"]["faithfulness"]
    assert base_bad["metrics"]["contradiction_rate"] > 0.0

    # RAG answer evaluated against same gold evidence + retrieved chunks also reports context_faithfulness
    rag_eval = evaluator.evaluate_answer_against_evidence(
        question=q,
        answer=accurate_baseline_ans,
        evidence_chunks=gold,
        retrieved_chunks=gold,
        reference="Paris",
    )
    assert "context_faithfulness" in rag_eval["metrics"]
    assert rag_eval["metrics"]["faithfulness"] == rag_eval["metrics"]["context_faithfulness"]
    assert rag_eval["metrics"]["context_recall"] > 0.0

    # Reference fallback when no gold or retrieved context exists
    ref_fallback = evaluator.evaluate_answer_against_evidence(
        question=q,
        answer="The capital of France is Paris.",
        evidence_chunks=[],
        retrieved_chunks=[],
        reference="The capital of France is Paris.",
    )
    assert ref_fallback["details"]["evidence_basis"] == "reference_fallback"
    assert ref_fallback["metrics"]["faithfulness"] > 0.5


def test_strict_question_level_isolation(vector_store, embedding_manager):
    """Retrieval across semantic, bm25, hybrid, and reranking must never leak chunks across question_ids."""
    chunks = [
        {
            "id": "q1_gold_0",
            "document_id": "doc_q1",
            "question_id": "q-1",
            "filename": "q1.txt",
            "chunk_index": 0,
            "content": "Arthur's Magazine (1844-1846) was an American literary periodical published in Philadelphia.",
        },
        {
            "id": "q1_gold_1",
            "document_id": "doc_q1",
            "question_id": "q-1",
            "filename": "q1.txt",
            "chunk_index": 1,
            "content": "First for Women is a women's magazine started in 1989.",
        },
        {
            "id": "q2_gold_0",
            "document_id": "doc_q2",
            "question_id": "q-2",
            "filename": "q2.txt",
            "chunk_index": 0,
            "content": "Arthur's Magazine featured essays and Philadelphia magazine history in 1845.",
        },
        {
            "id": "q2_gold_1",
            "document_id": "doc_q2",
            "question_id": "q-2",
            "filename": "q2.txt",
            "chunk_index": 1,
            "content": "Another unrelated magazine published in Boston in 1920.",
        },
    ]
    embs = embedding_manager.get_embeddings([c["content"] for c in chunks])
    vector_store.add_chunks(chunks, embs, document_id="benchmark_corpus")

    retriever = Retriever(vector_store=vector_store, embedding_manager=embedding_manager, reranker=Reranker())

    for mode, rerank in [("semantic", False), ("bm25", False), ("hybrid", False), ("hybrid", True)]:
        res_q1 = retriever.retrieve(
            query="Which magazine was started first, Arthur's Magazine or First for Women?",
            top_k=5,
            mode=mode,
            use_reranking=rerank,
            question_id="q-1",
        )
        assert len(res_q1) == 2, f"Expected 2 isolated chunks for q-1 in mode={mode}, rerank={rerank}"
        assert all(c.question_id == "q-1" for c in res_q1)

        # Nonexistent question_id must return empty list rather than leaking other questions' chunks
        res_missing = retriever.retrieve(
            query="Arthur's Magazine",
            top_k=5,
            mode=mode,
            use_reranking=rerank,
            question_id="q-missing",
        )
        assert res_missing == []

    pipeline = RAGPipeline(
        retriever=retriever,
        llm_client=LLMClient(backend="simulation", model="llama3-8b-8192"),
        embedding_manager=embedding_manager,
    )
    ans = pipeline.answer_with_rag(
        question="Which magazine was started first?",
        top_k=5,
        retrieval_mode="hybrid",
        use_reranking=True,
        question_id="q-1",
    )
    assert ans.retrieved_chunks is not None
    assert len(ans.retrieved_chunks) == 2
    assert all(c.question_id == "q-1" for c in ans.retrieved_chunks)


def test_prepare_real_benchmarks_halueval_not_nested(tmp_path, monkeypatch):
    """load_halueval_qa must produce a flat list[str] for gold_context, not nested lists."""
    halu_file = tmp_path / "halueval_qa_data.json"
    records = [
        {
            "knowledge": "Paragraph one about optics.\n\nParagraph two about lasers.",
            "question": "What are lasers used for?",
            "right_answer": "Precision optics and coherent light generation.",
            "hallucinated_answer": "Lasers were invented in 1400.",
        }
    ]
    halu_file.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    monkeypatch.setattr(prepare_real_benchmarks, "HALUEVAL_JSONL", halu_file)

    items = prepare_real_benchmarks.load_halueval_qa()
    assert len(items) == 1
    gold_ctx = items[0]["gold_context"]
    assert isinstance(gold_ctx, list)
    assert all(isinstance(p, str) for p in gold_ctx)
    assert gold_ctx == ["Paragraph one about optics.", "Paragraph two about lasers."]


def test_run_real_experiment_pipeline_and_disk_cache(tmp_path, vector_store):
    """run_experiment_suite executes all 6 conditions, isolates contexts, handles baseline, and hits DiskCache."""
    rag_file = tmp_path / "ragtruth_sample.json"
    halu_file = tmp_path / "halueval_sample.json"
    out_dir = tmp_path / "experiments"

    rag_file.write_text(
        json.dumps([
            {
                "id": "rt-1",
                "benchmark": "RAGTruth",
                "question": "What does FAISS IndexFlatIP compute?",
                "gold_context": [
                    "FAISS IndexFlatIP performs exhaustive exact search by calculating the inner product between vectors."
                ],
                "ground_truth_answer": "It computes exact inner products between query and stored vectors.",
                "task": "question_answering",
            }
        ]),
        encoding="utf-8",
    )
    halu_file.write_text(
        json.dumps([
            {
                "id": "he-1",
                "benchmark": "HaluEval",
                "question": "When was Arthur's Magazine published?",
                "gold_context": [
                    "Arthur's Magazine (1844-1846) was an American literary periodical published in Philadelphia."
                ],
                "ground_truth_answer": "1844 to 1846",
                "task": "question_answering",
            }
        ]),
        encoding="utf-8",
    )

    summary1 = run_real_experiment.run_experiment_suite(
        ragtruth_path=rag_file,
        halueval_path=halu_file,
        output_dir=out_dir,
        backend="simulation",
        retrieval_scope="isolated",
        model="llama3-8b-8192",
        max_items=2,
        n_bootstraps=50,
        use_cache=True,
    )

    raw_file = out_dir / "simulation_benchmark_raw.jsonl"
    summary_file = out_dir / "simulation_benchmark_summary.json"
    cache_file = tmp_path / "cache" / "llm_cache.jsonl"

    assert raw_file.exists()
    assert summary_file.exists()
    assert cache_file.exists()
    assert summary1["total_questions_evaluated"] == 2

    raw_rows = [json.loads(line) for line in raw_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(raw_rows) == 2

    for row in raw_rows:
        qid = row["question_id"]
        conds = row["conditions"]
        assert set(conds.keys()) == {c[0] for c in run_real_experiment.CONDITIONS}
        assert conds["unaugmented_baseline"]["num_retrieved"] == 0
        assert conds["unaugmented_baseline"]["cached"] is False
        for ckey, cdata in conds.items():
            if ckey != "unaugmented_baseline":
                assert cdata["num_retrieved"] >= 1
                assert all(ch["question_id"] == qid for ch in cdata["retrieved_chunks"])

    # Second run should hit DiskCache for all 2 * 6 conditions
    summary2 = run_real_experiment.run_experiment_suite(
        ragtruth_path=rag_file,
        halueval_path=halu_file,
        output_dir=out_dir,
        backend="simulation",
        retrieval_scope="isolated",
        model="llama3-8b-8192",
        max_items=2,
        n_bootstraps=50,
        use_cache=True,
    )
    cached_rows = [json.loads(line) for line in raw_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in cached_rows:
        for cdata in row["conditions"].values():
            assert cdata["cached"] is True
    assert summary2["condition_results"] == summary1["condition_results"]


def test_validate_judge_dataset_resolution_and_report(tmp_path):
    """validate_judge.py prefers ragtruth_judge_validation_real.json when present and produces valid metrics."""
    bench_dir = tmp_path / "benchmarks"
    bench_dir.mkdir()
    fallback = bench_dir / "judge_validation_100.json"
    fallback.write_text("[]", encoding="utf-8")

    # Without real file, falls back to judge_validation_100.json
    assert validate_judge.resolve_default_validation_dataset(bench_dir) == fallback

    # With generated human-labelled file, prefers ragtruth_judge_validation_real.json
    real_val = bench_dir / "ragtruth_judge_validation_real.json"
    real_samples = [
        {
            "id": "rt-val-1",
            "domain": "Science",
            "question": "What orbits Earth?",
            "context": "The Moon is Earth's only natural satellite and orbits Earth.",
            "answer": "The Moon orbits Earth as its natural satellite.",
            "human_ground_truth": 1,
            "hallucination_type": "none",
        },
        {
            "id": "rt-val-2",
            "domain": "Science",
            "question": "When was JWST launched?",
            "context": "James Webb Space Telescope was launched in December 2021.",
            "answer": "James Webb Space Telescope was launched in 1995.",
            "human_ground_truth": 0,
            "hallucination_type": "baseless_info_or_evident_conflict",
        },
    ]
    real_val.write_text(json.dumps(real_samples), encoding="utf-8")
    assert validate_judge.resolve_default_validation_dataset(bench_dir) == real_val

    out_report = tmp_path / "report.json"
    report = validate_judge.validate_nli_judge(real_val, decision_threshold=0.70, output_path=out_report)
    assert out_report.exists()
    assert report["sample_size"] == 2
    assert report["metrics"]["accuracy"] == 1.0
    assert report["metrics"]["cohens_kappa"] == 1.0
