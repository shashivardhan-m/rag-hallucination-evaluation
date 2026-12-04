"""Pytest suite for the RAG hallucination evaluator pipeline."""
import json
import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app.core.embeddings import get_embedding_manager
from app.core.evaluator import get_evaluator
from app.core.rag_pipeline import get_rag_pipeline
from app.core.vector_store import get_vector_store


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


@pytest.fixture(scope="session")
def vector_store():
    """Fixture providing a VectorStore instance."""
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
        "What is the theory of relativity?"
    ]


@pytest.fixture(scope="session")
def sample_answers():
    """Fixture providing sample answers for testing."""
    return [
        "The capital of France is Paris.",
        "Gravity is the force that attracts objects toward the center of the Earth.",
        "Quantum mechanics describes the behavior of particles at the atomic and subatomic scale.",
        "Hamlet was written by William Shakespeare.",
        "Relativity describes the relationship between space and time."
    ]


@pytest.fixture(scope="session")
def sample_contexts():
    """Fixture providing sample contexts for testing."""
    return [
        "France is a country in Europe. Its capital is Paris.",
        "Gravity is a fundamental force of nature that attracts objects with mass.",
        "Quantum mechanics emerged in the early 20th century with contributions from Niels Bohr and others.",
        "Shakespeare's Hamlet is a tragedy about the Prince of Denmark.",
        "Einstein's theory of relativity revolutionized our understanding of space, time, and gravity."
    ]
