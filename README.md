# Evaluation and Hallucination Mitigation in Retrieval-Augmented Generation (RAG)

A research-oriented framework for evaluating factual grounding and hallucinations in Large Language Model (LLM) responses, with a focus on comparing closed-book generation against Retrieval-Augmented Generation (RAG).

**Project status: Core evaluation framework implemented; full-scale real-LLM empirical benchmark pending external model runs and sourced raw datasets**

---

## 1. Overview

Large Language Models can generate answers that sound convincing but contain unsupported, incorrect, or fabricated information. Retrieval-Augmented Generation (RAG) attempts to reduce this problem by supplying relevant context to the model before it generates an answer.

However, adding retrieval does not automatically guarantee factual accuracy. A RAG system can retrieve less relevant passages, miss supporting evidence within long contexts, or generate claims that are not entailed by its retrieved context.

This repository implements an evaluation framework to compare generation and retrieval strategies under controlled, strict-inference conditions:

- Closed-book LLM generation without retrieved context.
- Dense retrieval-based RAG across retrieval depths (`K=1`, `K=3`, `K=5`).
- Hybrid dense (`BAAI/bge-base-en-v1.5`) and sparse (`BM25`) retrieval (`K=5`).
- Hybrid retrieval with cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`, `K=5`).

The implemented pipeline includes claim-level NLI evaluation (`cross-encoder/nli-deberta-v3-small`), a hallucination error taxonomy, deterministic configuration-hashed caching, strict question-level retrieval isolation, fail-closed model loading/inference checks, and paired statistical tests.

**Important distinction between simulation and real-model results:** This repository separates offline simulation scripts (`backend/scripts/run_benchmark.py`) from the strict real-inference experimental runner (`backend/scripts/run_real_experiment.py`). Any offline simulation artifacts (`benchmark_summary.json`, `benchmark_run_results.jsonl`, or earlier `"llm_backend": "simulation"` runs) are synthetic/offline checks—not empirical evidence of real LLM behavior. No large-scale real-LLM performance claims are made in this README.

---

## 2. Research Objectives

1. Compare the factual faithfulness of closed-book generation and RAG-based generation.
2. Investigate how retrieval depth affects answer grounding.
3. Compare dense retrieval with hybrid retrieval.
4. Evaluate whether cross-encoder reranking improves the relevance of retrieved evidence.
5. Identify unsupported claims and classify hallucination patterns.
6. Develop a reproducible evaluation pipeline using publicly available benchmark datasets.
7. Examine the reliability of automated NLI-based faithfulness evaluation.

---

## 3. System Architecture

The project contains a full-stack application with a Python backend and React frontend.

### Main components

| Component | Technology |
|---|---|
| Backend API | FastAPI |
| Frontend | React, TypeScript |
| Vector database | FAISS |
| Dense embeddings | BAAI/bge-base-en-v1.5 |
| Sparse retrieval | BM25 |
| Reranking | Cross-Encoder |
| LLM inference | Groq, OpenAI, Ollama and other supported backends |
| Claim verification | NLI Cross-Encoder |
| Evaluation | Python, NumPy, scikit-learn |
| Statistical analysis | Bootstrap, McNemar test, Holm-Bonferroni correction |

### Evaluation workflow

1. Load benchmark questions and their associated context.
2. Generate a closed-book answer without retrieval.
3. Generate answers using different RAG configurations.
4. Extract answer claims.
5. Compare claims against the supplied evidence.
6. Calculate faithfulness metrics.
7. Classify unsupported claims.
8. Store experiment outputs for analysis.

---

## 4. Retrieval Configurations and Scope

`run_real_experiment.py` (and the offline simulation script `run_benchmark.py`) compares six experimental conditions on identical questions:

| Key | Configuration | Retrieval method |
|---|---|---|
| `unaugmented_baseline` | Closed-book baseline | No retrieval |
| `dense_rag_k1` | Dense RAG, `K=1` | FAISS inner-product dense retrieval (`BAAI/bge-base-en-v1.5`) |
| `dense_rag_k3` | Dense RAG, `K=3` | FAISS inner-product dense retrieval |
| `dense_rag_k5` | Dense RAG, `K=5` | FAISS inner-product dense retrieval |
| `hybrid_rag_k5` | Hybrid RAG, `K=5` | Dense + BM25 hybrid retrieval |
| `hybrid_rerank_k5` | Hybrid RAG + Reranker, `K=5` | Hybrid retrieval + `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking |

### Question-level retrieval isolation

Strict question-level isolation is implemented across the indexing, retrieval, and pipeline layers:

1. `initialize_knowledge_base()` chunks and indexes each benchmark item's `gold_context` passages tagged with its `question_id`.
2. `FAISSVectorStore.search()` (`backend/app/core/vector_store.py`) scans the full index when a `question_id` filter is active and retains only vectors where `meta.get("question_id") == question_id`.
3. `Retriever.retrieve()` (`backend/app/core/retriever.py`) restricts candidate passages to matching `question_id` metadata before BM25 scoring, hybrid score fusion, and CrossEncoder reranking.
4. `RAGPipeline.answer_with_rag()` (`backend/app/core/rag_pipeline.py`) passes `question_id` into retrieval and enforces a final `[c for c in chunks if c.question_id == question_id]` guard before prompt assembly.

### Retrieval experimental limitation

Because `initialize_knowledge_base()` populates each `question_id` partition strictly with that question's own supplied `gold_context` passages (without mixing in passages from other questions or an external shared knowledge corpus), **the current RAG conditions test intra-question passage selection, chunk ranking, Top-K coverage, and context-grounded generation relative to closed-book generation—not retrieval accuracy over a shared, multi-document external corpus with cross-question distractors.**

---

## 5. Hallucination Evaluation

The evaluation component (`backend/app/core/evaluator.py`) scores generated answers at the claim level:

1. Split generated answers into individual claims.
2. Compare each claim against the retrieved context (or supplied reference context).
3. Use an NLI Cross-Encoder (`cross-encoder/nli-deberta-v3-small`) to score entailment and contradiction probabilities between context passages and each claim.
4. Calculate claim-level faithfulness (`faithfulness_score`) and convert to a binary faithful/hallucinated outcome using the configured `faithfulness_threshold` (`0.7` in `backend/app/config.py`).
5. Classify unsupported claims into hallucination categories, while tracking abstentions (appropriate vs. unnecessary).

### Strict-mode reliability and threshold configuration

- In strict real-inference mode (the default for `run_real_experiment.py` and `validate_judge.py`), failures to load `BAAI/bge-base-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, `cross-encoder/nli-deberta-v3-small`, or the requested LLM provider fail fast with explicit errors rather than silently falling back to heuristics or simulated responses.
- All evaluation thresholds (faithfulness, NLI entailment/contradiction, retrieval similarity proxies, refusal thresholds, and answerability heuristics) are centralized in `backend/app/config.py` and recorded inside `experiment_config.evaluator.thresholds` in experiment summaries.
- Embedding-similarity-based retrieval metrics are explicitly labeled as proxy metrics when independent passage-level relevance ground truth is absent.

### Hallucination taxonomy

| Category | Description |
|---|---|
| Intrinsic contradiction | A claim directly contradicts the supplied context. |
| Extrinsic extrapolation | A claim introduces information that is not supported by the context. |
| Entity fabrication | An unsupported entity, date, or numerical value is introduced. |
| Cross-chunk confusion | Information from separate passages is incorrectly combined. |
| Refusal failure | The model answers despite insufficient supporting evidence. |

Automated NLI scores are estimates of textual entailment, not definitive proof of factual correctness, and require validation against human annotations (`validate_judge.py`).

---

## 6. Benchmark Datasets and Provenance

The evaluation pipeline supports datasets prepared by `backend/scripts/prepare_real_benchmarks.py` and sampled by `backend/scripts/run_real_experiment.py`:

### RAGTruth

- Source: `wandb/RAGTruth-processed` (`data/test-00000-of-00001.parquet` on Hugging Face)
- **Validation vs. held-out separation:** When prepared from the official parquet source via `prepare_real_benchmarks.py`, the judge validation subset (`ragtruth_judge_validation_real.json`) and the held-out evaluation subset (`ragtruth_qa_real.json`) are **separately sampled (disjoint by record ID and normalized question) from the same official source test file (`data/test-00000-of-00001.parquet`)**—they are **not** separate official dataset splits.
- **How held-out RAGTruth items are evaluated:** In `run_real_experiment.py`, held-out RAGTruth records provide `question` and `gold_context` so the **model under test generates fresh answers** across all experimental conditions (`ground_truth_answer` is empty on official RAGTruth test items; historical source model outputs are kept only in `_source_output` for provenance and are **not** scored as the evaluated LLM's answers).

### HaluEval QA

- Source: `RUCAIBox/HaluEval` (`data/qa_data.json` on GitHub)
- Provides knowledge context, question, reference answer (`ground_truth_answer`), and historical hallucinated answer (`_source_hallucinated_answer` provenance only). Like RAGTruth, `run_real_experiment.py` evaluates newly generated answers from the configured LLM against each question's context.

### Committed data vs. full sourced datasets

- `backend/data/benchmarks/sources.json` records dataset provenance (`data/test-00000-of-00001.parquet` and `data/qa_data.json`).
- Because large raw source files are not bundled in Git, the committed `backend/data/benchmarks/ragtruth_qa_real.json` currently contains placeholder/structural QA items unless regenerated from the downloaded official parquet using `prepare_real_benchmarks.py`.
- `backend/data/benchmarks/judge_validation_100.json` provides 100 labeled claim-faithfulness examples (`VAL-001` through `VAL-100`) used by `validate_judge.py` (`make validate`), which explicitly checks for zero overlap against held-out benchmark sets (`ragtruth_qa_real.json`, `halueval_qa_real.json`).

---

## 7. Statistical Evaluation

The statistical analysis module (`backend/app/utils/statistical_tests.py`) implements:

- **Question-level clustered bootstrap confidence intervals (`question_clustered_bootstrap`)**: Estimates 95% confidence intervals around mean condition faithfulness scores while preserving question-level clustering.
- **McNemar's paired test (`mcnemar_test(y_baseline, y_treatment)`)**: Directly compares paired binary faithfulness outcomes (`1` if `faithfulness >= faithfulness_threshold`, `0` otherwise) between the closed-book baseline and each RAG condition on identical questions. Uses an exact two-sided binomial test when discordant pairs `< 25`, Edwards' continuity-corrected chi-squared test otherwise, and validates equal-length, non-empty strictly binary `{0, 1}` inputs.
- **Holm-Bonferroni correction (`holm_bonferroni_correction`)**: Controls family-wise error rate across multiple RAG vs. baseline comparisons.
- **Cohen's Kappa (`cohens_kappa`)**: Measures agreement between automated NLI faithfulness judgments and human labels during judge validation.

Statistical significance in any experiment summary is valid only for the specific dataset records, sample size, and model configuration recorded in that run's `real_benchmark_summary.json`.

---

## 8. Technology Stack

- Python
- FastAPI
- React
- TypeScript
- FAISS
- Sentence Transformers
- BM25
- Hugging Face Transformers
- PyTorch
- Groq API
- OpenAI API
- Ollama
- NumPy
- Pandas
- scikit-learn
- Pytest

---

## 9. Repository Structure

```text
rag-hallucination-evaluation/
│
├── backend/
│   ├── app/
│   │   ├── core/
│   │   │   ├── embeddings.py
│   │   │   ├── evaluator.py
│   │   │   ├── rag_pipeline.py
│   │   │   ├── retriever.py
│   │   │   └── vector_store.py
│   │   │
│   │   ├── api/
│   │   ├── models/
│   │   └── utils/
│   │
│   ├── scripts/
│   │   ├── prepare_real_benchmarks.py
│   │   ├── run_real_experiment.py
│   │   ├── run_benchmark.py
│   │   └── validate_judge.py
│   │
│   ├── data/
│   │   ├── benchmarks/
│   │   ├── experiments/
│   │   └── cache/
│   │
│   ├── tests/
│   └── requirements.txt
│
├── frontend/
│
├── .github/
│   └── workflows/
│
├── Makefile
├── start.sh
└── README.md
```

This is a high-level representation; individual files and folders may change during development.

---

## 10. Installation

### Requirements

- Python 3.10 or newer
- Node.js 18 or newer
- npm
- Git

### Clone the repository

```bash
git clone https://github.com/shashivardhan-m/rag-hallucination-evaluation.git

cd rag-hallucination-evaluation
```

### Install backend dependencies

```bash
python -m venv .venv
```

Activate the environment.

macOS/Linux:

```bash
source .venv/bin/activate
```

Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r backend/requirements.txt
```

### Configure environment variables

Create a `.env` file using the configuration supported by the backend.

For cloud inference providers, configure the required API key. Never commit API keys or credentials to GitHub.

---

## 11. Development and Testing

The repository includes Makefile targets for development workflows.

Run the available test command:

```bash
make test
```

Run the judge validation script:

```bash
make validate
```

Run the simulation benchmark script (synthetic/pre-generated data only):

```bash
make benchmark-simulation
```

Run the strict real-model experiment (`run_real_experiment.py`):

```bash
make benchmark-real REAL_BACKEND=groq REAL_MODEL=llama3-8b-8192 REAL_MAX_ITEMS=60 REAL_SEED=42
```

#### Dataset sampling behavior

- When `--max-items` (`REAL_MAX_ITEMS`) is set without per-dataset limits, `run_real_experiment.py` performs deterministic seeded sampling (`--seed` / `REAL_SEED`, default `42`) with a balanced 50/50 split across RAGTruth and HaluEval (e.g., `REAL_MAX_ITEMS=60` selects `30` RAGTruth and `30` HaluEval records).
- If one dataset contains fewer records than its allocated share, the remaining budget is backfilled from the other dataset when available.
- Separate dataset limits can be specified explicitly with `--max-ragtruth` (`REAL_MAX_RAGTRUTH`) and `--max-halueval` (`REAL_MAX_HALUEVAL`).
- The actual selected counts per dataset (`dataset_selection.selected_counts`), `evaluated_benchmarks`, and any zero-record warnings are recorded in `experiment_config` and `real_benchmark_summary.json` so a single-dataset run is never misrepresented as evaluating both datasets.

Run the combined simulation or real workflows:

```bash
make reproduce-simulation
make reproduce-real REAL_BACKEND=groq REAL_MODEL=llama3-8b-8192
```

### Simulation vs. real-model outputs

- **Simulation artifacts** (`make benchmark-simulation` -> `backend/data/experiments/benchmark_summary.json`, `benchmark_run_results.jsonl`, and pre-generated study files): Generated without live LLM inference (`run_benchmark.py`) for pipeline/statistical testing only. They **must not** be presented as empirical LLM findings.
- **Real-model artifacts** (`make benchmark-real` -> `backend/data/experiments/real_benchmark_summary.json`, `real_benchmark_raw.jsonl`): Produced by `run_real_experiment.py`, which writes `experiment_config`, `fallback_status`, `dataset_selection`, and `config_hash` (tracking prompt template, retrieval algorithm, RAG pipeline, and experiment versions) so cached answers invalidate whenever pipeline logic or parameters change.
- Note that CI validates unit tests, strict-mode failure paths, mocked real-inference integration, NLI judge validation, and the offline simulation check—without calling paid external LLM APIs. Real-model runs require valid provider credentials (or a local Ollama/Hugging Face model) and non-placeholder benchmark data prepared via `prepare_real_benchmarks.py`.

---

## 12. Current Limitations

While the core evaluation pipeline, strict-mode guards, question-level isolation, deterministic caching, and automated tests are implemented, the following scientific and operational limitations apply:

1. **Intra-question retrieval scope:** Retrieval operates strictly within each question's supplied `gold_context` passages rather than an open shared corpus containing cross-question distractor documents.
2. **Real-LLM empirical coverage:** No large-scale real-LLM benchmark over sourced RAGTruth parquet + HaluEval QA data using external instruction-tuned providers (`groq`, `openai`, or `ollama`) has been completed and published in this repository yet (the committed `ragtruth_qa_real.json` contains placeholder questions until `prepare_real_benchmarks.py` runs against the downloaded parquet, and prior `backend/data/experiments/real_benchmark_summary.json` recorded `"llm_backend": "simulation"` while `pilot_strict_verify` tested only 2 questions on `distilgpt2`).
3. **Dataset and judge validation scope:** `make validate` currently evaluates strict NLI agreement on the 100 in-repo examples in `judge_validation_100.json`; running validation against `ragtruth_judge_validation_real.json` requires preparing the official RAGTruth parquet locally.
4. **Runtime requirements:** Running strict real-model experiments requires external LLM credentials (`GROQ_API_KEY`, `OPENAI_API_KEY`), a pulled Ollama model, or local Hugging Face generation weights alongside `BAAI/bge-base-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, and `cross-encoder/nli-deberta-v3-small`.

No claim of empirical large-scale real-LLM hallucination reduction is made until sourced-dataset real-model experiments are executed and verified.

---

## 13. Next Research Steps

1. Prepare full sourced benchmark datasets from the official RAGTruth parquet (`data/test-00000-of-00001.parquet`) and HaluEval QA (`data/qa_data.json`) using `prepare_real_benchmarks.py`.
2. Validate strict NLI judge agreement on the independently sampled `ragtruth_judge_validation_real.json` subset (without touching `held_out_test` data).
3. Run balanced real-model experiments (`run_real_experiment.py`) with instruction-tuned LLMs (Groq, OpenAI, or Ollama) across all six conditions and publish raw JSONL outputs alongside summary statistics.
4. Extend the retrieval setup to evaluate shared-corpus indexing with controlled cross-question distractors alongside intra-question ranking.
5. Perform manual error-taxonomy audits on sampled unsupported claims from real LLM outputs.

---

## 14. References

1. Lewis et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS.
2. Gao et al. (2023). Retrieval-Augmented Generation for Large Language Models: A Survey.
3. Es et al. (2023). RAGAS: Automated Evaluation of Retrieval Augmented Generation.
4. Zhang et al. (2023). Siren's Song in the AI Ocean: A Survey on Hallucination in Large Language Models.
5. McNemar (1947). Note on the sampling error of the difference between correlated proportions or percentages.
6. Holm (1979). A simple sequentially rejective multiple test procedure.

---

## 15. License

This project is distributed under the MIT License.
