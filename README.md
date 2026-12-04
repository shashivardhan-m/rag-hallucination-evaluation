# Evaluation and Hallucination Mitigation in Retrieval-Augmented Generation (RAG)

A research-oriented framework for evaluating factual grounding and hallucinations in Large Language Model (LLM) responses, with a focus on comparing closed-book generation against Retrieval-Augmented Generation (RAG).

**Project status: Under development**

---

## 1. Overview

Large Language Models can generate answers that sound convincing but contain unsupported, incorrect, or fabricated information. Retrieval-Augmented Generation attempts to reduce this problem by supplying relevant external context to the model before it generates an answer.

However, adding retrieval does not automatically guarantee factual accuracy. A RAG system can retrieve irrelevant passages, miss important evidence, or generate claims that are not supported by its retrieved context.

This project aims to build an evaluation framework that measures these problems and investigates how retrieval strategies affect answer faithfulness.

The framework is designed to compare:

- Closed-book LLM generation without retrieved context.
- Dense retrieval-based RAG.
- Different retrieval depths (Top-K).
- Hybrid dense and sparse retrieval.
- Hybrid retrieval with cross-encoder reranking.

The project also includes claim-level evaluation and a hallucination error taxonomy.

**Important:** The framework is under active development. The experimental pipeline and evaluation methodology are still being validated. No final real-model performance claims are made in this README.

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

## 4. Retrieval Configurations

The planned experiment compares six configurations.

| ID | Configuration | Retrieval method |
|---|---|---|
| C1 | Closed-book baseline | No retrieval |
| C2 | Dense RAG, K=1 | Semantic retrieval |
| C3 | Dense RAG, K=3 | Semantic retrieval |
| C4 | Dense RAG, K=5 | Semantic retrieval |
| C5 | Hybrid RAG, K=5 | Dense + BM25 |
| C6 | Hybrid RAG + Reranker, K=5 | Hybrid retrieval + cross-encoder |

The objective is to determine whether different retrieval strategies produce measurable differences in factual grounding.

These configurations describe the intended experimental design. They should not be interpreted as completed or validated experimental results.

---

## 5. Hallucination Evaluation

The evaluation component examines generated answers at the claim level.

The intended approach is to:

1. Split generated answers into individual claims.
2. Compare each claim against the retrieved context.
3. Use Natural Language Inference (NLI) to estimate whether the context supports the claim.
4. Calculate the proportion of supported claims.
5. Classify unsupported claims into error categories.

### Hallucination taxonomy

| Category | Description |
|---|---|
| Intrinsic contradiction | A claim directly contradicts the supplied context. |
| Extrinsic extrapolation | A claim introduces information that is not supported by the context. |
| Entity fabrication | An unsupported entity, date, or numerical value is introduced. |
| Cross-chunk confusion | Information from separate passages is incorrectly combined. |
| Refusal failure | The model answers despite insufficient supporting evidence. |

Automated NLI scores are estimates of textual entailment, not definitive proof of factual correctness. Their reliability needs to be assessed against independently annotated examples.

---

## 6. Benchmark Datasets

The planned evaluation uses publicly available datasets.

### RAGTruth

RAGTruth is a benchmark for studying hallucinations in retrieval-augmented generation.

Source: https://huggingface.co/datasets/wandb/RAGTruth-processed (`data/test-00000-of-00001.parquet`)

The project investigates using its question, context, answer, and human-annotation information for evaluation. When prepared from the sourced parquet file (`prepare_real_benchmarks.py`), the judge validation subset (`ragtruth_judge_validation_real.json`) and the held-out evaluation subset (`ragtruth_qa_real.json`) are **separately sampled (disjoint by record ID and normalized question) from the same official RAGTruth source test file**—they are not separate official dataset splits.

### HaluEval

HaluEval is a benchmark designed to evaluate hallucination detection in generated text.

Source: https://github.com/RUCAIBox/HaluEval

The QA portion provides knowledge, questions, reference answers, and hallucinated answers.

### Dataset integrity

The benchmark preparation process must preserve the original dataset annotations and provenance. Evaluation questions must not receive their own target answer or gold passage through the retrieval index unless that passage is explicitly part of the experimental design.

Dataset splitting, retrieval exclusion, and annotation independence must be verified before reporting experimental results.

---

## 7. Statistical Evaluation

The planned statistical analysis includes:

**Question-level bootstrap confidence intervals**

Used to estimate uncertainty around mean faithfulness scores.

**McNemar's paired test**

Used to compare paired binary outcomes between the baseline and individual RAG configurations.

**Holm-Bonferroni correction**

Used to control the family-wise error rate when conducting multiple comparisons.

Statistical significance should only be reported after the underlying observations, paired outcomes, and test assumptions have been verified.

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

**Reproducibility warning:** These commands invoke the repository's existing scripts. Their successful execution and scientific validity have not yet been independently established. The real-model experiment should not be considered reproducible until its execution, outputs, and evaluation checks have been verified.

---

## 12. Current Limitations

The project is still under development.

The following areas require further verification:

- Reliable execution of all six experimental configurations.
- Correct question-level separation of retrieval contexts.
- Functional persistent caching.
- Validation of real LLM inference rather than simulation.
- Independent validation of the NLI evaluator.
- Automated tests covering retrieval, generation, evaluation, and statistical analysis.
- Consistency between raw experiment outputs, summary reports, and documentation.

No claim of statistically significant hallucination reduction is made at this stage.

---

## 13. Future Work

1. Complete and validate the real-model experimental pipeline.
2. Implement strict question-level retrieval isolation.
3. Validate the NLI judge against independent human annotations.
4. Expand evaluation across benchmark datasets.
5. Compare dense, sparse, and hybrid retrieval strategies.
6. Perform error analysis on unsupported claims.
7. Improve experiment reproducibility and automated testing.
8. Publish verified results with raw outputs and statistical reports.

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
