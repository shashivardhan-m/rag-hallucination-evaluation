# RAG Hallucination Evaluation Platform

A full-stack, reproducible research framework for evaluating retrieval quality and factual faithfulness in Retrieval-Augmented Generation (RAG) relative to closed-book LLM generation, featuring shared-corpus retrieval benchmarking, claim-level NLI verification, fail-closed inference guarantees, and paired statistical hypothesis testing.

> **Documentation Index:**  
> [`AUDIT_REPORT.md`](AUDIT_REPORT.md) (full engineering & scientific audit) · [`METHODOLOGY.md`](METHODOLOGY.md) (pipeline, metrics, 3-way split protocol, statistical tests) · [`EXPERIMENT_RESULTS.md`](EXPERIMENT_RESULTS.md) (verified outputs & provenance) · [`LIMITATIONS.md`](LIMITATIONS.md) (known caveats & scope constraints)

---

## 1. Current Project Status & Scientific Integrity Separation

| Stream | Status | Provenance & Evidence |
|---|---|---|
| **Core RAG & Evaluation Platform** | **Implemented & Tested** | FastAPI backend, React/TypeScript UI, FAISS `IndexFlatIP` + `BM25Okapi` + `ms-marco-MiniLM-L-6-v2` reranking + `nli-deberta-v3-small` judge (`pytest backend/tests/ -m "not paid_api"`, `vite build`, `tsc -b`, `oxlint`) |
| **Shared-Corpus Retrieval Benchmark** | **Completed (Real Models)** | `N = 250` held-out queries (`450` sourced chunks, `query_id_filtering = false`) with real `BAAI/bge-base-en-v1.5`, `BM25Okapi`, and `ms-marco-MiniLM-L-6-v2` ([`shared_corpus_retrieval_results.json`](backend/data/experiments/shared_corpus_retrieval_results.json)) |
| **NLI Judge Validation (3-Way Disjoint)** | **Completed (Real NLI Model)** | Calibrated strictly on `ragtruth_calibration_real.json` (`N=25`); independently validated on `ragtruth_judge_validation_real.json` (`N=25`): **88.0% Accuracy**, **0.880 Macro F1**, **$\kappa = 0.760$** ([`judge_validation_report.json`](backend/data/benchmarks/judge_validation_report.json)) |
| **End-to-End External-LLM Comparison** | **Pending Provider Credentials / Pull Model** | Harness supports fair 5-way comparison + `K=1,3` ablations (`run_real_experiment.py --strict`); blocked locally because `GROQ_API_KEY`, `OPENAI_API_KEY`, and pulled Ollama models are absent. Never backfilled with simulation |
| **Offline Simulation Archive** | **Archived (`is_simulation = true`)** | Synthetic/template runs (`run_benchmark.py`, historical `benchmark_summary.json`, `comprehensive_research_summary.json`) kept solely for CI/harness verification—**not empirical LLM evidence** |

---

## 2. Summary of Verified Non-LLM Empirical Results

### Shared-Corpus Retrieval (`query_id_filtering = false`, $N = 250$ Held-Out Queries, $K = 5$)

| Strategy | Recall@5 (95% CI) | Precision@5 | MRR@5 | nDCG@5 | HitRate@5 | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|
| **BM25 Sparse Retrieval** | 0.8853 `[0.853, 0.920]` | 0.3024 | 0.9214 | 0.8781 | 0.9600 | 26.23 ms |
| **Dense Retrieval (`BAAI/bge-base-en-v1.5`)** | **0.9907** `[0.979, 0.999]` | **0.3560** | 0.9940 | **0.9895** | 0.9960 | 79.66 ms |
| **Weighted Hybrid (`bm25_weight=0.35`)** | 0.9747 `[0.959, 0.988]` | 0.3448 | 0.9833 | 0.9687 | 0.9960 | 98.45 ms |
| **Hybrid + Cross-Encoder Rerank** | 0.9840 `[0.973, 0.992]` | 0.3504 | **1.0000** | 0.9877 | **1.0000** | 360.08 ms |

### NLI Faithfulness Judge Validation (`cross-encoder/nli-deberta-v3-small`)

- **Pre-fix baseline (`judge_validation_report_baseline.json`, $N=50$):** Accuracy `56.0%`, Macro F1 `0.454`, $\kappa = 0.120$ `[-0.155, 0.395]`.
- **Independent 3-way post-fix validation (`judge_validation_report.json`, $N=25$ held out from `N=25` calibration split):** Threshold calibrated at `0.70` -> **Accuracy `88.0%` `[70.04%, 95.83%]`**, **Macro F1 `0.880` `[0.7243, 1.000]`**, **Cohen's $\kappa = 0.760$ `[0.506, 1.000]`** (`TN=11, FP=1, FN=2, TP=11`), zero ID/question overlap across calibration, validation, and held-out test files (`sources.json`).

See [`EXPERIMENT_RESULTS.md`](EXPERIMENT_RESULTS.md) for complete tables ($K=1,3,5$), per-class precision/recall, uncertainty counts, and exact commands.

---

## 3. Architecture & Implemented Pipelines

- **Backend (`backend/app/`):** FastAPI application providing document ingestion (`/api/documents`), retrieval search (`/api/retrieval`), real-inference QA (`/api/qa`), NLI evaluation (`/api/evaluation`), automated ablations (`/api/experiments`), analytics (`/api/analytics`), runtime settings (`/api/settings`), and live provenance-aware markdown/CSV/JSON exports (`/api/reports`).
- **Frontend (`frontend/src/`):** React 19 + TypeScript + Vite interactive UI with Document Manager, QA Playground, Evidence Panel, Claim-Level Evaluator, Experiment Lab, Analytics, and Settings.
- **Fair Multi-Condition Experiment Runner (`backend/scripts/run_real_experiment.py`):** Evaluates `unaugmented_baseline`, `dense_rag_k1`, `dense_rag_k3`, `dense_rag_k5`, `bm25_rag_k5`, `hybrid_rag_k5`, and `hybrid_reranker_k5` with `--retrieval-scope isolated|shared_corpus`, deterministic `temperature = 0.0`, config-hashed caching, token/cost/latency tracking, clustered bootstrap 95% CIs, exact/continuity-corrected two-argument `mcnemar_test(y_baseline, y_treatment)`, and Holm-Bonferroni correction. Independently reports **Gold-Evidence Factual Support** (common gold basis across closed-book and RAG), **Retrieved-Context Faithfulness** (exact retrieved chunks for RAG; `N/A` for closed-book; no gold substitution on empty retrieval), **Retrieval Relevance**, and **Answer Correctness** (see [`METHODOLOGY.md`](METHODOLOGY.md)).

---

## 4. Quick Start & Reproducible Workflows

### Backend Setup & Verification

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt

# Run full offline test suite (no paid external API keys required)
make test
```

### Benchmark Dataset Preparation, Shared-Corpus Retrieval, and NLI Validation

```bash
# 1. Regenerate disjoint 3-way RAGTruth splits (cal=25, val=25, test=100) + HaluEval QA (150)
#    (Requires local ragtruth_processed_test.parquet & halueval_qa_data.json; pre-generated splits are already committed)
python3 backend/scripts/prepare_real_benchmarks.py

# 2. Validate NLI judge with separate calibration + independent validation
make validate

# 3. Run shared-corpus retrieval evaluation across BM25, Dense, Hybrid, and Hybrid+Rerank
make evaluate-shared-corpus
```

### Running the Full External-LLM Experiment

Configure `GROQ_API_KEY`, `OPENAI_API_KEY`, or pull an Ollama model, then run:

```bash
make benchmark-real REAL_BACKEND=groq REAL_MODEL=llama3-8b-8192 REAL_MAX_ITEMS=60 REAL_SEED=42
```

For shared-corpus end-to-end LLM comparison:

```bash
python3 backend/scripts/run_real_experiment.py \
  --backend groq --model llama3-8b-8192 \
  --max-items 60 --retrieval-scope shared_corpus --strict
```

### Launching Full Stack UI & Backend Locally

```bash
./start.sh
```

- Frontend UI: `http://localhost:5173`
- Backend API Docs: `http://localhost:8000/docs`

---

## 5. License

Distributed under the MIT License.
