> **Historical document.** This describes a previous version. See [current results](EXPERIMENT_RESULTS.md) for the overlap audit, expanded benchmark and limitations.

# Reproducibility & Technical Audit Report

**Repository:** `rag-hallucination-evaluation` (`https://github.com/shashivardhan-m/rag-hallucination-evaluation.git`)  
**Starting Commit SHA:** `27996fef8141b59f935658228ccb323e20051afc` (branch `main`, clean working tree at start)  
**Audit Date:** 2026-12-05 (UTC+05:30)  
**Git Policy:** Local working tree changes only; no commits or pushes performed.

---

## 1. Environment & Dependency Inventory

| Component | Observed State | Notes |
|---|---|---|
| **Python** | `3.13.5` (`/Applications/Utilities/anaconda3/bin/python3`) | `pytest 8.3.4`, `fastapi`, `pydantic`, `pydantic_settings`, `sqlalchemy`, `sentence_transformers`, `faiss`, `numpy`, `rank_bm25`, `transformers`, `torch`, `openai`, `requests`, `rouge_score`, `sklearn`, `scipy`, `pandas`, `pyarrow`, `dotenv`, `httpx` installed |
| **Missing Python Packages** | `fitz` (`PyMuPDF`), `groq`, `bert_score` | `DocumentProcessor` requires `pypdf` or `PyMuPDF` for PDFs; `HallucinationEvaluator.compute_answer_correctness` falls back to `BAAI/bge-base-en-v1.5` cosine similarity when `bert_score` is absent; `LLMClient` (`groq`) raises `LLMProviderError(error_status="missing_credentials" / "missing_dependency")` fail-closed |
| **Node / Frontend** | `v22.23.1`, `npm 10.9.8` | Dependencies installed cleanly via `cd frontend && npm ci` (130 packages, 0 audit vulnerabilities) |
| **Local HuggingFace Cache** | Present (`~/.cache/huggingface/hub/`) | Cached weights verified offline: `BAAI/bge-base-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, `cross-encoder/nli-deberta-v3-small` |
| **External LLM Credentials / Ollama** | `GROQ_API_KEY` unset, `OPENAI_API_KEY` unset, `/usr/local/bin/ollama` has `0` pulled models | Live external-LLM benchmarking remains blocked until credentials or pulled Ollama weights are provided; fail-closed behavior verified |
| **Raw Benchmark Source Files** | `ragtruth_processed_test.parquet` and `halueval_qa_data.json` absent (gitignored) | Pre-generated disjoint JSON splits and `sources.json` are committed in `backend/data/benchmarks/` |

---

## 2. Commands Executed, Exit Codes, and Outcomes

| # | Command | Exit Code | Outcome Summary |
|---|---|---:|---|
| 1 | `cd backend && python3 -c "from app.main import app; from app.config import get_settings; print('App title:', app.title)"` | `0` | `App title: RAG Hallucination Evaluator` |
| 2 | `which ollama && ollama list` | `0` | `/usr/local/bin/ollama` installed; `0` models listed |
| 3 | `cd frontend && npm ci` | `0` | `added 130 packages, and audited 137 packages in 3s`, `found 0 vulnerabilities` |
| 4 | `cd frontend && npm run lint && npm run build` *(post-fix)* | `0` | `oxlint`: `0` errors, `8` warnings (down from `11` baseline); `tsc -b && vite build`: `2517` modules transformed, built in `351ms` (`dist/assets/index-DecjGyfl.js` 915.07 kB) |
| 5 | `cd backend && python3 -m pytest tests/ -v -m "not paid_api"` *(baseline)* | `0` | `78 passed in 122.89s (0:02:02)` |
| 6 | `cd backend && python3 -m pytest tests/ -v -m "not paid_api"` *(post-fix)* | `0` | `79 passed in 116.06s (0:01:56)` (includes new regression test `test_unsupported_claim_rate_and_simulation_session_tagging`) |
| 7 | Ephemeral `uvicorn app.main:app` (isolated scratch DB/FAISS/uploads) + `python3 tests/integration_test.py` | `0` | `27/27 checks passed` (Health, Upload 22 chunks, List, Retrieval score `0.7587`, Fail-closed Q&A `HTTP 503`, Explicit simulation Q&A `HTTP 200`, Evaluation 20 metrics, Metric defs, Analytics, CSV/JSON export, Delete) |
| 8 | `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 backend/scripts/validate_judge.py --strict --calibrate` | `0` | Reproduced `judge_validation_report_legacy25.json` with **0 byte diff** vs `HEAD`: Calibrated threshold `0.70` on `ragtruth_calibration_real.json` (`N=25`); validated on `ragtruth_judge_validation_real.json` (`N=25`): **Accuracy `88.0%` (`22/25`)**, **Macro F1 `0.880`**, **Cohen's $\kappa = 0.760$ `[0.506, 1.000]`**, `TN=11, FP=1, FN=2, TP=11` |
| 9 | `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 backend/scripts/evaluate_shared_corpus.py` | `0` | Reproduced all IR metrics, CIs, McNemar $p$-values, and Holm-Bonferroni adjusted $p$-values identically across all 250 queries (`0` non-latency diffs in `shared_corpus_retrieval_raw.jsonl`); restored committed baseline files afterward so latency citations in docs stay aligned |
| 10 | `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 backend/scripts/run_benchmark.py --outdir .../scratch/sim_check` | `0` | Simulation archive harness verified (`N=300`, `is_simulation=True`): Baseline `20.0%` -> Dense `K=5` `54.0%` -> Hybrid `K=5` `54.3%` -> Hybrid+Rerank `K=5` `54.6%` |
| 11 | `python3 backend/scripts/run_real_experiment.py --backend groq --model llama3-8b-8192 --max-items 2 --retrieval-scope shared_corpus --strict --outdir .../scratch/real_blocked_check` | `1` | Fail-closed as required: `LLMProviderError: [groq/llama3-8b-8192] missing_credentials: GROQ_API_KEY is not configured for Groq backend.` |
| 12 | `python3 backend/scripts/prepare_real_benchmarks.py` | `1` | Fails cleanly with `FileNotFoundError` because gitignored `ragtruth_processed_test.parquet` is not downloaded locally |

---

## 3. Confirmed Bugs Found and Fixed

1. **`unsupported_claim_rate` always computed `0.0` in `backend/scripts/run_real_experiment.py` (L534–541):**
   - `HallucinationEvaluator.compute_claim_breakdown` writes `"status"` (`"entailed"`, `"contradiction"`, `"unsupported"`) on each entry in `claims_analysis`, whereas `run_condition` read `c.get("label", "")`. Whenever `claims` was non-empty, `unsupported_or_contradicted` summed to `0`.
   - **Fix:** Updated to check `str(c.get("status") or c.get("label") or "").lower()` and added a regression test in `backend/tests/test_shared_corpus_and_phase3.py`. Also updated the module docstring in `run_real_experiment.py` to list all 7 conditions including `BM25 RAG (K=5)`.
2. **Simulation QA sessions mislabeled as `"configured"` in `/api/analytics/model-comparison` (`backend/app/api/qa.py`, `backend/app/api/analytics.py`):**
   - `qa.py` stored `model_used = res.model` without a `simulation:` prefix when `backend == "simulation"`, causing `analytics.py:compare_models` (`"simulation" if "sim" in m.lower() else "configured"`) to report e.g. `llama3-8b-8192` under `backend="configured"`.
   - **Fix:** `qa.py` now consistently stores `f"{backend}:{model}"` (including `simulation:...`), and `analytics.py:compare_models` includes `"is_simulation": parsed_backend == "simulation"`. Verified via regression test.
3. **Relative `EXPERIMENTS_PATH` / `benchmarks` path failure outside `backend/` (`backend/app/config.py`, `backend/app/api/analytics.py`, `backend/app/api/reports.py`, `backend/app/api/experiments.py`):**
   - Default `EXPERIMENTS_PATH = "data/experiments"` failed to locate artifacts when the app or scripts were imported/started from repository root rather than `backend/`.
   - **Fix:** Added `resolve_backend_path(raw_path)` in `backend/app/config.py` and applied it across `analytics.py`, `reports.py`, and `experiments.py` (preserving absolute `tmp_path` overrides in tests). Also removed unused imports (`shutil` in `documents.py`, `os` in `experiments.py`, `format_metrics_report` and duplicate inner imports in `reports.py`).
4. **Global `vector_store` pollution / skipped indexing in `POST /api/experiments/run` (`backend/app/api/experiments.py`):**
   - When `benchmark_dataset` was supplied, `_run_experiment_pipeline` skipped indexing benchmark passages whenever `vector_store` already contained user documents, and otherwise mutated the global singleton.
   - **Fix:** Benchmark-dataset API experiments now build an isolated `FAISSVectorStore.create_isolated()` + `Retriever` + `RAGPipeline`.
5. **Stale unconfigured Q&A check in `backend/tests/integration_test.py`:**
   - Updated the `!HAS_LLM` path to assert fail-closed `HTTP 503` on unconfigured `/api/qa/ask` and `HTTP 200` only when explicitly requesting `llm_backend="simulation"`.
6. **Frontend Settings wiring, structured 503 error parsing, placeholder removal, and lint purity fixes:**
   - `frontend/src/api/client.ts`: `getErrorMessage` now extracts `detail.message` when FastAPI returns structured `LLMProviderError` dicts (e.g. HTTP 503), and removed unused `MetricTimeSeries` import.
   - `frontend/src/types/index.ts` & `frontend/src/pages/Settings.tsx`: Wired `reranker_model`, `ollama_base_url`, and optional `groq_api_key`/`openai_api_key` in `loadRemoteSettings` / `handleSaveAll`; replaced misleading `"Re-index started!"` toast with `"Model defaults saved (re-upload docs to re-embed)."` because no backend re-indexing endpoint exists.
   - `frontend/src/pages/ExperimentLab.tsx`: Replaced `r.metrics?.faithfulness ?? 0.8` fallback with `?? 0` so missing metrics are never rendered as `80%`.
   - `frontend/src/pages/Evaluation.tsx` & `frontend/src/pages/Dashboard.tsx`: Removed `Date.now()` / `new Date()` purity violations flagged by `oxlint`.
7. **Documentation factual corrections (`README.md`, `EXPERIMENT_RESULTS.md`, `RESEARCH_CONTRIBUTION.md`):**
   - Removed non-existent `--no-download` flag from `README.md` (`prepare_real_benchmarks.py` has no such CLI flag) and clarified raw parquet/JSONL prerequisites.
   - Populated verified confusion matrix `22 / 3 / 3 / 22` for `judge_validation_report_v2_50item.json` in `EXPERIMENT_RESULTS.md`.
   - Corrected `React 18` -> `React 19` and `81 automated unit and integration checks` -> `79 automated unit and integration checks` in `RESEARCH_CONTRIBUTION.md`.

---

## 4. Modified Files

| File | Purpose of Change |
|---|---|
| `backend/app/config.py` | Added `resolve_backend_path` helper |
| `backend/app/api/qa.py` | Always prefix `model_used` with `<backend>:` including `simulation:` |
| `backend/app/api/analytics.py` | Added `is_simulation` in `compare_models`; used `resolve_backend_path` |
| `backend/app/api/reports.py` | Used `resolve_backend_path`; removed unused/duplicate imports |
| `backend/app/api/documents.py` | Removed unused `shutil` import |
| `backend/app/api/experiments.py` | Isolated `FAISSVectorStore` for `benchmark_dataset` runs; used `resolve_backend_path`; removed unused `os` import |
| `backend/scripts/run_real_experiment.py` | Fixed `unsupported_claim_rate` (`status` vs `label`) and 7-condition docstring |
| `backend/tests/integration_test.py` | Updated `!HAS_LLM` Q&A check for fail-closed 503 + explicit simulation |
| `backend/tests/test_shared_corpus_and_phase3.py` | Added regression tests for `unsupported_claim_rate` and `simulation:` tagging |
| `frontend/src/api/client.ts` | Structured `detail.message` error parsing; removed unused import |
| `frontend/src/types/index.ts` | Extended `AppSettings` with `reranker_model`, `ollama_base_url`, API key fields |
| `frontend/src/pages/Settings.tsx` | Wired `reranker_model`, `ollama_base_url`, API keys, honest model-default save UI |
| `frontend/src/pages/ExperimentLab.tsx` | Changed missing faithfulness fallback from `0.8` to `0` |
| `frontend/src/pages/Evaluation.tsx` | Fixed `Date.now()` render purity warning |
| `frontend/src/pages/Dashboard.tsx` | Fixed `new Date()` `useState` purity warning |
| `README.md` | Removed invalid `--no-download` flag from `prepare_real_benchmarks.py` command |
| `EXPERIMENT_RESULTS.md` | Filled verified `22 / 3 / 3 / 22` confusion matrix for `judge_validation_report_v2_50item.json` |
| `RESEARCH_CONTRIBUTION.md` | Updated `React 18` -> `React 19` and `81` -> `79` pytest count |

---

## 5. Recalculated & Reproduced Metrics

### 5.1 Disjoint 3-Way Split & Dataset Integrity Verification
Recalculated directly from `backend/data/benchmarks/*.json`:
- `ragtruth_calibration_real.json`: `25` items (`16` faithful, `9` hallucinated)
- `ragtruth_judge_validation_real.json`: `25` items (`13` faithful, `12` hallucinated)
- `ragtruth_qa_real.json`: `100` items; `halueval_qa_real.json`: `150` items (`250` held-out test queries total)
- Pairwise ID and normalized-question intersections across all 4 files (`cal`, `val`, `rt_test`, `he_test`): **`0` overlaps across every pair**.

### 5.2 NLI Judge Validation & Calibration (`cross-encoder/nli-deberta-v3-small`)
Recalculated from `detailed_evaluations` and reproduced live with `validate_judge.py --strict --calibrate`:

| Artifact | $N$ | Threshold | TN / FP / FN / TP | Accuracy | Macro F1 | Cohen's $\kappa$ |
|---|---:|---:|---|---:|---:|---:|
| `judge_validation_report_baseline.json` *(historical pre-fix)* | 50 | `0.70` | `25 / 0 / 22 / 3` | `56.0%` | `0.454` | `0.120` |
| `judge_validation_report_v2_50item.json` *(historical 50-item)* | 50 | `0.70` | `22 / 3 / 3 / 22` | `88.0%` | `0.880` | `0.760` |
| `judge_validation_report_legacy25.json` *(3-way disjoint, reproduced live)* | **25** | **`0.70`** *(cal `N=25`)* | **`11 / 1 / 2 / 11`** | **`88.0%`** | **`0.880`** | **`0.760`** |

### 5.3 Shared-Corpus Retrieval Evaluation (`query_id_filtering = False`, $N = 250$ Queries, $450$ Chunks)
Recalculated from `shared_corpus_retrieval_raw.jsonl` (all means matched summary within `< 1e-4`) and reproduced live via `evaluate_shared_corpus.py` (`0` non-latency diffs across all 250 queries):

| $K$ | Strategy | Recall@$K$ | Precision@$K$ | MRR@$K$ | nDCG@$K$ | HitRate@$K$ | Baseline Latency (ms) | Reproduced Latency (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | BM25 Sparse Retrieval | 0.6707 | 0.9000 | 0.9000 | 0.9000 | 0.9000 | 26.23 | 21.81 |
| 1 | Dense Retrieval (BGE) | 0.7253 | 0.9920 | 0.9920 | 0.9920 | 0.9920 | 79.66 | 65.68 |
| 1 | Hybrid Retrieval (Dense + BM25) | 0.7107 | 0.9720 | 0.9720 | 0.9720 | 0.9720 | 98.45 | 83.67 |
| 1 | Hybrid + Cross-Encoder Reranking | 0.7307 | 0.9920 | 0.9920 | 0.9920 | 0.9920 | 140.65 | 118.64 |
| 3 | BM25 Sparse Retrieval | 0.8413 | 0.4653 | 0.9160 | 0.8536 | 0.9360 | 26.23 | 21.81 |
| 3 | Dense Retrieval (BGE) | 0.9827 | 0.5853 | 0.9940 | 0.9849 | 0.9960 | 79.66 | 65.68 |
| 3 | Hybrid Retrieval (Dense + BM25) | 0.9587 | 0.5586 | 0.9833 | 0.9594 | 0.9960 | 98.45 | 83.67 |
| 3 | Hybrid + Cross-Encoder Reranking | 0.9760 | 0.5760 | 0.9960 | 0.9814 | 0.9960 | 251.31 | 206.31 |
| 5 | BM25 Sparse Retrieval | 0.8853 | 0.3024 | 0.9214 | 0.8781 | 0.9600 | 26.23 | 21.81 |
| 5 | Dense Retrieval (BGE) | 0.9907 | 0.3560 | 0.9940 | 0.9895 | 0.9960 | 79.66 | 65.68 |
| 5 | Hybrid Retrieval (Dense + BM25) | 0.9747 | 0.3448 | 0.9833 | 0.9687 | 0.9960 | 98.45 | 83.67 |
| 5 | Hybrid + Cross-Encoder Reranking | 0.9840 | 0.3504 | 1.0000 | 0.9877 | 1.0000 | 360.08 | 296.04 |

### 5.4 Historical Simulation Archives (Strictly Non-Empirical for LLM Behavior)
- `backend/data/experiments/benchmark_summary.json` (`is_simulation: true`, `N = 300`, recalculated from `benchmark_run_results.jsonl`): Baseline `0.2000`, Dense K=1 `0.4062`, Dense K=3 `0.4862`, Dense K=5 `0.5400`, Hybrid K=5 `0.5435`, Hybrid+Rerank K=5 `0.5456`.
- `backend/data/experiments/legacy_simulation_summary.json`: Historical simulation archive (`controlled_settings.llm_backend = "simulation"`, `N = 60`, lacks `status`/`provenance` keys, paired `legacy_simulation_raw.jsonl` is `0` bytes; ignored by `/api/analytics/research-findings` and `/api/reports/report/text`). Preserved untouched.
- `backend/data/experiments/comprehensive_research_summary.json` & `study_1`–`study_5`: Historical simulation archive (`RESEARCH_CONTRIBUTION.md`). Preserved untouched.

---

## 6. Known Limitations & Unresolved Issues

1. **Pending Live External-LLM Benchmark:** No live Groq/OpenAI API keys or pulled Ollama model weights exist in this environment (`run_real_experiment.py --strict` fails closed with exit code `1`). End-to-end real-LLM faithfulness across the 7 conditions remains unexecuted until credentials or local weights are provided.
2. **Optional Python Dependencies Absent in Active Environment:** `PyMuPDF` (`fitz`), `groq`, and `bert_score` are not installed in `/Applications/Utilities/anaconda3/bin/python3`. PDF ingestion requires installing `PyMuPDF` or `pypdf`; `compute_answer_correctness` falls back to `BAAI/bge-base-en-v1.5` cosine similarity when `bert_score` is absent.
3. **Interactive UI Ablation Variables (`chunk_size`, `embedding_model`) & Re-indexing:** In `backend/app/api/experiments.py` + `frontend/src/pages/ExperimentLab.tsx`, selecting `chunk_size` or `embedding_model` does not dynamically re-chunk or switch embedding indices; only `top_k`, `retrieval_mode`, `reranking`, `llm_model`, and `context_relevance` vary behavior. Likewise, `PATCH /api/settings` persists changes in memory only and resets on worker restart.
4. **Remaining Frontend Lint Warnings:** `oxlint` passes with `0` errors and `8` remaining `react(set-state-in-effect)` / `react-hooks(exhaustive-deps)` warnings across `TopBar.tsx`, `Analytics.tsx`, `Dashboard.tsx`, `Evaluation.tsx`, `ExperimentLab.tsx`, and `Documents.tsx` (acceptable at runtime; left untouched to avoid behavioral churn).
5. **Raw Benchmark Source Files:** `prepare_real_benchmarks.py` requires local raw `ragtruth_processed_test.parquet` and `halueval_qa_data.json` (gitignored); pre-generated disjoint splits are already committed in `backend/data/benchmarks/`.

---

## 7. Methodology Correction: Gold-Evidence Support vs. Retrieved-Context Faithfulness

### Problem Addressed
Previously, `run_condition()` in [backend/scripts/run_real_experiment.py](file:///Users/shashivardhanreddymallepally/Downloads/rag-hallucination-evaluation/backend/scripts/run_real_experiment.py) passed benchmark gold passages as `evidence_chunks` alongside actual `retrieved_chunks`, and `evaluate_answer_against_evidence()` in [backend/app/core/evaluator.py](file:///Users/shashivardhanreddymallepally/Downloads/rag-hallucination-evaluation/backend/app/core/evaluator.py) prioritized `evidence_chunks` when computing claim-level faithfulness—conflating factual support against benchmark gold evidence with faithfulness to the retrieved context actually supplied to the LLM.

### Implemented Correction
1. **Independent Metrics & Provenance (`EXPERIMENT_IMPLEMENTATION_VERSION = "1.1.0"`):**
   - `evaluate_answer_against_evidence()` (and `run_condition()`, `backend/app/api/experiments.py`, `backend/app/api/reports.py`) now computes **Gold-Evidence Factual Support** (`gold_evidence_factual_support`, evaluated strictly against benchmark gold evidence for both closed-book and RAG conditions) independently from **Retrieved-Context Faithfulness** (`retrieved_context_faithfulness`, evaluated strictly against exact retrieved chunks for RAG conditions).
   - Empty retrieved context is scored explicitly as `0.0` (`retrieved_context_status = "empty_retrieval"`) without substituting gold passages; closed-book baselines record `retrieved_context_faithfulness = None` (`retrieved_context_applicable = False`, `retrieved_context_status = "not_applicable_closed_book"`).
   - Exact per-metric `evidence_basis` / `evidence_bases`, `retrieved_passage_ids`, and retrieved chunk `provenance` ([backend/app/models/schemas.py](file:///Users/shashivardhanreddymallepally/Downloads/rag-hallucination-evaluation/backend/app/models/schemas.py), [backend/app/core/retriever.py](file:///Users/shashivardhanreddymallepally/Downloads/rag-hallucination-evaluation/backend/app/core/retriever.py)) are recorded alongside separate Retrieval Relevance and Answer Correctness metrics without combining them into a single score.
2. **Historical Artifacts & Recalculation Check:**
   - Verified `backend/data/experiments/legacy_simulation_raw.jsonl` is `0` bytes and `legacy_simulation_summary.json` is an archived simulation (`"llm_backend": "simulation"`); no valid live-LLM raw outputs exist to recalculate, historical simulation files remain untouched, and end-to-end live-LLM comparison remains **pending** external credentials or pulled Ollama models.
3. **Verification & Regression Tests:**
   - Added `test_separated_gold_support_vs_retrieved_context_faithfulness` and `test_run_condition_and_suite_separate_metrics_and_provenance` in [backend/tests/test_shared_corpus_and_phase3.py](file:///Users/shashivardhanreddymallepally/Downloads/rag-hallucination-evaluation/backend/tests/test_shared_corpus_and_phase3.py), covering answers supported by gold evidence only, supported by both, unsupported by both, empty retrieved context, and closed-book baseline handling.
   - Executed `cd backend && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m pytest tests/ -v -m "not paid_api"`: **81 passed in 125.08s (exit code 0)**.
