> **Historical document.** This describes a previous version. See [current results](EXPERIMENT_RESULTS.md) for the overlap audit, expanded benchmark and limitations.

# Repository Audit Report (`rag-hallucination-evaluation`)

**Baseline commit audited:** `e9bdd01a4581ec707a73bd22f130725c43fa5ba9` (branch `main`)  
**Scope:** Complete inspection of backend (`app/`, `scripts/`, `tests/`, `data/`), frontend (`src/`), root configs (`Makefile`, `requirements.txt`, `backend/requirements.txt`, `start.sh`, `.github/workflows/ci.yml`), notebooks, experiment configs/tables, and research documentation.

---

## 1. End-to-End Pipeline Trace

1. **Document Ingestion** (`backend/app/api/documents.py:upload_document`, `backend/app/core/document_processor.py:DocumentProcessor`): Accepts `.pdf`, `.txt`, `.md` (rejects `.json`, `.log`, `.docx` at API boundary even though `DocumentProcessor.process_document` handles `.json`/`.log`), writes to `backend/data/uploads/`.
2. **Text Preprocessing & Chunking** (`backend/app/utils/text_utils.py:clean_text`, `DocumentProcessor.split_into_chunks`): Normalizes control chars/whitespace and splits by **character window** (`chunk_size`, `chunk_overlap`), despite docs/UI referring to token windows.
3. **Embedding Generation** (`backend/app/core/embeddings.py:EmbeddingManager`): Loads `BAAI/bge-base-en-v1.5` (768-d, L2-normalized). `strict_mode=True` raises `EmbeddingLoadError` on load failure; `strict_mode=False` (default across API routes) silently falls back to `FallbackEmbeddingModel` (`HashingVectorizer`).
4. **FAISS Indexing** (`backend/app/core/vector_store.py:FAISSVectorStore`): Stores normalized embeddings in `faiss.IndexFlatIP` + `all_embeddings` NumPy array + `metadata` list.
5. **Dense Retrieval** (`backend/app/core/retriever.py:Retriever.retrieve_semantic`): Computes query embedding and queries `FAISSVectorStore.search`. When `question_id` is passed (as in `run_real_experiment.py`), filters strictly to chunks matching `question_id`.
6. **BM25 Retrieval** (`backend/app/core/retriever.py:Retriever.retrieve_bm25`): Builds an in-memory `BM25Okapi` index over `vector_store.get_all_chunks()` filtered by `document_id`/`question_id`, min-max normalizes scores to `[0, 1]`.
7. **Hybrid Retrieval** (`backend/app/core/retriever.py:Retriever.retrieve_hybrid`): Combines dense inner-product scores and min-max normalized BM25 via linear weighted fusion `(1 - 0.35) * dense + 0.35 * bm25` (contrary to docs claiming Reciprocal Rank Fusion).
8. **Cross-Encoder Reranking** (`backend/app/core/reranker.py:Reranker`): Re-scores top `3 * top_k` candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2` + sigmoid normalization. `strict_mode=False` (default in API routes) silently falls back to `FallbackCrossEncoder`.
9. **Context Construction** (`backend/app/core/rag_pipeline.py:RAGPipeline.answer_with_rag`, `text_utils.format_context_for_prompt`): Formats retrieved `RetrievedChunk` items with source/chunk headers into `RAG_SYSTEM_PROMPT`.
10. **LLM Generation** (`backend/app/core/llm_client.py:LLMClient`): Dispatches `groq`, `openai`, `ollama`, `huggingface`, or explicit `simulation`. Raises `LLMProviderError` on real-provider errors (no silent fallback to simulation inside `LLMClient`), though API router `qa.py:ask_question` catches exceptions and persists error strings as answers.
11. **Claim Extraction** (`backend/app/utils/text_utils.py:split_into_sentences`): Splits answers on newlines, strips bullet markers, and splits on sentence-ending punctuation.
12. **NLI-Based Faithfulness Evaluation** (`backend/app/core/evaluator.py:HallucinationEvaluator.compute_claim_breakdown`): Evaluates claims via `cross-encoder/nli-deberta-v3-small` against passage blocks (`_prepare_evidence_passages`) and fallback top-6 sentence windows (`_select_candidate_windows`), computes entailment/contradiction/neutral rates, numerical consistency checks, taxonomy classification, and abstention scoring.
13. **Final Reporting** (`backend/scripts/run_real_experiment.py`, `validate_judge.py`, `run_benchmark.py`, `run_benchmarks.py`, `backend/app/api/reports.py`, `backend/app/api/analytics.py`): Mixes genuine strict experiment outputs (`run_real_experiment.py`) with offline simulation outputs (`run_benchmark.py`, `run_benchmarks.py`) and hardcoded static summaries (`reports.py`, `analytics.py`, `RESEARCH_CONTRIBUTION.md`, `experiments/results/tables/*.md`).

---

## 2. Critical & High-Severity Findings

### Finding 1 — Per-Question Gold-Context Isolation Prevents Genuine Shared-Corpus Retrieval Evaluation
- **Exact file and function:** `backend/scripts/run_real_experiment.py:initialize_knowledge_base` (L375–410), `run_condition` (L413–473); `backend/app/core/vector_store.py:search` (L98–147); `backend/app/core/retriever.py:retrieve` (L256–303)
- **Severity:** CRITICAL (Experimental Design)
- **Why it matters:** Every indexed passage in `initialize_knowledge_base` is tagged with `question_id`, and `Retriever` filters strictly to that `question_id`. Because RAGTruth QA items have only 3 passages/question and HaluEval QA items have 1 passage/question, Dense `K=3/5`, Hybrid `K=5`, and Reranker `K=5` retrieve the exact same per-question passages without ever filtering cross-question distractors or non-relevant corpus documents.
- **Proposed correction:** Add a deterministic **shared-corpus retrieval evaluation benchmark** indexing all corpus passages (gold passages + realistic distractors + irrelevant/competing passages from distinct queries without `question_id` filtering), tracking corpus size, chunk count, source IDs, benchmark version, provenance (sourced vs. synthetic), and reporting Recall@K, Precision@K, MRR@K, nDCG@K, and Hit Rate@K across BM25, Dense, Hybrid, and Hybrid+Reranker.

### Finding 2 — Hardcoded and Simulation-Generated Reports Presented as Live Empirical LLM Findings
- **Exact file and function:**
  - `backend/app/api/reports.py:generate_research_report` (L169–301)
  - `backend/app/api/analytics.py:get_research_findings` (L243–291), `get_hallucination_taxonomy` (L197–240), `compare_models` (L133)
  - `backend/scripts/run_benchmarks.py:run_single_experiment` (L81–270)
  - `backend/scripts/run_benchmark.py:run_benchmark_suite` (L89–280)
  - `RESEARCH_CONTRIBUTION.md` (L14–233)
  - `experiments/results/tables/ablation.md`, `chunk_size.md`, `llm_comparison.md`, `retrieval_comparison.md`
  - `notebooks/rag_evaluation_analysis.ipynb` (L77–87)
- **Severity:** CRITICAL (Scientific Integrity)
- **Why it matters:**
  1. `reports.py:generate_research_report` ignores `total_docs`, `total_chunks`, `total_exps`, and `study_data`, returning a 100% hardcoded markdown report whose footer claims `*Report compiled automatically from live empirical benchmark runs in research.db.*`.
  2. `run_benchmarks.py` runs `backend="simulation"` (0.00–1.47 ms latency) on `5` synthetic questions repeated `num_runs=5` times (`temperature=0.0`) and treats the 25 copies as $N=25$ independent paired observations; Study 5's supposed difference between `Mixtral-8x7B` (0.200) and `Llama-3-8B` / `GPT-4o-mini` (0.600) is an artifact of template string-matching in `LLMClient._generate_simulation` (L394–399).
  3. The numbers printed in `RESEARCH_CONTRIBUTION.md` and `reports.py` contradict the very JSON files (`study_1`–`study_5`) they summarize (e.g., claiming reranking improved faithfulness `0.8->1.0` and precision `+41.4%`, when `study_2` actually dropped faithfulness `1.0 -> 0.8`, $p=0.02198$), while `experiments/results/tables/*.md` present numbers matching neither the simulator JSONs nor `RESEARCH_CONTRIBUTION.md`.
  4. `run_benchmark.py` fabricates condition scores via deterministic modulo arithmetic (`f_base + 0.35`, `idx % 4 != 0`, `idx % 7 == 0`, `idx % 9 == 0`) without calling an LLM or retriever, yet `benchmark_summary.json` does not explicitly label itself `"simulation"`.
  5. `analytics.py:compare_models` guesses `backend="groq"` purely from model name substrings (`llama`, `mixtral`, `gemma`), mislabeling simulation/Ollama/HuggingFace sessions.
- **Proposed correction:** Remove hardcoded fake reports from `reports.py` and `analytics.py` so API endpoints report strictly from live database/experiment records (or explicitly return `"no_real_experiments_recorded"` when none exist); label simulation outputs unmistakably (`is_simulation: true`, `provenance: "offline_simulation"`) across `run_benchmark.py`, `run_benchmarks.py`, and summary JSONs; remove fabricated claims from `RESEARCH_CONTRIBUTION.md`, tables, and docs without deleting historical JSON files.

### Finding 3 — Judge Validation History & Lack of Separate Calibration / Validation / Test Splits
- **Exact file and function:** `backend/scripts/validate_judge.py:validate_nli_judge` (L135–315), `calibrate_threshold_on_validation` (L95–132); `backend/scripts/prepare_real_benchmarks.py:load_ragtruth_qa` (L69–175); `backend/data/benchmarks/judge_validation_report_baseline.json` vs `judge_validation_report_legacy25.json`
- **Severity:** HIGH (Evaluation Methodology)
- **Why it matters:**
  - Tracing both historical reports shows both ran on the same 50-item `ragtruth_judge_validation_real.json` (`25` faithful / `25` hallucinated, `cross-encoder/nli-deberta-v3-small`, threshold `0.70`):
    - `judge_validation_report_baseline.json` (`56.0%` acc, $\kappa = 0.120$, `3 TP / 25 TN / 0 FP / 22 FN`) ran *before* commit `e9bdd01` when `evaluator.py` concatenated multi-passage context into one string (`full_context`) and did not split multiline bullets.
    - `judge_validation_report_legacy25.json` (`88.0%` acc, $\kappa = 0.760$, `22 TP / 22 TN / 3 FP / 3 FN`) ran *after* `e9bdd01` (`_prepare_evidence_passages` + sentence-window check + multiline `split_into_sentences`) AND also ran `--calibrate` on those same 50 examples (`best_threshold=0.75`, $\kappa=0.80$).
  - Calibration and validation still occurred on the **same 50-item file** rather than separate disjoint **calibration/development**, **independent validation**, and **held-out test** sets.
- **Proposed correction:** Preserve `judge_validation_report_baseline.json` and `judge_validation_report_legacy25.json` untouched as historical evidence; partition the 150 unique RAGTruth QA queries cleanly into disjoint **calibration/dev** (`25` items), **independent validation** (`25` items), and **final held-out test** (`100` items) splits (with explicit class balance reporting and overlap checks), calibrate threshold only on the calibration split, and evaluate locked thresholds once on the independent validation split with precision, recall, F1, confusion matrix, $\kappa$ + 95% CI, and uncertainty bounds.

### Finding 4 — Missing LLM Timeouts/Retries and Silent API Error Persistence
- **Exact file and function:** `backend/app/core/llm_client.py:_generate_groq` (L170–200), `_generate_openai` (L202–236), `_generate_ollama` (L238–273); `backend/app/api/qa.py:ask_question` (L27–112); `backend/app/core/rag_pipeline.py:_resolve_client` (L45–71); `backend/app/config.py:Settings` (L62–66)
- **Severity:** HIGH (Reliability & Correctness)
- **Why it matters:**
  1. `Groq(...)` and `OpenAI(...)` clients lack explicit request `timeout` and retry/backoff limits on transient rate-limit/timeout errors; `_generate_ollama` has no bounded retry on transient failures.
  2. `qa.py:ask_question` catches any LLM exception, writes `"[Error generating ... answer: ...]"` into `QASession` as an answer, and returns HTTP `200 OK` (corrupting analytics & downstream evaluations).
  3. `RAGPipeline.__init__` binds `self.llm_client` at import time; `_resolve_client` reuses `self.llm_client.api_key` when `model_config` omits `"api_key"`, causing runtime `PATCH /api/settings` credential updates to be ignored when backend stays `groq`.
  4. `Settings.model_config` uses relative `env_file=".env"`, silently missing `backend/.env` when run from repository root.
- **Proposed correction:** Add configurable request timeout (`LLM_REQUEST_TIMEOUT_S`) and bounded retry with exponential backoff (`LLM_MAX_RETRIES`) for transient failures in `LLMClient` while keeping missing credentials/hard HTTP failures fail-closed; store `backend` on `QASession` (or clean metadata) and stop returning HTTP 200 error strings in `/api/qa/ask`; refresh client settings in `_resolve_client` and resolve `.env` cleanly from repo/backend root.

### Finding 5 — Non-Strict API Singletons, Swallowed Experiment Errors & Broken Benchmark Path
- **Exact file and function:** `backend/app/api/evaluation.py` (L20), `retrieval.py` (L12–13), `experiments.py:_run_experiment_pipeline` (L33–185), `run_experiment` (L305–325), `backend/app/core/benchmarks.py:BenchmarkRegistry` (L46–166), `backend/app/main.py:health_check` (L155) & `lifespan` (L57–81)
- **Severity:** HIGH (Reproducibility & Data Integrity)
- **Why it matters:**
  - API routers use `strict_mode=False` singletons, so model load failures fall back silently to hashing/lexical heuristics and persist degraded metrics into SQLite.
  - `experiments.py:_run_experiment_pipeline` catches loading/indexing exceptions with `pass`, indexes into the shared user-document `vector_store` only if empty, ignores `question_id`, passes `context_texts` instead of `gold_context` for `context_relevance` perturbations, and fails to update `db_exp.num_queries`.
  - `main.py` sets `HF_HUB_OFFLINE="1"` unconditionally at import unless `HF_HUB_ONLINE` is set, and reads `stats.get("total_documents", 0)` which `FAISSVectorStore.get_stats()` never returns.
  - `BenchmarkRegistry` reads only the 5-item synthetic JSONs rather than supporting real/shared-corpus benchmarks.
- **Proposed correction:** Surface explicit fallback warnings/status in API responses and support strict mode; remove silent `except: pass` blocks in `experiments.py` and `documents.py`; fix `evidence_chunks` on perturbation experiments; fix `get_stats()` / `health_check`; make offline HF flags opt-in rather than forced at module import in `main.py`.

### Finding 6 — Broken Frontend Evaluation & Hardcoded UI Metrics
- **Exact file and function:**
  - `frontend/src/pages/Evaluation.tsx:handleCompute` (L96–102, L250, L265)
  - `frontend/src/components/ui/EvidencePanel.tsx` (L123)
  - `frontend/src/pages/Dashboard.tsx` (L84, L312–328) & `frontend/src/api/client.ts` (L50–58, L302–316)
  - `frontend/src/pages/Analytics.tsx` (L54–55, L113–139)
  - `frontend/src/pages/Settings.tsx` (L33–161) & `backend/app/api/settings.py` (L36–66) & `schemas.py` (L349–406)
  - `frontend/src/pages/Documents.tsx` (L111, L331–377) & `ExperimentLab.tsx` (L39, L198, L425–432, L600–617)
- **Severity:** HIGH (Correctness & Misleading UI)
- **Why it matters:**
  - `Evaluation.tsx` submits `[activeSession.rag_answer]` as `context_chunks`, evaluating a RAG answer against itself (~100% faithfulness).
  - `EvidencePanel.tsx` reads `chunk.similarity_score` (`undefined`) instead of `chunk.score`, displaying `0% match`.
  - `Analytics.tsx` hardcodes static radar numbers (`0.52`, `0.89`, `0.94`) and clamps RAG metrics upward (`Math.max(0.7, ...)`). `Dashboard.tsx` invents correctness as `avg_faithfulness * 0.95` because `avg_answer_correctness` was misnamed `avg_correctness`. `ExperimentLab.tsx` defaults undefined faithfulness to `0.8`.
  - `Documents.tsx` chunk sliders, `Settings.tsx` `apiKey`/`ollamaUrl`/`rerankerModel`/`handleReindex`/`retrievalMode`/`useReranking`, and `ExperimentLab.tsx` `chunk_size`/`embedding_model` are no-ops.
- **Proposed correction:** Remove hardcoded radar/default values and self-referential evaluation in frontend pages; align field names (`score`, `avg_answer_correctness`, `display_name`), wire chunk parameters in `client.ts`, fix `SettingsResponse`/`update_settings`, and display honest empty/simulated badges in UI charts.

### Finding 7 — Fair 5-Way Comparison Missing Dedicated `bm25_rag` Condition and Cost/Completeness Tracking
- **Exact file and function:** `backend/scripts/run_real_experiment.py:CONDITIONS` (L64–71), `run_condition` (L413–531)
- **Severity:** MEDIUM-HIGH (Experimental Fairness)
- **Why it matters:** Phase 5 specifies comparing **A. Closed-book**, **B. Dense RAG**, **C. BM25 RAG**, **D. Hybrid RAG**, and **E. Hybrid RAG + Reranking**. `run_real_experiment.py:CONDITIONS` includes Dense `K=1/3/5`, Hybrid `K=5`, and Hybrid+Reranker `K=5`, but omits **BM25 RAG (`bm25_rag_k5`)**, does not track estimated **cost** or **answer completeness**, and runs over isolated single-question gold passages rather than a shared corpus.
- **Proposed correction:** Add `bm25_rag_k5` (`bm25`, `top_k=5`) alongside the closed-book baseline, dense, hybrid, and hybrid+reranker conditions in `run_real_experiment.py` (and shared-corpus experiment runner), and compute answer completeness (when reference exists), token usage, latency, and configurable per-token cost estimates cleanly.

### Finding 8 — Dead Code, Duplicate Scripts, Dependency & Config Drift
- **Exact file and function:**
  - `backend/scripts/run_benchmark.py` (`DiskCache` L50–87 & `use_groq`/`groq_api_key` L92–93 unused)
  - Root `requirements.txt` vs `backend/requirements.txt` (divergent `scipy`, root missing `pyarrow`)
  - `start.sh` (L5 `set -e` vs `INT TERM` trap leaving frontend running)
  - `backend/app/api/experiments.py` (unused `os`, `format_context_for_prompt`), `documents.py` (unused `shutil`), `qa.py` (unused `DocumentChunk`), `reports.py` (unused `func`, `EvaluationResult`, `format_metrics_report`), `analytics.py` (unused `db` in `get_hallucination_taxonomy`), `main.py` (unused `HTTPException`)
  - `docs/architecture.md` (claims Anthropic, DOCX, token chunking, `bge-small-en-v1.5`, RRF), `experiments/configs/*.json` (unwired configs, invalid model IDs), `research/*.md` (RRF vs linear fusion, weights mismatch), `frontend/package.json` (`@types/react-router-dom` v5 vs v7), `backend/pytest.ini` (ignores `integration_test.py`).
- **Severity:** LOW-MEDIUM (Maintainability & Reproducibility)
- **Why it matters:** Divergent configs, unused code, and contradictory docs undermine technical credibility during graduate portfolio/code review.
- **Proposed correction:** Clean up dead imports/code, synchronize `requirements.txt` and `backend/requirements.txt`, fix `start.sh` trap on `EXIT`, remove false claims across `docs/` and `research/`, and create consolidated `METHODOLOGY.md`, `EXPERIMENT_RESULTS.md`, `LIMITATIONS.md`, and updated `README.md`.
