# Experimental Methodology & Pipeline Architecture

This document defines the exact, reproducible engineering and statistical methodology implemented in this repository for evaluating retrieval quality and factual faithfulness in Retrieval-Augmented Generation (RAG).

---

## 1. System Pipeline Stages

1. **Document Processing (`backend/app/core/document_processor.py`)**
   - Supports `.pdf` (via PyMuPDF / `pypdf` fallback), `.txt`, and `.md`.
   - Normalizes whitespace and non-printable characters (`clean_text`).
   - Segments documents into character-bounded overlapping chunks (`default_chunk_size = 512` chars, `default_chunk_overlap = 128` chars; `chunk_overlap >= 0` honored explicitly) along sentence boundaries, recording character length and approximate token counts (`estimate_tokens`).

2. **Dense Embeddings & Vector Store (`backend/app/core/embeddings.py`, `backend/app/core/vector_store.py`)**
   - Encodes passages and queries using `BAAI/bge-base-en-v1.5` (768-dimensional L2-normalized embeddings).
   - Indexes normalized vectors in FAISS `IndexFlatIP` (exact inner product = cosine similarity).
   - Supports both shared global singleton storage (FastAPI server) and non-mutating isolated stores (`FAISSVectorStore.create_isolated()`) for reproducible offline benchmark runs.
   - In `strict_mode=True`, loading failure raises immediately instead of falling back to deterministic hash embeddings.

3. **Multi-Strategy Retrieval & Reranking (`backend/app/core/retriever.py`, `backend/app/core/reranker.py`)**
   - **Dense Retrieval (`mode="semantic"`):** Exact cosine similarity top-K via FAISS `IndexFlatIP`.
   - **Sparse Lexical Retrieval (`mode="bm25"`):** `BM25Okapi` scoring over tokenized corpus chunks.
   - **Weighted Linear Hybrid Fusion (`mode="hybrid"`):** Min-max normalizes BM25 scores per query candidate set and computes linear fusion:
     $$\text{Score}_{\text{hybrid}} = (1 - w_{\text{bm25}}) \cdot \text{Cosine}_{\text{dense}} + w_{\text{bm25}} \cdot \text{BM25}_{\text{norm}}, \quad w_{\text{bm25}} = 0.35$$
     *(Note: The codebase implements weighted linear fusion, not Reciprocal Rank Fusion.)*
   - **Two-Stage Cross-Encoder Reranking (`use_reranking=True`):** By default retrieves a $3 \times K$ candidate pool from the base retriever, scores `[query, passage]` jointly with `cross-encoder/ms-marco-MiniLM-L-6-v2`, applies sigmoid probability normalization, and retains top-$K$.

4. **Shared-Corpus Retrieval Benchmark vs. Question-Isolated Retrieval**
   - **Shared-Corpus Evaluation (`backend/app/core/shared_corpus.py`, `backend/scripts/evaluate_shared_corpus.py`):**
     - Adds 1,550 unique HaluEval passages to the original pool of 450. They have no additional relevance judgments. Every query competes against the same 2,000 passages, including when sampling fewer queries. The `--original-pool` option omits the new passages.
     - Each strategy ranks once at the largest K requested. The smaller K values use prefixes. For the standard sweep this reranks 15 candidates once instead of scoring 3, 9 and 15 separately. K=1 and K=3 reranker results therefore have a different candidate budget from historical runs. Latency measures a single maximum-K request.
     - Disables `question_id` filtering (`query_id_filtering=False`).
     - Indexes every held-out benchmark passage into one unified corpus after SHA-256 text deduplication (retaining multi-query ground-truth provenance mappings so duplicate passages across items count fairly).
     - Explicitly records `provenance` (`"sourced"` vs. `"synthetic"` — currently 100% `"sourced"`, `0` synthetic chunks) and verifies zero overlap against calibration and judge-validation splits before indexing.
     - Evaluates **BM25**, **Dense (BGE)**, **Hybrid**, and **Hybrid + Cross-Encoder** at $K \in \{1, 3, 5\}$ across Recall@K, Precision@K, MRR@K, nDCG@K, HitRate@K, and average retrieval latency.
   - **End-to-End QA Modes (`backend/scripts/run_real_experiment.py`):**
     - The default `shared_corpus` searches all passages in both input files (450 with the bundled QA files). The extra HaluEval passages are specific to the retrieval benchmark. Sampling limits affect generation only. Use `--retrieval-scope isolated` for a diagnostic with the answer sources preselected. Both modes use a separate in-memory store.

5. **Claim-Level NLI Evaluation & Metric Separation (`backend/app/core/evaluator.py`)**
   - Splits generated answers into sentential claims (`split_into_sentences`).
   - Evaluates each claim against individual evidence passages and multi-sentence sliding context windows (`CrossEncoder("cross-encoder/nli-deberta-v3-small")`) with three-way probabilities (`Entailment`, `Neutral`, `Contradiction`), using centralized thresholds in `backend/app/config.py`:
     - `NLI_ENTAILMENT_THRESHOLD = 0.45`
     - `NLI_CONTRADICTION_THRESHOLD = 0.45`
     - `FAITHFULNESS_THRESHOLD = 0.70` (calibrated strictly on separate calibration split)
   - Distinguishes explicit abstentions via answerability scoring (`ANSWERABILITY_SIMILARITY_THRESHOLD = 0.50`, `ANSWERABILITY_KEYWORD_OVERLAP_THRESHOLD = 0.25`) into `appropriate_abstention` vs. `unnecessary_abstention`.
   - **Strict Separation of Four Evaluation Dimensions (never combined into a single composite):**
     1. **Gold-Evidence Factual Support (`gold_evidence_factual_support`):** Evaluates answer claims against the benchmark's `gold_context` passages identically for both closed-book and RAG conditions so cross-condition factual grounding is compared on a common evidence standard (`evidence_basis = "gold_evidence"`).
     2. **Retrieved-Context Faithfulness (`retrieved_context_faithfulness` / `context_faithfulness`):** Evaluates RAG answer claims strictly against the exact retrieved chunks supplied to the generator (`evidence_basis = "retrieved_context"`). When a RAG condition retrieves zero chunks, gold passages are *never* substituted (`retrieved_context_status = "empty_retrieval"`, `evidence_basis = "empty_retrieved_context"`). For the closed-book baseline (`unaugmented_baseline`), retrieved-context faithfulness is explicitly recorded as **not applicable** (`retrieved_context_applicable = false`, `status = "not_applicable_closed_book"`).
     3. **Retrieval Relevance (`Recall@K`, `Precision@K`, `MRR@K`, `nDCG@K`, `HitRate@K`):** Measures ranking quality of retrieved passage IDs (`retrieved_passage_ids` with provenance tracking) against ground-truth `relevant_ids` (or cosine-similarity proxies only when IDs are unavailable).
     4. **Answer Correctness (`answer_correctness`):** Evaluates alignment against a ground-truth `reference_answer` (when available) as:
        $$\text{Answer Correctness} = 0.50 \cdot \text{FactualF1} + 0.30 \cdot \text{SemanticSim} + 0.20 \cdot \text{ROUGE-L}_{F_1}$$

6. **LLM Gateway & Fail-Closed Real Inference (`backend/app/core/llm_client.py`, `backend/app/core/rag_pipeline.py`)**
   - Supports `groq`, `openai`, `ollama`, `huggingface`, and explicit `simulation` (disallowed when `strict_real_inference=True`).
   - Enforces configurable request timeouts (`LLM_REQUEST_TIMEOUT_S = 60.0s`) and bounded exponential-backoff retries (`LLM_MAX_RETRIES = 2`) exclusively for transient transport/rate-limit failures (`timeout`, `rate_limit`, `connection_error`, HTTP `429/502/503/504`). Missing credentials, authentication errors, and missing packages fail immediately without retrying or falling back to simulation.
   - All benchmark conditions use deterministic `temperature = 0.0` and versioned prompts (`RAG_PROMPT_TEMPLATE_VERSION = "1.0.0"`).

---

## 2. Dataset provenance and historical overlap

Generated deterministically by `backend/scripts/prepare_real_benchmarks.py` (`seed = 42`) and verified in `backend/data/benchmarks/sources.json`:

1. **RAGTruth (`wandb/RAGTruth-processed`, `data/test-00000-of-00001.parquet`)**:
   - Filtered to `task_type == "QA"` and `quality == "good"`, then grouped by normalized question text before partitioning to group exact text matches after whitespace and case normalization. This does not detect paraphrases.
   - Partitioned into three **disjoint subsets from the same official file** (they are *not* separate official dataset splits):
     - **Calibration split (`ragtruth_calibration_real.json`, $N = 25$):** Used solely for threshold calibration (`16` faithful / `9` hallucinated).
     - **Legacy judge split (`ragtruth_judge_validation_real.json`, $N = 25$):** Held out from calibration. All 25 questions also appeared in older judge reports (`13` faithful / `12` hallucinated).
     - **Held-out Evaluation split (`ragtruth_qa_real.json`, $N = 100$):** Used strictly as `{question, gold_context}` prompts for RAG/LLM benchmarking (`0` overlapping IDs or normalized questions with calibration/validation). Note: historical original model responses are preserved in `_source_output` for provenance only and are *never* scored as generated answers of a model under test.
2. **HaluEval QA (`RUCAIBox/HaluEval`, `data/qa_data.json`)**:
   - Deduplicated by `sha256(knowledge + question)` and deterministically sampled with `seed = 42` into `halueval_qa_real.json` ($N = 150$), providing `{question, gold_context, ground_truth_answer}`.

---

The current judge evaluation uses `ragtruth_judge_fresh.json`. The extension script takes good QA rows from the processed RAGTruth train file. It excludes previous questions, response IDs and matching source passages, then samples one response for each of 100 questions using seed 42 and preferring the less represented label. Fifty are faithful and 50 contain a labelled hallucination. This is a project-level holdout. Class balance was selected deliberately and cannot estimate real-world prevalence. The original 25 calibration examples remain separate.

## 3. Statistical Framework (`backend/app/utils/statistical_tests.py`)

- **Confidence Intervals:**
  - Continuous/proportion metrics across queries: Question-clustered bootstrap 95% CIs ($B = 2{,}000$ resamples in end-to-end experiments; $B = 1{,}000$ in shared-corpus retrieval).
  - Binary classification accuracy/precision/recall in judge validation: Wilson score 95% binomial CIs alongside bootstrap F1 and Cohen's $\kappa$ 95% CIs.
- **Paired Hypothesis Testing:** Two-argument `mcnemar_test(y_baseline, y_treatment)` using exact two-sided binomial tests when discordant pairs $< 25$ and Edwards' continuity-corrected $\chi^2$ otherwise.
- **Multiple-Comparison Control:** Holm-Bonferroni step-down family-wise error rate (FWER) adjustment across comparisons.
