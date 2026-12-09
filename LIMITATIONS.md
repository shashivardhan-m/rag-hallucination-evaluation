# Known Limitations & Methodological Caveats

This document records the scientific, architectural, and environmental limitations identified during auditing, experimentation, and validation.

---

## 1. Environmental & Experimental Coverage Limitations

1. **No Live External-LLM Generation Benchmark Yet Executed in This Environment**
   - `GROQ_API_KEY`, `OPENAI_API_KEY`, and pulled local Ollama weights are absent in the evaluation environment, and the `groq` SDK package is not installed in the active Python environment.
   - Consequently, while retrieval (`BAAI/bge-base-en-v1.5`, `BM25Okapi`, `cross-encoder/ms-marco-MiniLM-L-6-v2`), NLI judging (`cross-encoder/nli-deberta-v3-small`), and full pipeline orchestration (`run_real_experiment.py`) were executed and verified (plus tested end-to-end with mocked real-provider clients), **end-to-end real-LLM faithfulness numbers (`Closed-Book` vs. `BM25` vs. `Dense` vs. `Hybrid` vs. `Hybrid+Rerank`) remain unmeasured until credentials or local Ollama weights are supplied**.

2. **Three-Way Split Sample Sizes & Confidence Width**
   - Partitioning the available annotated QA items from `wandb/RAGTruth-processed` (`data/test-00000-of-00001.parquet`) without overlap yielded `N = 25` calibration items, `N = 25` independent validation items, and `N = 100` held-out test items.
   - At `N = 25`, 88.0% independent validation accuracy has a relatively wide Wilson 95% CI of `[70.04%, 95.83%]` and $\kappa = 0.760$ has a 95% bootstrap CI of `[0.506, 1.000]`. Expanding annotated validation data via the full RAGTruth train split would tighten interval width.

3. **Same-File Split Provenance for RAGTruth**
   - `ragtruth_calibration_real.json`, `ragtruth_judge_validation_real.json`, and `ragtruth_qa_real.json` are disjoint question-grouped samples drawn from the *same* official parquet split (`data/test-00000-of-00001.parquet`), not distinct official source splits.

---

## 2. Retrieval & Evaluation Methodology Limitations

4. **Shared-Corpus Distractor Density**
   - Our shared-corpus evaluation (`shared_corpus_retrieval_results.json`) indexes 450 sourced passages from the 250 held-out queries (`query_id_filtering=False`) with 0 synthetic passages. While free of `question_id` leakage, 250 QA topics are still smaller and topically cleaner than enterprise/web corpora with millions of near-duplicate passages; therefore high Recall@5 (`0.9907` Dense, `0.9840` Hybrid+Rerank) should not be extrapolated uncritically to noisy web-scale corpora.

5. **Static Linear Hybrid Weight (`bm25_weight = 0.35`)**
   - `Retriever.retrieve_hybrid` uses unweighted per-query min-max normalization on BM25 scores combined linearly with unscaled dense cosine scores. On natural-language QA queries (`shared_corpus_retrieval_results.json`), this slightly degraded MRR@5 (`0.9833`) relative to pure Dense (`0.9940`), though Cross-Encoder reranking recovered (`1.0000`). Rank-based fusion (RRF) or learned dynamic weighting could improve pre-rerank hybrid stability.

6. **Sentential Claim Decomposition & Coreference Artifacts**
   - `HallucinationEvaluator` decomposes answers via sentence splitting (`split_into_sentences`). Multi-sentence coreference ("It decreased by 15%") or compound clauses split at punctuation boundaries can produce ambiguous isolated hypotheses for NLI, contributing to the 6 borderline validation scores within $\pm 0.10$ of threshold `0.70` and 2 false negatives in independent validation (`N=25`).

7. **Cross-Encoder CPU Latency**
   - Re-scoring $3 \times K = 15$ candidates with `ms-marco-MiniLM-L-6-v2` increases average per-query retrieval latency on CPU from `79.66 ms` (Dense) to `360.08 ms` (Hybrid+Rerank at $K=5$).

9. **Gold-Evidence vs. Retrieved-Context Divergence & Empty Retrieval**
   - A RAG answer can be factually supported by benchmark gold evidence while unfaithful to the passages actually retrieved (e.g., parametric recall compensating for missed retrieval), or conversely faithful to distractor passages while unsupported by gold evidence. Consequently, `gold_evidence_factual_support` and `retrieved_context_faithfulness` must always be read independently alongside `retrieval_relevance` and `answer_correctness`.
   - When retrieval returns zero passages in a RAG condition, `retrieved_context_faithfulness` evaluates against an empty context (scoring `0.0` for ungrounded answers and `1.0` only for explicit abstention) without substituting gold passages; closed-book baselines mark retrieved-context faithfulness `N/A`.
   - End-to-end live-LLM measurements separating these two axes remain pending external provider credentials (`GROQ_API_KEY`, `OPENAI_API_KEY`) or pulled local `ollama` weights.
