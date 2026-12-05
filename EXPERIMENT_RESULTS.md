# Verified Experimental Results & Provenance Report

This document strictly segregates **(1) Verified Real Non-LLM Experiments**, **(2) NLI Judge Calibration & Independent Validation History**, **(3) Pending Live External-LLM Benchmarks**, and **(4) Historical Offline Simulation Archives**.

> **Zero Fabrication Policy:** No numbers from offline simulations or historical placeholders are presented as real external-LLM results.

---

## 1. Shared-Corpus Retrieval Evaluation (Real Models, Un-filtered Corpus)

**Artifact:** `backend/data/experiments/shared_corpus_retrieval_results.json` (`raw`: `shared_corpus_retrieval_raw.jsonl`)  
**Script:** `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 backend/scripts/evaluate_shared_corpus.py`  
**Models:** `BAAI/bge-base-en-v1.5` (`sentence_transformer`, dim=768, `is_fallback=false`), `BM25Okapi`, `cross-encoder/ms-marco-MiniLM-L-6-v2` (`cross_encoder`, `is_fallback=false`)  
**Corpus Construction:** `N = 250` held-out queries (`100` RAGTruth + `150` HaluEval QA), `250` unique source documents partitioned into `450` sourced chunks (`0` synthetic chunks, `0` overlapping IDs or questions with the 50 calibration/validation items, `query_id_filtering = false`).

| $K$ | Retrieval Strategy | Recall@$K$ (95% CI) | Precision@$K$ | MRR@$K$ | nDCG@$K$ (95% CI) | HitRate@$K$ | Avg Latency (ms) | Holm $p$ vs Dense |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | BM25 Sparse Retrieval | 0.6707 `[0.623, 0.716]` | 0.9000 | 0.9000 | 0.9000 `[0.860, 0.936]` | 0.9000 | 26.23 | `<0.0001` (sig) |
| 1 | Dense Retrieval (BGE) | 0.7253 `[0.685, 0.765]` | **0.9920** | **0.9920** | **0.9920** `[0.980, 1.000]` | **0.9920** | 79.66 | Baseline |
| 1 | Hybrid Retrieval (Dense + BM25) | 0.7107 `[0.671, 0.752]` | 0.9720 | 0.9720 | 0.9720 `[0.952, 0.992]` | 0.9720 | 98.45 | `0.3594` (ns) |
| 1 | Hybrid + Cross-Encoder Reranking | **0.7307** `[0.689, 0.771]` | **0.9920** | **0.9920** | **0.9920** `[0.980, 1.000]` | **0.9920** | 140.65 | `1.0000` (ns) |
| 3 | BM25 Sparse Retrieval | 0.8413 `[0.804, 0.880]` | 0.4653 | 0.9160 | 0.8536 `[0.817, 0.889]` | 0.9360 | 26.23 | `0.0009` (sig) |
| 3 | Dense Retrieval (BGE) | **0.9827** `[0.969, 0.992]` | **0.5853** | 0.9940 | **0.9849** `[0.973, 0.993]` | **0.9960** | 79.66 | Baseline |
| 3 | Hybrid Retrieval (Dense + BM25) | 0.9587 `[0.940, 0.976]` | 0.5586 | 0.9833 | 0.9594 `[0.944, 0.975]` | **0.9960** | 98.45 | `1.0000` (ns) |
| 3 | Hybrid + Cross-Encoder Reranking | 0.9760 `[0.963, 0.988]` | 0.5760 | **0.9960** | 0.9814 `[0.969, 0.991]` | **0.9960** | 251.31 | `1.0000` (ns) |
| 5 | BM25 Sparse Retrieval | 0.8853 `[0.853, 0.920]` | 0.3024 | 0.9214 | 0.8781 `[0.846, 0.910]` | 0.9600 | 26.23 | `0.0351` (sig) |
| 5 | Dense Retrieval (BGE) | **0.9907** `[0.979, 0.999]` | **0.3560** | 0.9940 | **0.9895** `[0.978, 0.997]` | 0.9960 | 79.66 | Baseline |
| 5 | Hybrid Retrieval (Dense + BM25) | 0.9747 `[0.959, 0.988]` | 0.3448 | 0.9833 | 0.9687 `[0.954, 0.982]` | 0.9960 | 98.45 | `1.0000` (ns) |
| 5 | Hybrid + Cross-Encoder Reranking | 0.9840 `[0.973, 0.992]` | 0.3504 | **1.0000** | 0.9877 `[0.980, 0.994]` | **1.0000** | 360.08 | `1.0000` (ns) |

### Key Retrieval Observations
1. **Dense embeddings (`BAAI/bge-base-en-v1.5`) substantially outperform BM25** on mixed RAGTruth + HaluEval QA passages across all $K \in \{1, 3, 5\}$ (Recall@5: `0.9907` vs. `0.8853`; HitRate@1: `0.9920` vs. `0.9000`; statistically significant under Holm-adjusted McNemar tests).
2. **Unweighted static hybrid linear fusion (`bm25_weight = 0.35`) slightly underperforms pure Dense** on this dataset (MRR@5 `0.9833` vs. `0.9940`), because BM25 noise can displace dense top-1 hits on semantically phrased QA items.
3. **Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`) achieves `1.0000` MRR@5 and `1.0000` HitRate@5** across all 250 queries when reranking $3 \times 5 = 15$ hybrid candidates, resolving hybrid tie/rank displacements at a latency cost (`360.08 ms` vs. `79.66 ms` CPU dense retrieval).

---

## 2. NLI Judge Validation & Calibration Progression (`cross-encoder/nli-deberta-v3-small`)

All historical reports are preserved side-by-side to provide an auditable engineering record:

| Report Artifact | Split Protocol | $N$ | Threshold (Source) | Accuracy | Macro F1 | Cohen's $\kappa$ (95% CI) | Confusion Matrix (`TN/FP/FN/TP`) |
|---|---|---:|---|---:|---:|---:|---|
| `judge_validation_report_baseline.json` | Pre-fix historical 50-item run | 50 | `0.70` (default) | 56.0% | 0.454 | 0.120 `[-0.155, 0.395]` | `25 / 0 / 22 / 3` |
| `judge_validation_report_v2_50item.json` | Post-fix 50-item run (windowed NLI + label fix) | 50 | `0.70` (`validation_only`) | 88.0% | 0.880 | 0.760 | `22 / 3 / 3 / 22` *(50-item transitional checkpoint)* |
| `judge_validation_report.json` | **3-Way Disjoint Protocol** (`cal=25`, `val=25`) | **25** *(indep. val)* | **`0.70`** (`calibrated_on_separate_dev_split`) | **88.0%** `[70.04%, 95.83%]` | **0.880** `[0.7243, 1.000]` | **0.760** `[0.506, 1.000]` | **`11 / 1 / 2 / 11`** |

### Detailed Independent Validation Metrics (`judge_validation_report.json`, $N = 25$)
- **Leakage Check:** `0` overlapping IDs and `0` overlapping questions across `ragtruth_calibration_real.json` ($N=25$), `ragtruth_judge_validation_real.json` ($N=25$), `ragtruth_qa_real.json` ($N=100$), and `halueval_qa_real.json` ($N=150$).
- **Separate Calibration Split Performance (`ragtruth_calibration_real.json`, $N = 25$):** Best threshold `0.70` achieved Accuracy `0.88`, Macro F1 `0.8768`, $\kappa = 0.757$.
- **Independent Validation Split Class Breakdown (`ragtruth_judge_validation_real.json`, $N = 25$):**
  - **Faithful Class ($N = 13$):** Precision = `0.917` `[0.6461, 0.9851]`, Recall = `0.846` `[0.5776, 0.9567]`, F1 = `0.880` `[0.7143, 1.000]`.
  - **Hallucinated Class ($N = 12$):** Precision = `0.846` `[0.5776, 0.9567]`, Recall = `0.917` `[0.6461, 0.9851]`, F1 = `0.880` `[0.6957, 1.000]`.
  - **Taxonomy Detection Rate (`baseless_info_or_evident_conflict`):** `11/12` (`91.7%`).
  - **Uncertainty Diagnostics:** `faithfulness_score_mean = 0.6168` (`std = 0.3442`), `borderline_predictions_within_0_10 = 6` predictions within `[0.60, 0.80]`, `36/187` claims resolved via multi-sentence sliding context windows.

---

## 3. End-to-End Live External-LLM Benchmark Status

- **Current Status:** **Pending External Provider Credentials / Local Pull Model.**
- **Methodological Separation (`v1.1.0`):** `run_real_experiment.py` and `evaluate_answer_against_evidence()` now report four metrics independently without combining them into a single composite score:
  1. **Gold-Evidence Factual Support (`gold_evidence_factual_support`):** Claim-level NLI support measured strictly against the benchmark gold passages for both closed-book baseline and RAG conditions (`evidence_basis = "gold_evidence"`).
  2. **Retrieved-Context Faithfulness (`retrieved_context_faithfulness`):** Claim-level NLI support measured strictly against the exact retrieved passages passed to the LLM for RAG conditions (`evidence_basis = "retrieved_context"`), explicitly returning `0.0` with `retrieved_context_status = "empty_retrieval"` when retrieval is empty (never falling back to gold passages), and marked `N/A` (`null` / `not_applicable_closed_book`) for the closed-book baseline.
  3. **Retrieval Relevance:** Standalone `recall_at_k`, `precision_at_k`, `mrr`, `ndcg_at_k` against the shared corpus (`Section 1`).
  4. **Answer Correctness:** Reference-answer similarity and token F1.
- **Raw Artifact Recalculation Check:** Inspection of `backend/data/experiments/` confirms `real_benchmark_raw.jsonl` contains `0` bytes (`real_benchmark_summary.json` is an archived simulation with `"llm_backend": "simulation"`), so no valid live-LLM raw outputs exist to recalculate. Historical simulation outputs remain preserved untouched (`Section 4`).
- **Environment Audit:** `GROQ_API_KEY` and `OPENAI_API_KEY` are unset, `groq` SDK is absent, and `ollama list` returned zero pulled models. Per strict fail-closed integrity rules, simulation results are never substituted; live external-LLM comparison remains **pending**.
- **How to Execute the Fair Comparison (`unaugmented_baseline`, `dense_rag_k5`, `bm25_rag_k5`, `hybrid_rag_k5`, `hybrid_reranker_k5` + `K=1,3`):**
  ```bash
  export GROQ_API_KEY="your-key"
  python3 backend/scripts/run_real_experiment.py \
    --backend groq \
    --model llama3-8b-8192 \
    --max-items 60 \
    --retrieval-scope shared_corpus \
    --strict
  ```

---

## 4. Offline Simulation Archive (`is_simulation = true`)

Pre-existing simulation artifacts remain in `backend/data/experiments/` solely for offline pipeline/statistical harness regression testing:
- `backend/data/experiments/benchmark_summary.json` (`N = 300`, generated by `run_benchmark.py`): Closed-book simulated baseline `0.200` faithfulness vs. Dense `K=5` `0.540`, Hybrid `K=5` `0.543`, Hybrid+Rerank `K=5` `0.546`.
- `backend/data/experiments/real_benchmark_summary.json` (`N = 60`, historical run with `"llm_backend": "simulation"`): Closed-book simulated template `0.000` faithfulness vs. `1.000` on Hybrid+Rerank `K=5`.
- `backend/data/experiments/comprehensive_research_summary.json` and `experiments/results/tables/*.md`: Historical synthetic/simulation tables (`RESEARCH_CONTRIBUTION.md` tagged explicitly as simulation archive).

**None of the simulation numbers in Section 4 measure real LLM reasoning or hallucination behavior.**
