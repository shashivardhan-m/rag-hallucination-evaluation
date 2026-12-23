# Benchmark evidence

## Retrieval across 2,000 passages

The pool contains 450 original passages and 1,550 additional HaluEval passages. All 250 questions search the whole pool. BM25 uses the same relevance labels as the original experiment. The additional passages have no relevance judgments.

| K | Recall | Precision | MRR | nDCG | Hit rate |
|---|---:|---:|---:|---:|---:|
| 1 | 0.6467 | 0.8680 | 0.8680 | 0.8680 | 0.8680 |
| 3 | 0.8120 | 0.4466 | 0.8907 | 0.8237 | 0.9160 |
| 5 | 0.8507 | 0.2880 | 0.8943 | 0.8450 | 0.9320 |

[BM25 summary](backend/data/experiments/shared_corpus_bm25_results.json) · [Per-question rankings](backend/data/experiments/shared_corpus_bm25_raw.jsonl)

### Four strategies at K=5

| Strategy | Recall | Precision | MRR | nDCG | Hit rate | Mean time |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.8507 | 0.2880 | 0.8943 | 0.8450 | 0.9320 | 7.63 ms |
| Dense BGE | 0.9773 | 0.3528 | 0.9645 | 0.9634 | 0.9840 | 41.62 ms |
| Hybrid | 0.9613 | 0.3400 | 0.9638 | 0.9493 | 0.9880 | 53.19 ms |
| Hybrid with reranking | 0.9800 | 0.3480 | 0.9953 | 0.9816 | 1.0000 | 340.38 ms |

[Verified run](https://github.com/shashivardhan-m/rag-hallucination-evaluation/actions/runs/51005279794/job/157467890020) · [Full results](backend/data/experiments/shared_corpus_retrieval_results.json) · [Raw rankings](backend/data/experiments/shared_corpus_retrieval_raw.jsonl)

Dense retrieval is the better default when latency matters. Reranking improved Recall@5 by 0.27 percentage points over dense retrieval and put a labelled passage in the top five for every query. It took about eight times as long on this runner. Timing comparisons use this four-strategy run only.

The original [450-passage run](backend/data/experiments/original/shared_corpus_retrieval_results.json) measured 88.53% BM25 Recall@5 and 99.07% dense Recall@5. The expanded BM25 score is 3.46 percentage points lower. The historical dense result belongs to the smaller pool.

The new reranking sweep scores up to 15 candidate pairs per query once and slices the ranking at K=1, 3 and 5. The old method scored up to 27 pairs across three requests. This reduces scoring work across the sweep. A single reranked query still incurs cross-encoder latency. Hardware and concurrent workloads affect measured wall times.

## Judge holdout

The [old result](backend/data/benchmarks/judge_validation_report_legacy25.json) was 22 correct out of 25. Matching the IDs from both earlier 50-item reports to questions in the original parquet file revealed 15 identical responses and **25 repeated questions** in each report. The earlier 88% should not be quoted as an independent validation score.

The [new holdout](backend/data/benchmarks/ragtruth_judge_fresh.json) includes 100 distinct questions from the RAGTruth processed training file. It has 50 faithful and 50 hallucinated responses. The separate 25-item calibration set remains fixed. See [overlap audit and source hashes](backend/data/benchmarks/extension_sources.json).

## Generation and verification

The strict workflow uses SmolLM2-135M-Instruct. It tests a closed-book baseline, dense retrieval at K=1, 3 and 5, BM25, hybrid, and hybrid plus reranking at K=5. Each question receives all seven treatments. Compare gold support across treatments and inspect retrieved-context faithfulness separately. A small instruction model cannot establish how other models perform.

The [benchmark workflow](https://github.com/shashivardhan-m/rag-hallucination-evaluation/actions/workflows/benchmark.yml) publishes three artifacts when their checks pass. They contain the judge evaluation, the four-strategy retrieval sweep and the 60-question generation comparison. Check the run for the relevant commit before quoting any scores. To verify a downloaded artifact, replace the directory argument below with its extracted folder.

```bash
python backend/scripts/verify_evidence.py judge evidence
python backend/scripts/verify_evidence.py retrieval evidence
python backend/scripts/verify_evidence.py generation evidence
python backend/scripts/verify_evidence.py bm25 backend/data/experiments
```

## Simulation archive

The historical 60-question [simulation summary](backend/data/experiments/legacy_simulation_summary.json) has no usable raw rows. The old empty file was removed. New simulation runs write `simulation_benchmark_raw.jsonl` and `simulation_benchmark_summary.json` separately from the real generator outputs. Other historical template studies remain simulation examples only.

## Completed real-inference pilot (December 22, 2026)

The [generation job](https://github.com/shashivardhan-m/rag-hallucination-evaluation/actions/runs/51005279794/job/157467889536) completed all seven conditions on 60 questions, using SmolLM2-135M-Instruct and the strict evaluator. The values below are evaluator scores, not independently human-verified rates of factual correctness.

| Condition | Mean gold support | 95% bootstrap CI | Mean retrieved-context faithfulness | Holm-adjusted paired p-value vs baseline |
|---|---:|---:|---:|---:|
| Closed book | 19.8% | 11.6–28.8% | N/A | N/A |
| Dense K=1 | 53.8% | 43.4–64.7% | 52.3% | 0.0078 |
| Dense K=3 | 33.1% | 24.1–43.2% | 39.3% | 0.3438 |
| Dense K=5 | 38.8% | 29.3–48.8% | 43.7% | 0.1760 |
| BM25 K=5 | 42.3% | 32.5–52.5% | 48.7% | 0.2304 |
| Hybrid K=5 | 41.5% | 31.6–51.6% | 45.2% | 0.1760 |
| Hybrid + reranking K=5 | 37.4% | 28.1–47.5% | 41.0% | 0.2304 |

Only dense K=1 cleared the 0.05 adjusted significance threshold on the paired binary gold-support outcome. The higher mean for K=1 does not establish superiority over other RAG conditions, which were not tested pairwise against it. These results are confined to this model, sample, prompt, and 450-passage generation corpus.

The [judge job](https://github.com/shashivardhan-m/rag-hallucination-evaluation/actions/runs/51005279794/job/157467890252) reported 87/100 agreement with the project-held-out human labels, Cohen's kappa 0.740 (95% CI 0.608–0.872), and faithful-class F1 0.863. This is separate from the historical, overlapping 22/25 result. The [subsequent CI run](https://github.com/shashivardhan-m/rag-hallucination-evaluation/actions/runs/51036519442) reproduced the 87/100 judge result and passed 88 backend tests and the frontend build. These are historical runs, not results from a new inference run.
