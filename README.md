# RAG hallucination evaluation

Compare closed-book answers with retrieval-augmented answers. The evaluator checks every answer against the same gold evidence. For RAG answers it also scores agreement with the passages the generator actually saw.

[Results and evidence](EXPERIMENT_RESULTS.md) · [Methodology](METHODOLOGY.md) · [Limitations](LIMITATIONS.md) · [Benchmark runs](https://github.com/shashivardhan-m/rag-hallucination-evaluation/actions/workflows/benchmark.yml)

## What changed

- The dashboard consumes the arrays returned by the API client. CI runs the TypeScript compiler and Vite on every push to main and every pull request to main.
- Uploaded files are private. One deployment serves one trusted workspace. Settings changes are validated as a group.
- The experiment runner uses shared retrieval by default, even in a small generation sample. Both retrieval modes use a separate index so experiments cannot clear the live document store.
- The retrieval benchmark includes 2,000 sourced passages for 250 questions. Dense retrieval reached **97.73% Recall@5**. Hybrid with reranking reached **98.00%** and took 340 ms per query versus 42 ms for dense retrieval on the same runner.
- The judge holdout has 100 human-labelled responses drawn from new question groups. The earlier 88% figure reused questions from previous evaluations.
- Simulation runs write separate files. The benchmark workflow checks the raw evidence before uploading its results.

## Local setup

Use Python 3.11 or 3.12 and Node.js 24. The first model run downloads weights. The local LLM path needs no paid API key.

```bash
python3 -m venv backend/venv
source backend/venv/bin/activate
python -m pip install --upgrade pip
# Linux CPU example
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r backend/requirements.txt
(cd frontend && npm ci && npm run build)
make test
./start.sh
```

Open [the dashboard](http://localhost:5173) or [the API documentation](http://127.0.0.1:8000/docs). The startup script enables loopback development access. A configured password takes precedence.

## Private deployment

The backend denies workspace requests by default. Set `WORKSPACE_PASSWORD` to a unique secret in the server environment. Keep `LOCAL_DEVELOPMENT=false` and use the HTTP Basic username `researcher`. Serve the compiled frontend and API on the same HTTPS origin. Restrict `CORS_ORIGINS` to the deployed origin. Only the minimal `/health` endpoint is public. Never serve the uploads directory or run the development proxy publicly.

A password grants full access to that workspace. Use separate service instances and separate database, upload, index and experiment storage for different users. The app has no per-user accounts within an instance.

## Reproduce the measurements

Run from the repository root with the virtual environment active. The prepared inputs are included.

```bash
make validate
python backend/scripts/evaluate_shared_corpus.py --bm25-only
make evaluate-shared-corpus
python backend/scripts/run_real_experiment.py \
  --backend huggingface --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --max-items 60 --seed 42 --max-tokens 96 --strict --no-cache
```

The last command runs seven conditions on a balanced sample of 60 questions. Remove `--max-items 60` to use all 250. The generation corpus contains the original 450 passages. The retrieval-only sweep adds 1,550 HaluEval passages. Use `--retrieval-scope isolated` only to diagnose behavior with question-specific evidence.

The **Benchmark evidence** workflow runs the judge, four retrieval strategies and real generation on changes to benchmark inputs or on manual dispatch. It publishes each verified result as a separate artifact. The regular CI job also tests the simulation harness.

For a smaller reranking budget use the Playground selector or set `rerank_multiplier` to 1, 2 or 3 in a search or QA request. At K=5 these limits score 5, 10 or 15 candidates respectively. The benchmark default is 3.

## Source data

[Extension provenance](backend/data/benchmarks/extension_sources.json) records source hashes, class balance and overlap with earlier runs. To regenerate the extension, obtain the processed RAGTruth [train](https://huggingface.co/datasets/wandb/RAGTruth-processed/resolve/main/data/train-00000-of-00001.parquet) and [test](https://huggingface.co/datasets/wandb/RAGTruth-processed/resolve/main/data/test-00000-of-00001.parquet) files and [HaluEval QA](https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/qa_data.json).

```bash
python backend/scripts/prepare_extension.py --train train.parquet --test test.parquet --halu qa_data.json
```

The dataset preparation script checks hashes before writing files. The older `prepare_real_benchmarks.py` regenerates the original splits only. Source datasets and model weights retain their respective terms. See [LICENSE](LICENSE) for the project code.
