# System Architecture

## Architecture Overview

```
                      +-----------------------------+
                      |     React + TypeScript      |
                      |   Interactive Web Portal    |
                      +--------------+--------------+
                                     | (REST API)
                                     v
                      +-----------------------------+
                      |       FastAPI Backend       |
                      |   Application Routing Layer |
                      +--------------+--------------+
                                     |
         +---------------------------+---------------------------+
         |                                                       |
         v                                                       v
+------------------+                                   +-------------------+
|  Document Engine |                                   | Modular Retriever |
|  Chunker (token  |                                   | - Dense (BGE/FAISS)|
|   estimation)    |                                   | - Sparse (BM25)   |
|  Vector Store    |                                   | - Hybrid (Linear) |
|   (FAISS/NumPy)  |                                   | - Reranker (Cross)|
+--------+---------+                                   +---------+---------+
         |                                                       |
         +---------------------------+---------------------------+
                                     |
                                     v
                      +-----------------------------+
                      |   RAG Pipeline Controller   |
                      | Context Window Conditioning |
                      |    Abstention Guardrails    |
                      +--------------+--------------+
                                     |
                                     v
                      +-----------------------------+
                      |     LLM Gateway Router      |
                      | (Groq, OpenAI, Ollama, HF,  |
                      |   Explicit Simulation)      |
                      +--------------+--------------+
                                     |
                                     v
                      +-----------------------------+
                      |    Hallucination Engine     |
                      | - 3-Way NLI Claim Break     |
                      | - Rank-Sensitive IR Metrics |
                      | - Factual Claim Verification|
                      | - 5-Class Error Taxonomy    |
                      +-----------------------------+
```

## Subsystem Responsibilities

1. **Document Processing (`app.core.document_processor`)**:
   - Ingests PDF, TXT, and MD files.
   - Cleans and normalizes Unicode strings.
   - Chunks text into user-specified character windows (default `512` chars, overlap `128` chars) with sentence boundary awareness and `estimate_tokens`.

2. **Embedding and Vector Index (`app.core.embeddings`, `app.core.vector_store`)**:
   - Generates L2-normalized 768-d embeddings via `BAAI/bge-base-en-v1.5` (or explicit deterministic hash fallback only when `strict_mode=False`).
   - Manages FAISS `IndexFlatIP` inner-product search for exact cosine similarity ranking.

3. **Multi-Strategy Retrieval (`app.core.retriever`)**:
   - `retrieve_semantic`: Dense inner-product vector search.
   - `retrieve_bm25`: Lexical BM25Okapi scoring with IDF and length normalization.
   - `retrieve_hybrid`: Weighted linear combination `(1 - bm25_weight) * dense_cosine + bm25_weight * bm25_min_max_norm` (default `bm25_weight = 0.35`).
   - `retrieve_reranked`: 2-stage retrieval feeding candidate pool (`3 * top_k`) to `cross-encoder/ms-marco-MiniLM-L-6-v2` with sigmoid normalization.

4. **Hallucination Evaluation & Taxonomy (`app.core.evaluator`)**:
   - Claim decomposition via sentence boundary tokenization.
   - 3-Way NLI classification: Supported (Entailment), Contradiction, Unsupported (Neutral).
   - Error categorization into 6 academic error classes: Intrinsic Contradiction, Extrinsic Extrapolation, Entity Fabulation, Cross-Chunk Confusion, Refusal Failure, and Unnecessary Abstention.
   - Reference-based factual verification decoupled from lexical ROUGE-L and embedding BERTScore.
