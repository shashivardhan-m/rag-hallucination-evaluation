# What the experiments can establish

## Judge agreement

The old 22/25 accuracy figure reused all 25 questions from an earlier evaluation. Fifteen responses also had identical IDs. The original calibration and evaluation files were disjoint, but this does not remove historical exposure.

The current 100 examples come from the processed RAGTruth training split. They are held out within this project only. The source data may have been available to pretrained models. Sampling deliberately balances the two labels, and the 25 calibration examples still give a noisy threshold estimate. Exact ID, normalized text and passage checks cannot rule out paraphrases.

A sentence can contain several claims. Short answers, pronouns, citations and abstentions can mislead the NLI judge. A judgement of insufficient evidence does not establish that an answer is false. Inspect individual outputs before attributing errors to retrieval or generation.

## Retrieval

The retrieval benchmark uses 250 queries and 2,000 passages. The 1,550 new passages come from HaluEval. They may contain valid evidence missing from the original relevance labels. The corpus is small and concentrated in two QA sources. Scores do not predict performance on a large document collection.

The reranker still costs extra inference time. One ranking supplies all K values in each sweep. Latency at smaller K is the time for the full ranking, and concurrent CPU workloads affect timing. The Playground allows smaller candidate pools with a possible loss of recall.

## Generation

The generation experiment searches the 450 passages in the two QA files. The larger retrieval-only benchmark has a different search pool. Compare generated answers on their common gold evidence. A closed-book answer has no retrieved context. Do not interpret a small model pilot as evidence about other generators or production traffic.

## Access

Each deployment supports one trusted workspace. Everyone with the password can access its documents, settings, QA sessions and exports. Use separate deployments with private storage, database, FAISS index, credentials and experiment paths for separate users. Keep local development on loopback. Never expose the development servers or the data directory through a public proxy. Deploy behind HTTPS with a private password and restrict allowed origins.

## Engineering & Modeling Scope

- **Cross-encoder latency scaling**: Reranking candidate pools adds cross-attention overhead scaling quadratically with token sequence length, creating a direct latency-accuracy trade-off under CPU inference.
- **Sentential claim splitting**: Punctuation-based claim decomposition can sever anaphoric references or conditional clauses across sentence boundaries, making isolated claims look unentailed.
- **Pretrained NLI domain sensitivity**: `cross-encoder/nli-deberta-v3-small` can under-entail terse numerical answers or specialized terminology when lexical overlap with evidence passages is low.
- **Single-turn evaluation**: The QA and evaluation pipelines target single-turn question answering rather than multi-turn conversational coreference tracking.

## Persistence and operational limits

The vector store uses a single atomically replaced NumPy archive with JSON metadata. It rebuilds its search index from validated vectors rather than reading a native FAISS binary or executing serialized Python globals. Old primitive metadata can be read for migration; the next successful save writes the new archive. Back up and securely retire old index files after migration, since they can contain document text. Database and vector snapshots are still separate stores, so a crash between their updates can require a rebuild. Run one application worker per workspace. No load or adversarial penetration test establishes production readiness.
