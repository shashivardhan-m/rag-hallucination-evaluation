"""Offline regression tests for persisted index integrity and evidence checks."""
import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.core.vector_store import FAISSVectorStore
from scripts.verify_evidence import verify


class VectorSnapshotTests(unittest.TestCase):
    def test_roundtrip_empty_and_repopulate(self):
        with tempfile.TemporaryDirectory() as d:
            store = FAISSVectorStore.create_isolated()
            store.add_chunks([{"chunk_id": "old"}], np.array([[1, 0]]), "old-doc")
            self.assertTrue(store.save_index(d))
            restored = FAISSVectorStore.create_isolated()
            self.assertTrue(restored.load_index(d))
            self.assertEqual(restored.search(np.array([1, 0]))[0]["chunk_id"], "old")
            restored.delete_document("old-doc")
            self.assertTrue(restored.save_index(d))
            self.assertFalse(store.load_index(d))
            store.add_chunks([{"chunk_id": "new"}], np.array([[0, 1, 0]]), "new-doc")
            self.assertEqual(store.search(np.array([0, 1, 0]))[0]["chunk_id"], "new")
            self.assertEqual(len(store.get_all_chunks()), 1)

    def test_reject_mismatched_vectors_without_mutation(self):
        store = FAISSVectorStore.create_isolated()
        with self.assertRaises(ValueError):
            store.add_chunks([{"chunk_id": "one"}], np.ones((2, 3)), "doc")
        self.assertEqual(store.get_all_chunks(), [])
        with self.assertRaises(ValueError):
            store.add_chunks([{"chunk_id": "one"}], np.array([[float("nan")]]), "doc")

    def test_legacy_migration_and_forbidden_global(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "metadata.pkl").write_bytes(pickle.dumps({"metadata": [{"chunk_id": "legacy"}], "dimension": 2}))
            np.save(folder / "embeddings.npy", np.array([[1., 0.]], dtype=np.float32))
            store = FAISSVectorStore.create_isolated()
            self.assertTrue(store.load_index(d))
            self.assertTrue(store.save_index(d))
            self.assertTrue((folder / "snapshot.npz").is_file())
            (folder / "snapshot.npz").unlink()
            (folder / "metadata.pkl").write_bytes(pickle.dumps(eval))
            with self.assertLogs("app.core.vector_store", level="ERROR"):
                self.assertFalse(store.load_index(d))
            self.assertEqual(store.get_all_chunks()[0]["chunk_id"], "legacy")

    def test_corrupted_snapshot_does_not_replace_live_state(self):
        with tempfile.TemporaryDirectory() as d:
            store = FAISSVectorStore.create_isolated()
            store.add_chunks([{"chunk_id": "existing"}], np.ones((1, 2)), "doc")
            np.savez(Path(d) / "snapshot.npz", metadata=np.array('[]'), embeddings=np.ones((1, 2)))
            with self.assertLogs("app.core.vector_store", level="ERROR"):
                self.assertFalse(store.load_index(d))
            self.assertEqual(store.get_all_chunks()[0]["chunk_id"], "existing")


class EvidenceTests(unittest.TestCase):
    def test_generation_aggregate_and_provenance(self):
        keys = {"unaugmented_baseline", "dense_rag_k1", "dense_rag_k3", "dense_rag_k5",
                "bm25_rag_k5", "hybrid_rag_k5", "hybrid_reranker_k5"}
        conditions = {k: {"answer": "answer", "fallback_status": {"simulated": False},
                          "gold_evidence_factual_support": .5,
                          "retrieved_context_faithfulness": None if k == "unaugmented_baseline" else .6}
                      for k in keys}
        report = {"status": "completed", "provenance": "real_llm_experiment", "controlled_settings": {"strict_mode": True},
                  "retrieval_scope": "shared_corpus", "indexed_passages": 450, "total_questions_evaluated": 1,
                  "fallback_status": {"simulated": False}, "config_hash": "test",
                  "condition_results": [{"condition": k, "gold_evidence_factual_support_mean": .5,
                                         "retrieved_context_faithfulness_mean": v["retrieved_context_faithfulness"]}
                                        for k, v in conditions.items()]}
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            summary = folder / "real_benchmark_summary.json"
            (folder / "real_benchmark_raw.jsonl").write_text(json.dumps({"question_id": "q", "config_hash": "test", "conditions": conditions}) + "\n")
            summary.write_text(json.dumps(report))
            verify("generation", folder, count=1)
            report["condition_results"][0]["gold_evidence_factual_support_mean"] = .9
            summary.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "aggregate gold"):
                verify("generation", folder, count=1)
            report["provenance"] = "offline_simulation"
            summary.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "simulated"):
                verify("generation", folder, count=1)


if __name__ == "__main__":
    unittest.main()
