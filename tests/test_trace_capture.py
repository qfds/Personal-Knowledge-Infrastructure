"""M4-0 T1 unit tests: layer snapshot capture semantics (pure, no DB)."""
from __future__ import annotations
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.retrieval import trace_capture as tc


def cands(n, score0=1.0):
    return [{"unit_id": f"u{i}", "score": score0 - i * 0.001, "rank": i + 1}
            for i in range(n)]


class LayerSnapshotTests(unittest.TestCase):
    def test_complete_when_all_captured(self):
        layer = tc.build_layer(layer_name="dense", layer_seq=1,
                               configured_top_k=50, actual_top_k=200,
                               candidates=cands(200))
        self.assertEqual(layer["snapshot_status"], "COMPLETE")
        self.assertEqual(layer["returned_count"], 200)
        self.assertEqual(layer["captured_count"], 200)
        self.assertIsNone(layer["capture_error"])
        self.assertEqual(layer["configured_top_k"], 50)
        self.assertEqual(layer["actual_top_k"], 200)

    def test_capture_limit_exceeded_is_partial_not_silent(self):
        layer = tc.build_layer(layer_name="rrf", layer_seq=3,
                               configured_top_k=None, actual_top_k=None,
                               candidates=cands(180), capture_limit=100)
        self.assertEqual(layer["snapshot_status"], "PARTIAL")
        self.assertEqual(layer["returned_count"], 180)
        self.assertEqual(layer["captured_count"], 100)
        self.assertIn("CAPTURE_LIMIT_EXCEEDED", layer["capture_error"])
        self.assertTrue(layer["detail"]["returned_set_hash"])

    def test_hash_is_order_and_precision_sensitive(self):
        a = tc.build_layer(layer_name="rerank", layer_seq=5,
                           configured_top_k=60, actual_top_k=60,
                           candidates=[{"unit_id": "x", "score": 0.5432991, "rank": 1},
                                       {"unit_id": "y", "score": 0.5432992, "rank": 2}])
        b = tc.build_layer(layer_name="rerank", layer_seq=5,
                           configured_top_k=60, actual_top_k=60,
                           candidates=[{"unit_id": "y", "score": 0.5432992, "rank": 1},
                                       {"unit_id": "x", "score": 0.5432991, "rank": 2}])
        self.assertNotEqual(a["snapshot_hash"], b["snapshot_hash"])

    def test_failed_layer(self):
        layer = tc.failed_layer(layer_name="bm25", layer_seq=2,
                                error=RuntimeError("boom"))
        self.assertEqual(layer["snapshot_status"], "FAILED")
        self.assertIn("boom", layer["capture_error"])
        self.assertEqual(layer["captured_count"], 0)

    def test_execution_status(self):
        ok = tc.build_layer(layer_name="dense", layer_seq=1,
                            configured_top_k=50, actual_top_k=200,
                            candidates=cands(3))
        bad = tc.failed_layer(layer_name="bm25", layer_seq=2,
                              error=RuntimeError("x"))
        self.assertEqual(tc.execution_status([ok]), "COMPLETE")
        self.assertEqual(tc.execution_status([ok, bad]), "PARTIAL")
        self.assertEqual(tc.execution_status([bad]), "FAILED")


class DiversifyAnalysisTests(unittest.TestCase):
    def ranked(self):
        rows = []
        for i in range(4):
            rows.append({"unit_id": f"a{i}", "rel": 0.9 - i * 0.01,
                         "rerank_rank": i + 1, "doc_key_hash": "A"})
        rows.append({"unit_id": "a4", "rel": 0.85, "rerank_rank": 5,
                     "doc_key_hash": "A"})
        rows.append({"unit_id": "b0", "rel": 0.80, "rerank_rank": 6,
                     "doc_key_hash": "B"})
        rows.append({"unit_id": "b1", "rel": 0.79, "rerank_rank": 7,
                     "doc_key_hash": "B"})
        rows.append({"unit_id": "c0", "rel": 0.10, "rerank_rank": 8,
                     "doc_key_hash": "C"})
        return rows

    def test_reasons(self):
        selected = ["a0", "a1", "a2", "a3", "b0"]
        elim = {e["unit_id"]: e for e in tc.analyze_eliminated(
            self.ranked(), selected, limit=5, max_per_doc=4)}
        self.assertEqual(elim["a4"]["reason"], "quota_excluded")
        self.assertTrue(elim["a4"]["quota_blocked_at_end"])
        self.assertFalse(elim["a4"]["participated_until_slots_full"])
        self.assertEqual(elim["b1"]["reason"], "final_full_truncation")
        self.assertTrue(elim["b1"]["slots_full"])
        self.assertEqual(elim["c0"]["reason"], "final_full_truncation")

    def test_penalty_suppressed(self):
        rows = [
            {"unit_id": "a0", "rel": 0.90, "rerank_rank": 1, "doc_key_hash": "A"},
            {"unit_id": "a1", "rel": 0.89, "rerank_rank": 2, "doc_key_hash": "A"},
            {"unit_id": "a2", "rel": 0.88, "rerank_rank": 3, "doc_key_hash": "A"},
            {"unit_id": "b0", "rel": 0.50, "rerank_rank": 4, "doc_key_hash": "B"},
            {"unit_id": "a3", "rel": 0.60, "rerank_rank": 5, "doc_key_hash": "A"},
        ]
        elim = {e["unit_id"]: e for e in tc.analyze_eliminated(
            rows, ["a0", "a1", "a2", "b0"], limit=4, max_per_doc=4)}
        self.assertEqual(elim["a3"]["reason"], "penalty_suppressed")
        self.assertTrue(elim["a3"]["penalty_decisive"])
        self.assertEqual(elim["a3"]["doc_count_at_end"], 3)


if __name__ == "__main__":
    unittest.main()
