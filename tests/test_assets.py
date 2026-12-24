"""Unit tests for backend/app/assets.py (stage 3 M3-3).

Pure-logic tests always run. DB tests run only when
KNOWBASE_ASSET_TEST_DB=1 and KNOWBASE_DB points at a scratch database
with schema.sql + 003 applied -- they never touch the production DB by
accident.

Run: python -m unittest tests.test_assets -v   (from repo root, backend
on sys.path via this file)
"""
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
from app import assets as A  # noqa: E402

SHA_X = "a" * 64
SHA_Y = "b" * 64


class TestReconciliationIdentity(unittest.TestCase):
    def test_identity_holds_with_all_buckets(self):
        counts = {"INDEXED": 10, "FAILED": 1, "INACCESSIBLE": 1,
                  "SKIPPED": 2, "DUPLICATE": 3, "PENDING": 4,
                  "SOURCE_MISSING": 1}
        r = A.reconcile_counts(counts)
        self.assertEqual(r["total"], 22)
        self.assertTrue(r["identity_ok"])
        self.assertEqual(r["buckets"]["failed"], 2)   # FAILED+INACCESSIBLE
        self.assertEqual(r["buckets"]["pending"], 4)
        self.assertTrue(r["file_accounting_complete"])

    def test_identity_break_detected(self):
        r = A.reconcile_counts({"INDEXED": 5}, total=6)
        self.assertFalse(r["identity_ok"])
        self.assertFalse(r["file_accounting_complete"])

    def test_unclassified_discovered_blocks_file_accounting(self):
        # Equation balances, but a DISCOVERED item has no disposition yet.
        r = A.reconcile_counts({"INDEXED": 5, "DISCOVERED": 1})
        self.assertTrue(r["identity_ok"])
        self.assertEqual(r["unclassified_discovered"], 1)
        self.assertFalse(r["file_accounting_complete"])

    def test_unknown_state_raises_not_silently_ignored(self):
        with self.assertRaises(A.AssetError):
            A.reconcile_counts({"INDEXED": 1, "WHATEVER": 1})


class TestDualCompleteness(unittest.TestCase):
    def test_both_complete(self):
        r = A.dual_completeness({"INDEXED": 3, "PENDING": 1},
                                {"COMPLETE": 2})
        self.assertTrue(r["file_accounting_complete"])
        self.assertTrue(r["scan_scope_complete"])
        self.assertTrue(r["is_complete"])
        self.assertEqual(r["completeness_status"], "COMPLETE")

    def test_balanced_file_ledger_does_not_prove_scope(self):
        # B2 core case: files balance, but a directory failed to scan.
        r = A.dual_completeness({"INDEXED": 3},
                                {"COMPLETE": 1, "INACCESSIBLE": 1})
        self.assertTrue(r["file_accounting_complete"])
        self.assertFalse(r["scan_scope_complete"])
        self.assertFalse(r["is_complete"])
        self.assertEqual(r["completeness_status"], "INCOMPLETE")

    def test_unfinished_directory_blocks_scope(self):
        r = A.dual_completeness({"INDEXED": 3},
                                {"COMPLETE": 1, "SCANNING": 1})
        self.assertFalse(r["scan_scope_complete"])
        self.assertFalse(r["is_complete"])

    def test_changed_during_scan_requires_rescan(self):
        r = A.dual_completeness({"INDEXED": 3}, {"COMPLETE": 1},
                                changed_during_scan_count=2)
        self.assertFalse(r["scan_scope_complete"])
        self.assertFalse(r["is_complete"])
        self.assertEqual(r["completeness_status"], "REQUIRES_RESCAN")

    def test_skipped_by_rule_directory_is_in_scope(self):
        r = A.dual_completeness({"SKIPPED": 1},
                                {"COMPLETE": 1, "SKIPPED": 1})
        self.assertTrue(r["is_complete"])

    def test_empty_scope_never_complete(self):
        r = A.dual_completeness({}, {})
        self.assertFalse(r["scan_scope_complete"])
        self.assertFalse(r["is_complete"])


class TestStateMachineAndHashDiscipline(unittest.TestCase):
    def test_legal_and_illegal_transitions(self):
        self.assertTrue(A.can_transition("DISCOVERED", "PENDING"))
        self.assertTrue(A.can_transition("FAILED", "PENDING"))  # retry
        self.assertTrue(A.can_transition("INDEXED", "SOURCE_MISSING"))
        self.assertFalse(A.can_transition("INDEXED", "DUPLICATE"))
        self.assertFalse(A.can_transition("SOURCE_MISSING", "INDEXED"))
        with self.assertRaises(A.AssetError):
            A.check_transition("SKIPPED", "INDEXED")
        with self.assertRaises(A.AssetError):
            A.check_transition("PENDING", "NOPE")

    def test_duplicate_requires_full_sha256_both_sides(self):
        full_a = {"sha256": SHA_X, "hash_status": "FULL_SHA256"}
        full_b = {"sha256": SHA_X, "hash_status": "FULL_SHA256"}
        prescreen = {"sha256": SHA_X, "hash_status": "PRESCREEN_ONLY"}
        other = {"sha256": SHA_Y, "hash_status": "FULL_SHA256"}
        self.assertTrue(A.is_confirmed_duplicate(full_a, full_b))
        self.assertFalse(A.is_confirmed_duplicate(full_a, prescreen))
        self.assertFalse(A.is_confirmed_duplicate(prescreen, prescreen))
        self.assertFalse(A.is_confirmed_duplicate(full_a, other))

    def test_validate_sha256(self):
        self.assertEqual(A.validate_sha256(SHA_X.upper()), SHA_X)
        for bad in ("", "xyz", "a" * 63, "g" * 64):
            with self.assertRaises(A.AssetError):
                A.validate_sha256(bad)


@unittest.skipUnless(os.getenv("KNOWBASE_ASSET_TEST_DB") == "1",
                     "scratch-DB tests disabled")
class TestAssetStoreDb(unittest.TestCase):
    """Runs against a scratch DB (KNOWBASE_DB) with 003 applied."""

    @classmethod
    def setUpClass(cls):
        from app.db.store import Store
        cls.store = Store()
        cls.assets = A.AssetStore(cls.store)
        with cls.store.connect() as c, c.cursor() as cur:
            cur.execute("SELECT count(*) AS n FROM documents")
            assert cur.fetchone()["n"] == 0, "scratch DB must be empty"

    def test_duplicate_identity_separation(self):
        """A6: two Assets, one Content Identity, distinct paths/docs."""
        a = self.assets
        run = a.create_run(r"C:\scratch", "rules-v1", "test")
        ci = a.get_or_create_content_identity(SHA_X, 100)
        self.assertEqual(ci, a.get_or_create_content_identity(SHA_X, 100))
        asset1 = a.create_asset(content_identity_id=ci, run_id=run)
        asset2 = a.create_asset(content_identity_id=ci, run_id=run)
        self.assertNotEqual(asset1, asset2)
        a.upsert_location(asset1, r"C:\scratch", "projA/contract.docx",
                          r"C:\scratch\projA\contract.docx")
        a.upsert_location(asset2, r"C:\scratch", "projB/contract.docx",
                          r"C:\scratch\projB\contract.docx")
        same = a.find_assets_by_content_identity(ci)
        self.assertEqual(len(same), 2)
        paths = {r["current_relative_path"] for r in same}
        self.assertEqual(paths, {"projA/contract.docx",
                                 "projB/contract.docx"})
        # Neither was auto-merged into a Document.
        self.assertTrue(all(r["document_id"] is None for r in same))

    def test_location_history_kept_on_move(self):
        a = self.assets
        run = a.create_run(r"C:\scratch2", "rules-v1", "test")
        asset = a.create_asset(run_id=run)
        a.upsert_location(asset, r"C:\scratch2", "old/name.docx",
                          r"C:\scratch2\old\name.docx")
        a.upsert_location(asset, r"C:\scratch2", "new/name.docx",
                          r"C:\scratch2\new\name.docx")
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute(
                """SELECT relative_path, is_current FROM asset_locations
                   WHERE asset_id=%s ORDER BY first_seen_at""", (asset,))
            rows = cur.fetchall()
        self.assertEqual(len(rows), 2)
        self.assertEqual([r["is_current"] for r in rows], [False, True])
        found = a.find_asset_by_current_location(r"C:\scratch2",
                                                 "new/name.docx")
        self.assertEqual(str(found["id"]), asset)
        self.assertIsNone(a.find_asset_by_current_location(
            r"C:\scratch2", "old/name.docx"))

    def test_manifest_resume_idempotent_and_ledger(self):
        a = self.assets
        run = a.create_run(r"C:\scratch3", "rules-v1", "test")
        item1, created1 = a.register_item(run, "a.docx", "a.docx")
        item1b, created1b = a.register_item(run, "a.docx", "a.docx")
        self.assertTrue(created1)
        self.assertFalse(created1b)          # resume: no second row
        self.assertEqual(item1, item1b)
        a.set_item_state(item1, "PENDING", reason="classified")
        self.assertFalse(a.set_item_state(item1, "PENDING"))  # no-op
        events = A.iter_state_events(self.store, manifest_item_id=item1)
        self.assertEqual([(e["from_state"], e["to_state"]) for e in events],
                         [("DISCOVERED", "PENDING")])
        with self.assertRaises(A.AssetError):
            a.set_item_state(item1, "INDEXED")  # no document_id

    def test_duplicate_guard_and_reconcile(self):
        a = self.assets
        run = a.create_run(r"C:\scratch4", "rules-v1", "test")
        a.upsert_directory(run, "", "COMPLETE", file_count=2)
        i1, _ = a.register_item(run, "one.docx", "one.docx")
        i2, _ = a.register_item(run, "two.docx", "two.docx")
        a.set_item_state(i1, "PENDING", sha256=SHA_X,
                         hash_status="FULL_SHA256")
        # Prescreen-only duplicate must be rejected.
        with self.assertRaises(A.AssetError):
            a.set_item_state(i2, "DUPLICATE", sha256=SHA_X,
                             hash_status="PRESCREEN_ONLY",
                             duplicate_of_item_id=i1)
        # Different full hash must be rejected.
        with self.assertRaises(A.AssetError):
            a.set_item_state(i2, "DUPLICATE", sha256=SHA_Y,
                             hash_status="FULL_SHA256",
                             duplicate_of_item_id=i1)
        a.set_item_state(i2, "DUPLICATE", sha256=SHA_X,
                         hash_status="FULL_SHA256",
                         duplicate_of_item_id=i1)
        report = a.finalize_run(run)
        self.assertEqual(report["total"], 2)
        self.assertTrue(report["identity_ok"])
        self.assertTrue(report["is_complete"])
        run_row = a.get_run(run)
        self.assertEqual(run_row["duplicate_count"], 1)
        self.assertTrue(run_row["is_complete"])

    def test_failed_directory_blocks_completeness_in_db(self):
        a = self.assets
        run = a.create_run(r"C:\scratch5", "rules-v1", "test")
        a.upsert_directory(run, "", "COMPLETE", file_count=1)
        a.upsert_directory(run, "locked", "INACCESSIBLE",
                           error_category="PERMISSION_DENIED")
        a.record_error(run, "PERMISSION_DENIED", "locked", "denied")
        i1, _ = a.register_item(run, "a.docx", "a.docx")
        a.set_item_state(i1, "PENDING")
        report = a.finalize_run(run)
        self.assertTrue(report["file_accounting_complete"])
        self.assertFalse(report["scan_scope_complete"])
        self.assertFalse(report["is_complete"])
        self.assertEqual(report["error_counts"],
                         {"PERMISSION_DENIED": 1})


if __name__ == "__main__":
    unittest.main()
