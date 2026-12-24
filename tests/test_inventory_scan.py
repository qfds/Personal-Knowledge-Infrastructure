"""Tests for backend/app/inventory_scan.py (stage 3 M3-4).

DB-backed: run only with KNOWBASE_ASSET_TEST_DB=1 and KNOWBASE_DB
pointing at a scratch database whose name ends in _test, with
schema.sql + 003 applied. Synthetic trees live in temp dirs and are
deleted afterwards; the scanned tree is never modified by the scanner.

Run: python -m unittest tests.test_inventory_scan -v
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

ENABLED = os.getenv("KNOWBASE_ASSET_TEST_DB") == "1"


@unittest.skipUnless(ENABLED, "scratch-DB tests disabled")
class TestInventoryScan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.db.store import Store
        cls.store = Store()
        with cls.store.connect() as c, c.cursor() as cur:
            cur.execute("SELECT current_database() AS db")
            db = cur.fetchone()["db"]
        assert db.endswith("_test"), f"refusing non-test DB: {db}"

    def setUp(self):
        from app.assets import AssetStore
        from app.inventory_scan import InventoryScanner, ScanOptions
        self.AssetStore = AssetStore
        self.Scanner = InventoryScanner
        self.Options = ScanOptions
        self.assets = AssetStore(self.store)
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute(
                """TRUNCATE asset_state_events, manifest_items,
                   inventory_errors, inventory_directory_status,
                   asset_locations, assets, inventory_runs,
                   content_identities, documents CASCADE""")
        self.tmp = tempfile.mkdtemp(prefix="kb_inv_test_")
        self.root = os.path.join(self.tmp, "tree")
        os.makedirs(self.root)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, rel, content: bytes):
        path = os.path.join(self.root, *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(content)
        return path

    def scan(self, **kw):
        return self.Scanner(self.assets, self.Options(**kw)).scan(self.root)

    # -- basic completeness + duplicate identity separation -------------
    def test_scan_complete_duplicate_separation(self):
        self.write("a/contract.docx", b"same-content")
        self.write("b/contract.docx", b"same-content")   # duplicate copy
        self.write("a/unique.pdf", b"unique")
        self.write("skip.tmp", b"tmp")
        os.makedirs(os.path.join(self.root, "empty"))
        report = self.scan(include_extensions={".docx", ".pdf"})
        self.assertTrue(report["identity_ok"])
        self.assertTrue(report["is_complete"])
        self.assertEqual(report["total"], 4)
        self.assertEqual(report["buckets"]["duplicate"], 1)
        self.assertEqual(report["buckets"]["skipped"], 1)
        self.assertEqual(report["buckets"]["pending"], 2)
        items = {i["relative_path"]: i
                 for i in self.assets.list_items(report["run_id"])}
        dup = [i for i in items.values()
               if i["current_state"] == "DUPLICATE"]
        self.assertEqual(len(dup), 1)
        self.assertEqual(dup[0]["hash_status"], "FULL_SHA256")
        # Two assets share one content identity; paths both kept; no
        # document auto-created/merged.
        ci = dup[0]["detail"]["content_identity_id"]
        same = self.assets.find_assets_by_content_identity(ci)
        self.assertEqual(len(same), 2)
        self.assertEqual({r["current_relative_path"] for r in same},
                         {"a/contract.docx", "b/contract.docx"})
        self.assertTrue(all(r["document_id"] is None for r in same))
        doc = report["documents_reconciliation"]
        self.assertEqual(doc["documents_total"], 0)
        self.assertEqual(doc["not_ingested_count"], 4)

    # -- interrupt + resume ----------------------------------------------
    def test_interrupt_and_resume_no_duplicate_registration(self):
        for i in range(6):
            self.write(f"d{i % 2}/f{i}.docx", f"content-{i}".encode())
        first = self.scan(interrupt_after_files=2)
        self.assertTrue(first["interrupted"])
        self.assertEqual(first["run_status"], "INTERRUPTED")
        self.assertFalse(first["is_complete"])
        run_id = first["run_id"]
        items_after_interrupt = self.assets.list_items(run_id)
        self.assertEqual(len(items_after_interrupt), 2)
        second = self.Scanner(self.assets, self.Options()).scan(
            self.root, run_id=run_id)
        self.assertFalse(second["interrupted"])
        self.assertTrue(second["is_complete"])
        self.assertEqual(second["total"], 6)
        self.assertEqual(second["counters"]["resumed_skipped"], 2)
        self.assertEqual(len(self.assets.list_items(run_id)), 6)

    # -- error scenarios ---------------------------------------------------
    def test_permission_denied_directory_blocks_completeness(self):
        self.write("open/a.docx", b"a")
        self.write("locked/b.docx", b"b")
        real_scandir = os.scandir

        def fake_scandir(path):
            if str(path).endswith("locked"):
                raise PermissionError("denied (synthetic)")
            return real_scandir(path)

        report = self.scan(scandir_fn=fake_scandir)
        self.assertTrue(report["file_accounting_complete"])
        self.assertFalse(report["scan_scope_complete"])
        self.assertFalse(report["is_complete"])  # never false-complete
        self.assertEqual(report["error_counts"].get("PERMISSION_DENIED"), 1)
        self.assertEqual(report["total"], 1)

    def test_vanished_file_recorded(self):
        self.write("gone.docx", b"x")
        self.write("stay.docx", b"y")

        def delete_before_hash(path, rel):
            if rel == "gone.docx" and os.path.exists(path):
                os.remove(path)

        report = self.scan(before_hash=delete_before_hash)
        self.assertEqual(report["error_counts"].get("VANISHED"), 1)
        self.assertEqual(report["buckets"]["failed"], 1)  # INACCESSIBLE
        self.assertTrue(report["identity_ok"])

    def test_changed_during_scan_requires_rescan(self):
        self.write("changing.docx", b"before")
        self.write("stable.docx", b"stable")

        def append_before_hash(path, rel):
            if rel == "changing.docx":
                with open(path, "ab") as fh:
                    fh.write(b"-after")

        report = self.scan(before_hash=append_before_hash)
        self.assertEqual(report["changed_during_scan_count"], 1)
        self.assertEqual(report["error_counts"].get("CHANGED_DURING_SCAN"), 1)
        self.assertFalse(report["is_complete"])
        self.assertEqual(report["completeness_status"], "REQUIRES_RESCAN")
        items = {i["relative_path"]: i
                 for i in self.assets.list_items(report["run_id"])}
        # Hash of a changing file is not trusted as identity.
        self.assertIsNone(items["changing.docx"]["sha256"])
        self.assertEqual(items["changing.docx"]["hash_status"],
                         "PRESCREEN_ONLY")

    def _make_dir_link(self, target, link):
        try:
            os.symlink(target, link, target_is_directory=True)
            return "symlink"
        except (OSError, NotImplementedError):
            pass
        if os.name == "nt":
            r = subprocess.run(["cmd", "/c", "mklink", "/J", link, target],
                               capture_output=True, text=True)
            if r.returncode == 0:
                return "junction"
        return None

    def test_symlink_loop_detected_when_following(self):
        self.write("a/file.docx", b"data")
        kind = self._make_dir_link(self.root,
                                   os.path.join(self.root, "a", "loop"))
        if kind is None:
            self.skipTest("cannot create symlink/junction here")
        report = self.scan(follow_symlinks=True)
        self.assertEqual(report["error_counts"].get("SYMLINK_LOOP"), 1)
        self.assertFalse(report["scan_scope_complete"])
        self.assertFalse(report["is_complete"])
        self.assertEqual(report["total"], 1)  # loop not descended forever

    def test_symlink_recorded_not_followed_by_default(self):
        self.write("a/file.docx", b"data")
        kind = self._make_dir_link(self.root,
                                   os.path.join(self.root, "a", "loop"))
        if kind is None:
            self.skipTest("cannot create symlink/junction here")
        report = self.scan()  # record_only
        self.assertEqual(report["error_counts"].get("SYMLINK_SKIPPED"), 1)
        self.assertTrue(report["is_complete"])  # skipped by explicit rule
        self.assertEqual(report["total"], 1)

    # -- documents reconciliation / move / source missing ------------------
    def _insert_document(self, rel, content: bytes, status="indexed"):
        sha = hashlib.sha256(content).hexdigest()
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute(
                """INSERT INTO documents
                   (source_root, relative_path, file_name, sha256, status)
                   VALUES ('LOCAL_D',%s,%s,%s,%s) RETURNING id""",
                (rel, Path(rel).name, sha, status))
            doc_id = str(cur.fetchone()["id"])
            cur.execute(
                """INSERT INTO document_versions
                   (document_id, version_no, sha256, status)
                   VALUES (%s,1,%s,%s) RETURNING id""",
                (doc_id, sha, status))
            ver_id = str(cur.fetchone()["id"])
            cur.execute(
                "UPDATE documents SET current_version_id=%s WHERE id=%s",
                (ver_id, doc_id))
        return doc_id, ver_id, sha

    def test_documents_reconciliation_classification(self):
        self.write("ingested.docx", b"v1")
        self.write("new.docx", b"new")
        self.write("changed.docx", b"disk-version")
        self._insert_document("ingested.docx", b"v1")
        self._insert_document("changed.docx", b"db-version")
        self._insert_document("missing.docx", b"gone")
        report = self.scan()
        doc = report["documents_reconciliation"]
        self.assertEqual(doc["documents_total"], 3)
        self.assertEqual(doc["already_ingested_count"], 1)
        self.assertEqual(doc["not_ingested_count"], 2)
        self.assertEqual(doc["source_missing_count"], 1)
        self.assertEqual(doc["source_missing_documents"][0]
                         ["relative_path"], "missing.docx")
        self.assertEqual(doc["path_content_mismatch_count"], 1)
        # Document Version now references the Content Identity (A6),
        # asset location history untouched.
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute(
                """SELECT count(*) AS n FROM document_versions
                   WHERE content_identity_id IS NOT NULL""")
            self.assertEqual(cur.fetchone()["n"], 1)
        # Report-only: documents table unchanged in count.
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute("SELECT count(*) AS n FROM documents")
            self.assertEqual(cur.fetchone()["n"], 3)

    def test_duplicate_canonical_prefers_indexed_copy(self):
        # Un-ingested copy at root is traversed before the indexed copy
        # in a subdirectory; post-pass must still classify it DUPLICATE
        # of the indexed item, not PENDING canonical.
        self.write("aaa-copy.docx", b"shared")
        self.write("zzz-copy.docx", b"shared")
        self.write("sub/ingested.docx", b"shared")
        self._insert_document("sub/ingested.docx", b"shared")
        report = self.scan()
        self.assertEqual(report["buckets"]["indexed"], 1)
        self.assertEqual(report["buckets"]["duplicate"], 2)
        self.assertEqual(report["buckets"]["pending"], 0)
        items = {i["relative_path"]: i
                 for i in self.assets.list_items(report["run_id"])}
        indexed_id = str(items["sub/ingested.docx"]["id"])
        for rel in ("aaa-copy.docx", "zzz-copy.docx"):
            self.assertEqual(items[rel]["current_state"], "DUPLICATE")
            self.assertEqual(str(items[rel]["duplicate_of_item_id"]),
                             indexed_id)

    def test_move_rename_keeps_asset_and_history(self):
        self.write("old/name.docx", b"movable")
        first = self.scan()
        asset_before = self.assets.find_asset_by_current_location(
            os.path.abspath(self.root), "old/name.docx")
        os.makedirs(os.path.join(self.root, "new"))
        os.rename(os.path.join(self.root, "old", "name.docx"),
                  os.path.join(self.root, "new", "name.docx"))
        second = self.scan()
        self.assertEqual(second["counters"]["moved_assets"], 1)
        asset_after = self.assets.find_asset_by_current_location(
            os.path.abspath(self.root), "new/name.docx")
        self.assertEqual(str(asset_before["id"]), str(asset_after["id"]))
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute(
                """SELECT relative_path, is_current FROM asset_locations
                   WHERE asset_id=%s ORDER BY first_seen_at""",
                (str(asset_after["id"]),))
            rows = cur.fetchall()
        self.assertEqual([(r["relative_path"], r["is_current"])
                          for r in rows],
                         [("old/name.docx", False),
                          ("new/name.docx", True)])
        self.assertTrue(first["is_complete"] and second["is_complete"])

    def test_source_missing_marked_after_completed_scan(self):
        self.write("keep.docx", b"keep")
        self.write("delete-me.docx", b"bye")
        self.scan()
        os.remove(os.path.join(self.root, "delete-me.docx"))
        report = self.scan()
        self.assertEqual(report["counters"]["source_missing_marked"], 1)
        self.assertEqual(report["buckets"]["source_missing"], 1)
        self.assertTrue(report["identity_ok"])
        self.assertTrue(report["is_complete"])
        asset = self.assets.find_asset_by_current_location(
            os.path.abspath(self.root), "keep.docx")
        self.assertIsNotNone(asset)
        self.assertIsNone(self.assets.find_asset_by_current_location(
            os.path.abspath(self.root), "delete-me.docx"))

    def test_missing_root_refused(self):
        with self.assertRaises(Exception):
            self.Scanner(self.assets, self.Options()).scan(
                os.path.join(self.tmp, "does-not-exist"))


if __name__ == "__main__":
    unittest.main()
