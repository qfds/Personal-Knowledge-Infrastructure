"""VM tests for child-B stage-1 deliverables (stdlib only; psycopg and
qdrant_client are stubbed via sys.modules). Covers spec §3.9 (backup
logic, by pattern inspection -- the .ps1 itself cannot run in this VM),
§3.15 (backfill logic) and §3.16 (build driver logic). Run:
    python3 tests/test_stage1_child_b.py
"""
import importlib.util
import io
import json
import re
import sys
import types
import unittest
import uuid
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


backfill = load_module("backfill_v1_chunks", ROOT / "scripts" / "backfill_v1_chunks.py")
build_drv = load_module("build_index_v2", ROOT / "scripts" / "build_index_v2.py")

MIGRATION = ROOT / "backend" / "db" / "migrations" / "001_stage1.sql"
BACKUP_PS1 = ROOT / "deploy" / "backup_daily.ps1"


class TestChunkText(unittest.TestCase):
    def test_short_text_single_piece(self):
        self.assertEqual(backfill.chunk_text("abc"), ["abc"])
        self.assertEqual(backfill.chunk_text("x" * 800), ["x" * 800])

    def test_boundary_801(self):
        text = "".join(str(i % 10) for i in range(801))
        pieces = backfill.chunk_text(text)
        self.assertEqual(len(pieces), 2)
        self.assertEqual(pieces[0], text[0:800])
        self.assertEqual(pieces[1], text[700:801])

    def test_determinism(self):
        text = "abcdefghij" * 500
        self.assertEqual(backfill.chunk_text(text), backfill.chunk_text(text))

    def test_cap_4001(self):
        text = "a" * (4001 * 700 + 1)
        pieces = backfill.chunk_text(text)
        self.assertEqual(len(pieces), 4001)

    def test_empty_text_single_empty_piece(self):
        # Matches v1 chunk_text: len('') <= 800 -> [''].
        self.assertEqual(backfill.chunk_text(""), [""])

    def test_char_offsets_and_roundtrip(self):
        text = "".join(chr(97 + (i % 26)) for i in range(5000))
        for chunk in backfill.recompute_unit("u1", text):
            cs, ce = chunk["char_start"], chunk["char_end"]
            self.assertTrue(0 <= cs < ce <= len(text))
            self.assertEqual(text[cs:ce], chunk["text"])


class TestPointIds(unittest.TestCase):
    def test_deterministic_and_matches_uuid5(self):
        uid = "11111111-2222-3333-4444-555555555555"
        expected = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{uid}:3"))
        self.assertEqual(str(backfill.point_id_for(uid, 3)), expected)
        self.assertEqual(backfill.point_id_for(uid, 3),
                         backfill.point_id_for(uid, 3))
        self.assertNotEqual(backfill.point_id_for(uid, 3),
                            backfill.point_id_for(uid, 4))


class TestBackfillReport(unittest.TestCase):
    def _units_points(self):
        # unit A: 801 chars -> 2 pieces; unit B: 10 chars -> 1 piece.
        text_a = "A" * 801
        text_b = "B" * 10
        units = [("unit-a", "doc-1", text_a), ("unit-b", "doc-1", text_b)]
        points = {}
        for unit_id, _d, text in units:
            for chunk in backfill.recompute_unit(unit_id, text):
                points[chunk["point_id"]] = {"content_unit_id": unit_id}
        return units, points

    def test_reconciliation_clean(self):
        units, points = self._units_points()
        matched, no_point, orphans, summary = backfill.build_report(units, points)
        self.assertEqual(summary["total_v1_points"], 3)
        self.assertEqual(summary["matched"], 3)
        self.assertEqual(summary["no_point_pieces"], 0)
        self.assertEqual(summary["orphan_points"], 0)
        self.assertTrue(summary["reconciled"])
        self.assertEqual(summary["matched"] + summary["orphan_points"], 3)

    def test_orphan_listed_and_reconciled(self):
        units, points = self._units_points()
        orphan_id = str(uuid.uuid4())
        points[orphan_id] = {"content_unit_id": "gone-unit"}
        matched, no_point, orphans, summary = backfill.build_report(units, points)
        self.assertEqual(summary["total_v1_points"], 4)
        self.assertEqual(len(orphans), 1)
        self.assertEqual(orphans[0]["point_id"], orphan_id)
        self.assertTrue(summary["reconciled"])
        self.assertAlmostEqual(summary["orphan_ratio"], 0.25)

    def test_no_point_piece_listed(self):
        units, points = self._units_points()
        # Drop one real point: its piece becomes a no-point piece.
        dropped = next(iter(points))
        del points[dropped]
        matched, no_point, orphans, summary = backfill.build_report(units, points)
        self.assertEqual(len(no_point), 1)
        self.assertEqual(no_point[0]["point_id"], dropped)
        self.assertEqual(summary["matched"], 2)

    def test_insert_matched_sql_shape(self):
        class FakeCur:
            def __init__(self): self.calls = []
            def executemany(self, sql, params): self.calls.append((sql, list(params)))
            def __enter__(self): return self
            def __exit__(self, *a): return False
        class FakeConn:
            def __init__(self): self.cur = FakeCur(); self.committed = False
            def cursor(self): return self.cur
            def commit(self): self.committed = True
        conn = FakeConn()
        matched = [{"unit_id": "u", "chunk_index": 0, "char_start": 0,
                    "char_end": 5, "point_id": "p"}]
        backfill.insert_matched(conn, matched)
        sql, params = conn.cur.calls[0]
        self.assertIn("INSERT INTO content_chunks", sql)
        self.assertIn("'v1'", sql)
        self.assertIn("ON CONFLICT (unit_id, chunk_index, index_version) DO NOTHING", sql)
        self.assertEqual(params, [("u", 0, 0, 5, "p")])
        self.assertTrue(conn.committed)


class TestBackfillMain(unittest.TestCase):
    """End-to-end main() with stubbed psycopg + qdrant_client."""

    def _install_stubs(self, units, points, insert_sink):
        fake_psycopg = types.ModuleType("psycopg")

        class FakeCur:
            def __init__(self, rows): self.rows = rows
            def execute(self, *a, **k): pass
            def fetchall(self): return units
            def executemany(self, sql, params):
                insert_sink.extend(params)
            def __enter__(self): return self
            def __exit__(self, *a): return False

        class FakeConn:
            def cursor(self): return FakeCur(units)
            def commit(self): pass
            def close(self): pass

        fake_psycopg.connect = lambda dsn: FakeConn()
        fake_qc = types.ModuleType("qdrant_client")

        class FakePoint:
            def __init__(self, pid, payload): self.id = pid; self.payload = payload

        class FakeClient:
            def __init__(self, url=None): pass
            def scroll(self, collection_name, limit, with_payload, offset=None):
                pts = [FakePoint(pid, pl) for pid, pl in points.items()]
                return (pts, None)

        fake_qc.QdrantClient = FakeClient
        sys.modules["psycopg"] = fake_psycopg
        sys.modules["qdrant_client"] = fake_qc
        self.addCleanup(lambda: (sys.modules.pop("psycopg", None),
                                 sys.modules.pop("qdrant_client", None)))

    def _units_points(self):
        units = [("unit-a", "doc-1", "A" * 801), ("unit-b", "doc-1", "B" * 10)]
        points = {}
        for unit_id, _d, text in units:
            for chunk in backfill.recompute_unit(unit_id, text):
                points[chunk["point_id"]] = {"content_unit_id": unit_id}
        return units, points

    def test_main_dry_run_inserts_nothing(self):
        units, points = self._units_points()
        sink = []
        self._install_stubs(units, points, sink)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = backfill.main(["--dry-run"])
        self.assertEqual(rc, 0)
        self.assertEqual(sink, [])
        self.assertIn('"matched": 3', buf.getvalue())

    def test_main_insert_path(self):
        units, points = self._units_points()
        sink = []
        self._install_stubs(units, points, sink)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = backfill.main([])
        self.assertEqual(rc, 0)
        self.assertEqual(len(sink), 3)
        self.assertIn("INSERTED 3", buf.getvalue())

    def test_main_orphan_over_5pct_exits_2_and_inserts_nothing(self):
        units, points = self._units_points()
        for i in range(3):  # 3 orphans / 6 total = 50% > 5%
            points[str(uuid.uuid4())] = {"content_unit_id": "gone"}
        sink = []
        self._install_stubs(units, points, sink)
        buf, err = io.StringIO(), io.StringIO()
        with redirect_stdout(buf), redirect_stderr(err):
            rc = backfill.main([])
        self.assertEqual(rc, 2)
        self.assertEqual(sink, [])
        self.assertIn("exceeds", err.getvalue())

    def test_main_no_point_piece_exits_2(self):
        units, points = self._units_points()
        del points[next(iter(points))]
        sink = []
        self._install_stubs(units, points, sink)
        buf, err = io.StringIO(), io.StringIO()
        with redirect_stdout(buf), redirect_stderr(err):
            rc = backfill.main([])
        self.assertEqual(rc, 2)
        self.assertEqual(sink, [])


class TestBuildDriver(unittest.TestCase):
    def _fake_urlopen(self, script):
        """script: list of (status, payload-dict) served in order."""
        calls = {"n": 0}

        class FakeResp:
            def __init__(self, status, payload):
                self.status = status
                self._body = json.dumps(payload).encode()
            def read(self): return self._body
            def __enter__(self): return self
            def __exit__(self, *a): return False

        def urlopen(req, timeout=None):
            calls["n"] += 1
            status, payload = script[min(calls["n"] - 1, len(script) - 1)]
            # Record the request for header assertions.
            urlopen.last_req = req
            return FakeResp(status, payload)
        urlopen.calls = calls
        return urlopen

    def test_ready_after_polling_exits_0(self):
        script = [
            (200, {"build_id": "b-1"}),
            (200, {"build_id": "b-1", "status": "building"}),
            (200, {"build_id": "b-1", "status": "verifying"}),
            (200, {"build_id": "b-1", "status": "ready",
                   "integrity": {"docs": 7, "missing": []}}),
        ]
        fake = self._fake_urlopen(script)
        with mock.patch.dict("os.environ", {"KB_API_TOKEN": "tok-secret"}), \
             mock.patch("urllib.request.urlopen", fake):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = build_drv.main(["--poll-seconds", "0", "--timeout-seconds", "60"])
        self.assertEqual(rc, 0)
        self.assertIn("BUILD_READY", buf.getvalue())
        self.assertIn('"integrity"', buf.getvalue())
        self.assertNotIn("tok-secret", buf.getvalue())
        self.assertEqual(fake.calls["n"], 4)

    def test_failed_exits_1(self):
        script = [
            (200, {"build_id": "b-2"}),
            (200, {"build_id": "b-2", "status": "failed",
                   "error": "doc X missing"}),
        ]
        with mock.patch.dict("os.environ", {"KB_API_TOKEN": "t"}), \
             mock.patch("urllib.request.urlopen", self._fake_urlopen(script)):
            buf, err = io.StringIO(), io.StringIO()
            with redirect_stdout(buf), redirect_stderr(err):
                rc = build_drv.main(["--poll-seconds", "0"])
        self.assertEqual(rc, 1)
        self.assertIn("BUILD_FAILED", err.getvalue())

    def test_missing_token_exits_1(self):
        env = {k: v for k, v in __import__("os").environ.items()
               if k != "KB_API_TOKEN"}
        with mock.patch.dict("os.environ", env, clear=True):
            err = io.StringIO()
            with redirect_stderr(err):
                rc = build_drv.main([])
        self.assertEqual(rc, 1)
        self.assertIn("KB_API_TOKEN", err.getvalue())

    def test_timeout_exits_1(self):
        script = [(200, {"build_id": "b-3"}),
                  (200, {"build_id": "b-3", "status": "building"})]
        with mock.patch.dict("os.environ", {"KB_API_TOKEN": "t"}), \
             mock.patch("urllib.request.urlopen", self._fake_urlopen(script)):
            err = io.StringIO()
            with redirect_stderr(err):
                rc = build_drv.main(["--poll-seconds", "0",
                                     "--timeout-seconds", "0"])
        self.assertEqual(rc, 1)
        self.assertIn("timed out", err.getvalue())

    def test_auth_header_and_body(self):
        seen = {}

        class FakeResp:
            status = 200
            def read(self): return b'{"build_id": "b-9", "status": "ready"}'
            def __enter__(self): return self
            def __exit__(self, *a): return False

        def urlopen(req, timeout=None):
            if req.data is not None:  # only the POST carries a body
                seen["url"] = req.full_url
                seen["auth"] = req.get_header("Authorization")
                seen["body"] = req.data
            return FakeResp()
        with mock.patch.dict("os.environ", {"KB_API_TOKEN": "tok-xyz"}), \
             mock.patch("urllib.request.urlopen", urlopen):
            with redirect_stdout(io.StringIO()):
                rc = build_drv.main(["--api-base", "http://127.0.0.1:8000"])
        self.assertEqual(rc, 0)
        self.assertEqual(seen["auth"], "Bearer tok-xyz")
        self.assertEqual(json.loads(seen["body"]), {"target_version": "v2"})
        self.assertTrue(seen["url"].endswith("/api/v1/admin/build"))


class TestMigrationSql(unittest.TestCase):
    def setUp(self):
        self.sql = MIGRATION.read_text(encoding="utf-8")

    def test_seed_values_measured(self):
        self.assertIn("mixed (pdf_parser/docx_parser/excel_parser/ppt_parser/text_parser/email_parser)", self.sql)
        self.assertIn("pdf 1.0; docx 2.0; excel 1.0; ppt 1.0; text 1.0; email 1.0", self.sql)
        self.assertIn("jieba+cjk-bigram", self.sql)
        self.assertIn("unmeasured (dsh python not readable locally)", self.sql)
        self.assertIn("BAAI/bge-m3", self.sql)
        self.assertIn("63e63ad1d2bcdc14f34264f07f790245d3c3c641316dbe864fa748b1474e280e", self.sql)
        self.assertIn("VALUES (1, 'v1', 'v1')", self.sql)

    def test_tables_and_columns(self):
        for token in ["CREATE TABLE IF NOT EXISTS index_generations",
                      "CREATE TABLE IF NOT EXISTS index_state",
                      "CREATE TABLE IF NOT EXISTS index_builds",
                      "CREATE TABLE IF NOT EXISTS index_build_items",
                      "CREATE TABLE IF NOT EXISTS content_chunks",
                      "ALTER TABLE content_units ADD COLUMN IF NOT EXISTS index_version",
                      "ALTER TABLE content_units ADD COLUMN IF NOT EXISTS attempt_id",
                      "ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS attempt_id",
                      "ALTER TABLE tabular_objects ADD COLUMN IF NOT EXISTS attempt_id",
                      "ALTER TABLE email_messages ADD COLUMN IF NOT EXISTS attempt_id",
                      "CREATE UNIQUE INDEX IF NOT EXISTS uq_cu_nat"]:
            self.assertIn(token, self.sql)

    def test_no_target_index_version_and_no_deletes(self):
        self.assertNotIn("target_index_version", self.sql)
        self.assertNotIn("DROP TABLE", self.sql)
        self.assertNotIn("DELETE FROM", self.sql)
        self.assertNotIn("TRUNCATE", self.sql)

    def test_repair_section(self):
        self.assertIn("DATA-CONFORMANCE REPAIR", self.sql)
        self.assertIn("ON CONFLICT (document_id, sha256) DO NOTHING", self.sql)
        self.assertIn("SET current_version_id", self.sql)
        self.assertIn("cu.document_version_id IS NULL", self.sql)
        # Repair precedes the unique index it enables.
        self.assertLess(self.sql.index("DATA-CONFORMANCE REPAIR"),
                        self.sql.index("CREATE UNIQUE INDEX IF NOT EXISTS uq_cu_nat"))


class TestBackupScriptLogic(unittest.TestCase):
    """VM-checkable part of §3.9: filename patterns + script structure.
    The .ps1 itself cannot execute in this VM (no PowerShell)."""

    def setUp(self):
        self.ps1 = BACKUP_PS1.read_text(encoding="utf-8")

    def test_filename_patterns(self):
        pats = [r"^pg-\d{8}\.dump$",
                r"^qdrant-.+-\d{8}\.snapshot$",
                r"^backup-manifest-\d{8}\.json$"]
        good = ["pg-20261219.dump",
                "qdrant-pki_chunks_bge_m3_v1-20261219.snapshot",
                "qdrant-pki_chunks_bge_m3_v2-20261219.snapshot",
                "backup-manifest-20261219.json"]
        bad = ["notes.txt", "pg-2026121.dump", "pg-20261219.dump.bak",
               "qdrant-x-20261219.snapshot.bak", "backup-manifest-20261219.json.tmp",
               "pg-20261219.sql"]
        for name in good:
            self.assertTrue(any(re.match(pat, name) for pat in pats), name)
        for name in bad:
            self.assertFalse(any(re.match(p, name) for p in pats), name)

    def test_strict_order_and_verification_markers(self):
        for token in ["pg_restore", "Get-FileHash", "checksum",
                      "backup-manifest", "RetentionDays",
                      "no old files were deleted",
                      "newest complete good"]:
            self.assertIn(token, self.ps1)
        # Cleanup step number (5) comes after manifest step (4).
        self.assertLess(self.ps1.index("STEP 4"), self.ps1.index("STEP 5"))
        # Password is never printed: no Write-Output/Write-Log of the value.
        self.assertNotRegex(self.ps1, r"Write-(Output|Log).*PGPASSWORD\s*=\s*\$")
        self.assertIn("never printed", self.ps1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
