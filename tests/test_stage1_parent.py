"""VM tests for the parent-owned stage-1 core (stdlib only).

Stubs qdrant_client / sentence_transformers / jieba via sys.modules
(none installed in the VM). No network, no dell. Run:
    python3 tests/test_stage1_parent.py
Covers spec §3.3 (scan hash verdict), §3.4 (path safety), §3.6
(connections), §3.10 (publish/attempt/idempotency), §3.11 (location
mapping), §3.12 (S1-07 payload indexes), §3.13 (single version read),
§3.16 (build integrity check).
"""
import hashlib
import json
import os
import sys
import tempfile
import types
import unittest
import uuid
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# ---- stub qdrant_client ----
_qc = types.ModuleType("qdrant_client")
_qc_models = types.ModuleType("qdrant_client.models")


class _FakeEnum:
    def __init__(self, name):
        self.name = name


class Distance:
    COSINE = "Cosine"


class VectorParams:
    def __init__(self, size, distance):
        self.size = size
        self.distance = distance


class PointStruct:
    def __init__(self, id, vector, payload):
        self.id = id
        self.vector = vector
        self.payload = payload


class Filter:
    def __init__(self, must=None, should=None, must_not=None):
        self.must = must or []
        self.should = should or []
        self.must_not = must_not or []


class FieldCondition:
    def __init__(self, key, match=None, range=None):
        self.key = key
        self.match = match
        self.range = range


class MatchValue:
    def __init__(self, value):
        self.value = value


class MatchAny:
    def __init__(self, any):
        self.any = any


class PayloadSchemaType:
    KEYWORD = "keyword"


class FilterSelector:
    def __init__(self, filter):
        self.filter = filter


for _n, _v in [("Distance", Distance), ("VectorParams", VectorParams),
               ("PointStruct", PointStruct), ("Filter", Filter),
               ("FieldCondition", FieldCondition), ("MatchValue", MatchValue),
               ("MatchAny", MatchAny), ("PayloadSchemaType", PayloadSchemaType),
               ("FilterSelector", FilterSelector)]:
    setattr(_qc_models, _n, _v)


class _FakeQdrantClient:
    """Records calls; payload_schema is configurable per test."""
    instances = []

    def __init__(self, url=None, **kw):
        self.url = url
        self.created_collections = []
        self.created_indexes = []  # (collection, field)
        self.deleted = []
        self.set_payload_calls = []
        self.upserted = []
        self.payload_schema = {}
        self.collections = ["pki_chunks_bge_m3_v1"]
        self.count_result = 0
        self.search_result = []
        _FakeQdrantClient.instances.append(self)

    def collection_exists(self, name):
        return name in self.collections

    def create_collection(self, collection_name, vectors_config):
        self.created_collections.append(collection_name)
        self.collections.append(collection_name)

    def get_collection(self, name):
        m = mock.Mock()
        m.payload_schema = dict(self.payload_schema)
        return m

    def create_payload_index(self, collection_name, field_name, field_schema):
        self.created_indexes.append((collection_name, field_name))
        self.payload_schema[field_name] = "keyword"

    def upsert(self, collection_name, points):
        self.upserted.extend(points)

    def delete(self, collection_name, points_selector):
        self.deleted.append((collection_name, points_selector))

    def set_payload(self, collection_name, payload, points):
        self.set_payload_calls.append((collection_name, payload, points))

    def search(self, collection_name, query_vector, limit, query_filter=None,
               with_payload=True):
        self.last_search = (collection_name, query_vector, limit, query_filter)
        return self.search_result

    def count(self, collection_name, count_filter=None, exact=True):
        m = mock.Mock()
        m.count = self.count_result
        return m

    def get_collections(self):
        m = mock.Mock()
        m.collections = [mock.Mock(name=n) for n in self.collections]
        for c, n in zip(m.collections, self.collections):
            c.name = n
        return m

    def delete_collection(self, name):
        self.collections.remove(name)


_qc.QdrantClient = _FakeQdrantClient
sys.modules["qdrant_client"] = _qc
sys.modules["qdrant_client.models"] = _qc_models

# ---- stub sentence_transformers / jieba (lazy imports) ----
sys.modules.setdefault("sentence_transformers", types.ModuleType("sentence_transformers"))
_jieba = types.ModuleType("jieba")
_jieba.cut = lambda text: [t for t in text.split() if t]
sys.modules.setdefault("jieba", _jieba)

# ---- stub parser deps (imported at module level by the parsers) ----
_pypdf = types.ModuleType("pypdf")
_pypdf.PdfReader = object
sys.modules.setdefault("pypdf", _pypdf)
_docx = types.ModuleType("docx")
_docx.Document = object
sys.modules.setdefault("docx", _docx)
_openpyxl = types.ModuleType("openpyxl")
_openpyxl.load_workbook = lambda *a, **k: None
sys.modules.setdefault("openpyxl", _openpyxl)
_pptx = types.ModuleType("pptx")
_pptx.Presentation = object
sys.modules.setdefault("pptx", _pptx)

from backend.app import pathutil  # noqa: E402
from backend.app.db import store as store_mod  # noqa: E402
from backend.app.ingest import chunk_text, MAX_CHILD_CHUNKS  # noqa: E402
from backend.app.retrieval import qdrant as qdrant_mod  # noqa: E402


# ================= §3.4 path safety =================
class TestRejectBadRel(unittest.TestCase):
    def test_absolute_rejected(self):
        for bad in ("/etc/passwd", "C:\\Windows\\x", "C:/Windows/x",
                    "\\\\server\\share\\x",
                    "a:b", "a/b:c", "nul\x00x"):
            with self.subTest(rel=bad):
                self.assertRaises(ValueError, pathutil.reject_bad_rel, bad)

    def test_empty_and_normal_ok(self):
        self.assertIsNone(pathutil.reject_bad_rel(""))
        self.assertIsNone(pathutil.reject_bad_rel("sub/dir/file.txt"))
        self.assertIsNone(pathutil.reject_bad_rel("file.txt"))


class TestResolveInRoot(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "root"
        (self.root / "sub").mkdir(parents=True)
        (self.root / "sub" / "f.txt").write_text("hi")
        (self.root / "sibling.txt").write_text("sib")

    def tearDown(self):
        self.tmp.cleanup()

    def test_normal(self):
        self.assertEqual(pathutil.resolve_in_root(self.root, "sub/f.txt"),
                         (self.root / "sub" / "f.txt").resolve())

    def test_sibling_prefix_rejected(self):
        # "root2/..." must not pass by prefixing "root".
        (Path(self.tmp.name) / "root2").mkdir(exist_ok=True)
        with self.assertRaises(ValueError):
            pathutil.resolve_in_root(self.root, "../root2/x")

    def test_escape_rejected(self):
        with self.assertRaises(ValueError):
            pathutil.resolve_in_root(self.root, "../outside.txt")

    def test_root_missing_raises(self):
        with self.assertRaises(FileNotFoundError):
            pathutil.resolve_in_root(self.root / "nope", "f.txt")


class TestIterFiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "root"
        (self.root / "sub").mkdir(parents=True)
        (self.root / "a.txt").write_text("a")
        (self.root / "sub" / "b.txt").write_text("b")

    def tearDown(self):
        self.tmp.cleanup()

    def test_symlink_dir_not_descended(self):
        outside = Path(self.tmp.name) / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_text("secret")
        os.symlink(outside, self.root / "linkdir")
        kinds = {str(e.path): e.kind for e in pathutil.iter_files_no_reparse_dir(self.root)}
        self.assertEqual(kinds[str(self.root / "linkdir")], "skipped_dir")
        self.assertNotIn(str(outside / "secret.txt"), kinds)
        self.assertIn(str(self.root / "a.txt"), kinds)

    def test_symlink_file_reported(self):
        target = Path(self.tmp.name) / "t.txt"
        target.write_text("t")
        os.symlink(target, self.root / "link.txt")
        kinds = {str(e.path): e.kind for e in pathutil.iter_files_no_reparse_dir(self.root)}
        self.assertEqual(kinds[str(self.root / "link.txt")], "reparse_file")
        self.assertEqual(kinds[str(self.root / "a.txt")], "file")


class TestOpenVerifiedTOCTOU(unittest.TestCase):
    def test_flip_after_open_reads_original(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            root.mkdir()
            inside = root / "inside.txt"
            inside.write_text("INSIDE")
            outside = Path(td) / "outside.txt"
            outside.write_text("OUTSIDE")
            link = root / "link.txt"
            os.symlink(inside, link)
            f, final = pathutil.open_verified_with_path(root, "link.txt")
            try:
                # Flip the symlink AFTER the open: the handle still reads
                # the original file, and the final path is the inside file.
                os.unlink(link)
                os.symlink(outside, link)
                self.assertEqual(f.read(), b"INSIDE")
                self.assertEqual(final, inside.resolve())
            finally:
                f.close()

    def test_outside_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            root.mkdir()
            outside = Path(td) / "outside.txt"
            outside.write_text("OUT")
            os.symlink(outside, root / "link.txt")
            with self.assertRaises(ValueError):
                pathutil.open_verified(root, "link.txt")


# ================= §3.11 location mapping =================
class TestChunkLocation(unittest.TestCase):
    def test_roundtrip_all_pieces(self):
        text = "".join(chr(97 + (i % 26)) for i in range(5000))
        pieces = chunk_text(text)
        for ci, piece in enumerate(pieces):
            cs = ci * 700
            ce = min(cs + 800, len(text))
            self.assertEqual(text[cs:ce], piece)
            self.assertTrue(0 <= cs < ce <= len(text))

    def test_boundary_801(self):
        text = "x" * 801
        pieces = chunk_text(text)
        self.assertEqual(len(pieces), 2)
        self.assertEqual(pieces[0], text[0:800])
        self.assertEqual(pieces[1], text[700:801])

    def test_no_4001_cap(self):
        # S1-03: the old 4001-piece silent tail drop is gone.
        text = "a" * (5000 * 700 + 1)
        self.assertGreater(len(chunk_text(text)), 4001)

    def test_point_id_deterministic(self):
        uid = "11111111-2222-3333-4444-555555555555"
        pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{uid}:3"))
        self.assertEqual(pid, str(uuid.uuid5(uuid.NAMESPACE_URL, f"{uid}:3")))
        self.assertNotEqual(pid, str(uuid.uuid5(uuid.NAMESPACE_URL, f"{uid}:4")))

    def test_child_cap_constant(self):
        self.assertEqual(MAX_CHILD_CHUNKS, 20000)


# ================= §3.6 connections =================
class TestStoreConnect(unittest.TestCase):
    def _make_store(self):
        s = object.__new__(store_mod.Store)
        s._pool = mock.Mock()
        s._pool_lock = mock.Mock()
        return s

    def test_exception_closes_connection(self):
        s = self._make_store()
        bad = mock.Mock()
        s._pool.get.side_effect = [bad]
        # connect() calls _acquire then runs the body; make the body raise.
        with mock.patch.object(store_mod.Store, "_acquire", return_value=bad), \
             mock.patch.object(store_mod.Store, "_release") as rel:
            with self.assertRaises(RuntimeError):
                with s.connect():
                    raise RuntimeError("boom")
            bad.close.assert_called_once()
            rel.assert_not_called()

    def test_success_returns_to_pool(self):
        s = self._make_store()
        conn = mock.Mock()
        with mock.patch.object(store_mod.Store, "_acquire", return_value=conn), \
             mock.patch.object(store_mod.Store, "_release") as rel:
            with s.connect() as c:
                self.assertIs(c, conn)
            rel.assert_called_once_with(conn)
            conn.close.assert_not_called()


# ================= §3.10 publish / attempt SQL =================
class TestStoreSQL(unittest.TestCase):
    def test_publish_is_one_transaction(self):
        src = Path(store_mod.__file__).read_text(encoding="utf-8")
        self.assertIn("def publish_version", src)
        # publish touches current_version_id + status in one transaction().
        seg = src[src.index("def publish_version"):src.index("def touch_document_meta")]
        self.assertIn("self.transaction()", seg)
        self.assertIn("current_version_id=%s", seg)
        self.assertIn("UPDATE document_versions SET status=%s", seg)

    def test_compensate_guards_published(self):
        src = Path(store_mod.__file__).read_text(encoding="utf-8")
        seg = src[src.index("def compensate_attempt"):src.index("def delete_document")]
        self.assertIn("IS DISTINCT FROM", seg)
        self.assertIn("document_version_id IS DISTINCT FROM %s", seg)

    def test_upsert_document_never_flips_current(self):
        src = Path(store_mod.__file__).read_text(encoding="utf-8")
        seg = src[src.index("def upsert_document"):src.index("def set_document_status")]
        self.assertNotIn("current_version_id=%s", seg)
        self.assertNotIn("SET current_version_id", seg)
        self.assertIn("S1-17: upsert_document NO LONGER flips current_version_id", seg)

    def test_clear_document_units_deleted(self):
        src = Path(store_mod.__file__).read_text(encoding="utf-8")
        self.assertNotIn("def clear_document_units", src)
        self.assertIn("def delete_version_data", src)

    def test_get_active_version_raises_without_fallback(self):
        s = object.__new__(store_mod.Store)
        cur = mock.Mock()
        cur.fetchone.return_value = None
        conn = mock.MagicMock()
        conn.__enter__.return_value = conn
        conn.cursor.return_value.__enter__.return_value = cur
        with mock.patch.object(store_mod.Store, "connect",
                               return_value=conn):
            with self.assertRaises(RuntimeError):
                s.get_active_index_version()


# ================= §3.12 S1-07 payload indexes =================
class TestVectorIndexEnsure(unittest.TestCase):
    def test_only_missing_indexes_created(self):
        _FakeQdrantClient.instances.clear()
        client = _FakeQdrantClient()
        client.collections = ["pki_chunks_bge_m3_v2"]
        client.payload_schema = {"document_id": "keyword", "sensitivity": "keyword"}
        with mock.patch.object(qdrant_mod, "QdrantClient", return_value=client):
            vi = qdrant_mod.VectorIndex(index_version="v2")
        created = {f for (_, f) in client.created_indexes}
        self.assertNotIn("document_id", created)
        self.assertNotIn("sensitivity", created)
        for f in ("unit_type", "extension", "index_version", "attempt_id", "chunk_role"):
            self.assertIn(f, created)

    def test_five_instantiations_no_recreate_when_complete(self):
        _FakeQdrantClient.instances.clear()
        client = _FakeQdrantClient()
        client.collections = ["pki_chunks_bge_m3_v2"]
        client.payload_schema = {f: "keyword" for f in qdrant_mod.PAYLOAD_INDEX_FIELDS}
        with mock.patch.object(qdrant_mod, "QdrantClient", return_value=client):
            for _ in range(5):
                qdrant_mod.VectorIndex(index_version="v2")
        self.assertEqual(client.created_indexes, [])

    def test_requires_index_version(self):
        with self.assertRaises(ValueError):
            qdrant_mod.VectorIndex(index_version="")
        with self.assertRaises(TypeError):
            qdrant_mod.VectorIndex()

    def test_delete_unscoped_raises(self):
        client = _FakeQdrantClient()
        client.collections = ["pki_chunks_bge_m3_v2"]
        with mock.patch.object(qdrant_mod, "QdrantClient", return_value=client):
            vi = qdrant_mod.VectorIndex(index_version="v2")
        with self.assertRaises(ValueError):
            vi.delete_by_filter("doc-1")
        vi.delete_by_filter("doc-1", attempt_id="a-1")
        self.assertEqual(len(client.deleted), 1)

    def test_search_filters_child_role(self):
        client = _FakeQdrantClient()
        client.collections = ["pki_chunks_bge_m3_v2"]
        with mock.patch.object(qdrant_mod, "QdrantClient", return_value=client):
            vi = qdrant_mod.VectorIndex(index_version="v2")
        vi.search([0.1] * 4, top_k=5, sensitivity="L2")
        _, _, _, flt = client.last_search
        keys = [c.key for c in flt.must]
        self.assertIn("chunk_role", keys)
        role_cond = [c for c in flt.must if c.key == "chunk_role"][0]
        self.assertEqual(role_cond.match.value, "child")
        sens_cond = [c for c in flt.must if c.key == "sensitivity"][0]
        self.assertEqual(sens_cond.match.value, "L2")

    def test_collection_name(self):
        self.assertEqual(qdrant_mod.collection_name("v2"), "pki_chunks_bge_m3_v2")
        self.assertEqual(qdrant_mod.collection_name("v1"), "pki_chunks_bge_m3_v1")


# ================= §3.13 single version read =================
class TestRetrieverVersion(unittest.TestCase):
    def _load_hybrid(self):
        import backend.app.retrieval.hybrid as hybrid
        fake_store = mock.Mock()
        fake_embedder = mock.Mock()
        fake_reranker = mock.Mock()
        fake_reranker.enabled = False
        fake_vi = mock.Mock()
        # Patch the module attributes directly (they stay patched for the
        # test; restore afterwards via addCleanup).
        orig = {n: getattr(hybrid, n) for n in
                ("Store", "Embedder", "Reranker", "VectorIndex")}
        self.addCleanup(lambda: [setattr(hybrid, n, v) for n, v in orig.items()])
        hybrid.Store = lambda: fake_store
        hybrid.VectorIndex = lambda **kw: fake_vi
        hybrid.Embedder = mock.Mock()
        hybrid.Embedder.instance.return_value = fake_embedder
        hybrid.Reranker = mock.Mock()
        hybrid.Reranker.instance.return_value = fake_reranker
        return hybrid, fake_store, fake_vi

    def test_requires_index_version(self):
        hybrid, _, _ = self._load_hybrid()
        with self.assertRaises(ValueError):
            hybrid.Retriever("")
        with self.assertRaises(TypeError):
            hybrid.Retriever()

    def test_bm25_sql_has_version_filters(self):
        hybrid, fake_store, _ = self._load_hybrid()
        r = hybrid.Retriever("v2")
        r.store = fake_store
        cur = mock.Mock()
        cur.fetchall.return_value = []
        conn = mock.MagicMock()
        conn.__enter__.return_value = conn
        conn.cursor.return_value.__enter__.return_value = cur
        fake_store.connect.return_value = conn
        r._bm25("test query", top_k=5)
        sql = cur.execute.call_args[0][0]
        self.assertIn("cu.index_version = %s", sql)
        self.assertIn("cu.document_version_id = d.current_version_id", sql)
        params = cur.execute.call_args[0][1]
        self.assertIn("v2", params)

    def test_fill_texts_drops_mismatches(self):
        hybrid, fake_store, _ = self._load_hybrid()
        r = hybrid.Retriever("v2")
        r.store = fake_store
        cur = mock.Mock()
        base_row = {"file_name": "f.txt", "relative_path": "f.txt",
                    "extension": ".txt", "unit_type": "paragraph", "section": None,
                    "page_no": None, "slide_no": None, "sheet_name": None,
                    "cell_range": None, "sensitivity": "L2"}
        cur.fetchall.return_value = [
            dict(base_row, id="u1", text_content="good", index_version="v2",
                 document_version_id="ver-1", current_version_id="ver-1"),
            dict(base_row, id="u2", text_content="wrong version", index_version="v1",
                 document_version_id="ver-1", current_version_id="ver-1"),
            dict(base_row, id="u3", text_content="stale content", index_version="v2",
                 document_version_id="ver-0", current_version_id="ver-1"),
        ]
        conn = mock.MagicMock()
        conn.__enter__.return_value = conn
        conn.cursor.return_value.__enter__.return_value = cur
        fake_store.connect.return_value = conn
        hits = [{"id": "u1", "payload": {}}, {"id": "u2", "payload": {}},
                {"id": "u3", "payload": {}}]
        out = r._fill_texts(hits)
        self.assertEqual([h["id"] for h in out], ["u1"])
        self.assertEqual(out[0]["text"], "good")


# ================= §3.3 scan hash verdict =================
class TestScanArchive(unittest.TestCase):
    def _make_ingestor(self, docs, tmp_root):
        import backend.app.ingest as ingest_mod
        ing = ingest_mod.Ingestor.__new__(ingest_mod.Ingestor)
        ing.store = mock.Mock()
        ing.store.list_documents.return_value = docs
        ing.default_sensitivity = "L2"
        ing.data_dirs = {"parsed": str(Path(tmp_root) / "parsed")}
        ing.runtime_dirs = {}
        return ing, ingest_mod

    def test_same_size_changed_is_changed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            root.mkdir()
            f = root / "doc.txt"
            f.write_text("AAAA")  # 4 bytes
            doc = {"id": "d1", "source_root": "LOCAL_D", "relative_path": "doc.txt",
                   "sha256": hashlib.sha256(b"BBBB").hexdigest(), "status": "indexed",
                   "sensitivity": "L2"}
            ing, mod = self._make_ingestor([doc], td)
            with mock.patch.object(mod, "get_source_roots", return_value=[
                    {"name": "LOCAL_D", "path": str(root), "available": True,
                     "is_network_share": False}]):
                res = ing.scan_archive()
            item = [i for i in res["items"] if i["path"] == "doc.txt"][0]
            self.assertEqual(item["status"], "changed")
            self.assertEqual(item["sha256"], hashlib.sha256(b"AAAA").hexdigest())

    def test_identical_content_is_indexed_not_changed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            root.mkdir()
            f = root / "doc.txt"
            f.write_text("AAAA")
            digest = hashlib.sha256(b"AAAA").hexdigest()
            doc = {"id": "d1", "source_root": "LOCAL_D", "relative_path": "doc.txt",
                   "sha256": digest, "status": "indexed", "sensitivity": "L2"}
            ing, mod = self._make_ingestor([doc], td)
            # Change mtime only (content identical) -> still indexed.
            os.utime(f, (1700000000, 1700000000))
            with mock.patch.object(mod, "get_source_roots", return_value=[
                    {"name": "LOCAL_D", "path": str(root), "available": True,
                     "is_network_share": False}]):
                res = ing.scan_archive()
            item = [i for i in res["items"] if i["path"] == "doc.txt"][0]
            self.assertEqual(item["status"], "indexed")
            ing.store.touch_document_meta.assert_called_once()

    def test_missing_reported_not_enqueued(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            root.mkdir()
            doc = {"id": "d1", "source_root": "LOCAL_D", "relative_path": "gone.txt",
                   "sha256": "x", "status": "indexed", "sensitivity": "L2"}
            ing, mod = self._make_ingestor([doc], td)
            with mock.patch.object(mod, "get_source_roots", return_value=[
                    {"name": "LOCAL_D", "path": str(root), "available": True,
                     "is_network_share": False}]):
                res = ing.scan_archive()
            item = [i for i in res["items"] if i["path"] == "gone.txt"][0]
            self.assertEqual(item["status"], "missing")

    def test_hash_failure_marks_scan_failed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            root.mkdir()
            (root / "doc.txt").write_text("AAAA")
            (root / "bad.txt").write_text("BBBB")
            ing, mod = self._make_ingestor([], td)
            orig = mod.sha256_file

            def flaky(p):
                if p.name == "bad.txt":
                    raise OSError("cannot read")
                return orig(p)

            with mock.patch.object(mod, "get_source_roots", return_value=[
                    {"name": "LOCAL_D", "path": str(root), "available": True,
                     "is_network_share": False}]), \
                 mock.patch.object(mod, "sha256_file", side_effect=flaky):
                res = ing.scan_archive()
            self.assertTrue(res.get("scan_failed"))
            self.assertEqual(len(res["hash_errors"]), 1)
            # The good file is still reported.
            self.assertTrue(any(i["path"] == "doc.txt" for i in res["items"]))


# ================= §3.16 build integrity =================
class TestBuildIntegrity(unittest.TestCase):
    def _load_build(self):
        import backend.app.build_index as bi
        return bi

    def test_ok_when_complete(self):
        bi = self._load_build()
        store = mock.Mock()
        store.index_coverage.return_value = [
            {"document_id": "d1", "current_version_id": "v-1",
             "units_at_current": 3, "units_at_other": 0, "chunks_at_current": 5},
        ]
        index = mock.Mock()
        index.count.return_value = 5
        rep = bi.check_integrity(store, index, "v2")
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["missing"], [])
        self.assertEqual(rep["stale"], [])
        self.assertEqual(rep["count_mismatch"], [])

    def test_missing_stale_mismatch_listed(self):
        bi = self._load_build()
        store = mock.Mock()
        store.index_coverage.return_value = [
            {"document_id": "d1", "current_version_id": "v-1",
             "units_at_current": 0, "units_at_other": 0, "chunks_at_current": 0},
            {"document_id": "d2", "current_version_id": "v-2",
             "units_at_current": 2, "units_at_other": 1, "chunks_at_current": 4},
            {"document_id": "d3", "current_version_id": "v-3",
             "units_at_current": 2, "units_at_other": 0, "chunks_at_current": 4},
        ]
        index = mock.Mock()
        index.count.side_effect = lambda document_id, version_id: {"d1": 0, "d2": 4, "d3": 3}[document_id]
        rep = bi.check_integrity(store, index, "v2")
        self.assertFalse(rep["ok"])
        self.assertEqual([m["document_id"] for m in rep["missing"]], ["d1"])
        self.assertEqual([s["document_id"] for s in rep["stale"]], ["d2"])
        self.assertEqual([c["document_id"] for c in rep["count_mismatch"]], ["d3"])

    def test_build_one_writes_v2_only(self):
        bi = self._load_build()
        with tempfile.TemporaryDirectory() as td:
            parsed_dir = Path(td) / "parsed"
            (parsed_dir / "json").mkdir(parents=True)
            doc_id = "11111111-2222-3333-4444-555555555555"
            version_id = "22222222-3333-4444-5555-666666666666"
            canonical = {
                "document_id": doc_id, "version_id": version_id, "title": "t",
                "content": [
                    {"unit_type": "paragraph", "ordinal": 0, "title": None,
                     "text_content": "hello world " * 100, "page_no": None,
                     "slide_no": None, "sheet_name": None, "section": None,
                     "cell_range": None, "parent_ordinal": None, "metadata": {}},
                ],
                "tables": [], "emails": [],
            }
            (parsed_dir / "json" / f"{doc_id}_v1.json").write_text(
                json.dumps(canonical), encoding="utf-8")
            store = mock.Mock()
            store.get_version.return_value = {"version_no": 1}
            store.insert_unit.side_effect = lambda *a, **k: str(uuid.uuid4())
            store.insert_chunk.return_value = "chunk-id"
            embedder = mock.Mock()
            embedder.encode.side_effect = lambda texts: [[0.1] * 4 for _ in texts]
            index = mock.Mock()
            index.count.return_value = 2  # 1300 chars -> 2 chunks (800/100)
            doc = {"id": doc_id, "current_version_id": version_id,
                   "file_name": "t.txt", "relative_path": "t.txt",
                   "extension": ".txt", "sensitivity": "L2"}
            with mock.patch.object(bi, "get_runtime_dirs",
                                   return_value={"json": parsed_dir / "json",
                                                 "tables": parsed_dir / "tables"}):
                res = bi._build_one(store, index, embedder, doc, "v2", "b-1")
            self.assertEqual(res["chunks"], 2)
            self.assertEqual(res["points"], 2)
            # Every unit/chunk write carries index_version v2, attempt None.
            for call in store.insert_unit.call_args_list:
                self.assertEqual(call.kwargs["index_version"], "v2")
                self.assertIsNone(call.kwargs["attempt_id"])
            for call in store.insert_chunk.call_args_list:
                self.assertEqual(call.kwargs["index_version"], "v2")
            # Points carry the v2 payload markers.
            payloads = [p.payload for p in index.upsert.call_args[0][0]]
            self.assertTrue(all(p["index_version"] == "v2" for p in payloads))
            self.assertTrue(all(p["chunk_role"] == "child" for p in payloads))
            self.assertTrue(all(p["attempt_id"] is None for p in payloads))


if __name__ == "__main__":
    unittest.main(verbosity=2)
