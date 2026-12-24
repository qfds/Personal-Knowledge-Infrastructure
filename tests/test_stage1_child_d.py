"""VM tests for KnowBase stage 1 — child D items (S1-05/S1-08/S1-12/S1-13/S1-20/S1-21 + admin build).

Stdlib only. Stubs fastapi / qdrant_client / the parent-owned app modules via
sys.modules, loads the REAL backend/app/config.py and backend/app/pathutil.py,
and drives the REAL backend/app/main.py endpoint functions, auth middleware
and SSE generator with fake collaborators. No network, no dell, no real server.

Run:  python3 tests/test_stage1_child_d.py
"""
from __future__ import annotations
import asyncio
import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- stubs
class HTTPException(Exception):
    def __init__(self, status_code, detail=None):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def Query(default=None, **kw):
    return default


class _FastAPI:
    def __init__(self, *a, **k):
        self.middlewares = []

    def _route(self, *a, **k):
        def wrap(f):
            return f
        return wrap

    get = _route
    post = _route
    patch = _route
    delete = _route

    def add_middleware(self, cls, *a, **k):
        self.middlewares.append((cls, a, k))


class _CORSMiddleware:
    pass


class _FileResponse:
    def __init__(self, path, media_type=None):
        self.path = path
        self.media_type = media_type


class _StreamingResponse:
    def __init__(self, content, media_type=None):
        self.body_iterator = content
        self.media_type = media_type


class _BaseModel:
    def __init__(self, **kwargs):
        cls = type(self)
        for name, value in vars(cls).items():
            if name.startswith("_") or callable(value):
                continue
            setattr(self, name, value)
        for k, v in kwargs.items():
            setattr(self, k, v)


def _mod(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


_mod("fastapi", FastAPI=_FastAPI, HTTPException=HTTPException, Query=Query)
_mod("fastapi.middleware")
_mod("fastapi.middleware.cors", CORSMiddleware=_CORSMiddleware)
_mod("fastapi.responses", FileResponse=_FileResponse, StreamingResponse=_StreamingResponse)
_mod("pydantic", BaseModel=_BaseModel)
_mod("qdrant_client", QdrantClient=type("QdrantClient", (), {}))

# namespace packages for the real tree
for pkg, path in (("backend", ROOT / "backend"), ("backend.app", ROOT / "backend" / "app"),
                  ("backend.app.db", ROOT / "backend" / "app" / "db"),
                  ("backend.app.parsers", ROOT / "backend" / "app" / "parsers"),
                  ("backend.app.retrieval", ROOT / "backend" / "app" / "retrieval")):
    m = types.ModuleType(pkg)
    m.__path__ = [str(path)]
    sys.modules[pkg] = m


def _load_real(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


config = _load_real("backend.app.config", "backend/app/config.py")
pathutil = _load_real("backend.app.pathutil", "backend/app/pathutil.py")

# ---------------------------------------------------------------- fakes
class FakeCursor:
    def __init__(self, store):
        self.store = store
        self._sql = ""
        self._params = None

    def execute(self, sql, params=None):
        self.store.executed.append((sql, params))
        self._sql, self._params = sql, params

    def fetchone(self):
        st = self.store
        if "FROM index_generations" in self._sql:
            if self._params and self._params[0] in st.known_versions:
                return {"1": 1}
            return None
        if "FROM index_builds" in self._sql:
            return st.build_row
        if "SELECT count(*) AS n FROM documents" in self._sql:
            return {"n": 7}
        return None

    def fetchall(self):
        if "FROM index_build_items" in self._sql:
            return list(self.store.build_items)
        return []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeConn:
    def __init__(self, store):
        self.store = store

    def cursor(self):
        return FakeCursor(self.store)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeStore:
    def __init__(self):
        self.version_calls = 0
        self.version_values = ["v1"]
        self.version_error = None
        self.known_versions = {"v1", "v2"}
        self.executed = []
        self.build_row = None
        self.build_items = []
        self.update_sens_calls = []
        self.update_sens_result = True
        self.enqueue_calls = []
        self.connect_error = None
        self.saved_chats = []

    def get_active_index_version(self):
        self.version_calls += 1
        if self.version_error is not None:
            raise RuntimeError(self.version_error)
        if len(self.version_values) > 1:
            return self.version_values.pop(0)
        return self.version_values[0]

    def connect(self):
        if self.connect_error is not None:
            raise RuntimeError(self.connect_error)
        return FakeConn(self)

    def update_document_sensitivity(self, doc_id, lvl):
        self.update_sens_calls.append((doc_id, lvl))
        return self.update_sens_result

    def enqueue_job(self, **kw):
        self.enqueue_calls.append(kw)
        return "job-1"

    def save_chat(self, *a, **k):
        self.saved_chats.append((a, k))

    # unused-by-these-tests store surface (kept so endpoints don't AttributeError)
    def get_document(self, doc_id):
        return None

    def delete_document(self, doc_id):
        return True

    def list_documents_paginated(self, **kw):
        return {"items": [], "total": 0, "page": 1, "page_size": 50, "summary": {}}

    def get_citation(self, unit_id):
        return None

    def list_jobs(self, limit=80):
        return {"jobs": [], "counts": {}}

    def retry_job(self, job_id):
        return False

    def list_chats(self, limit=100, q=""):
        return []

    def get_chat(self, chat_id):
        return None

    def delete_chat(self, chat_id):
        pass

    def clear_chats(self):
        pass


class FakeVectorIndex:
    instances = []

    def __init__(self, index_version):
        self.index_version = index_version
        FakeVectorIndex.instances.append(self)
        self.sens_calls = []
        self.delete_everywhere_calls = []

    def set_document_sensitivity(self, document_id, level):
        self.sens_calls.append((document_id, level))

    def delete_document_everywhere(self, document_id):
        self.delete_everywhere_calls.append(document_id)


class FakeRetriever:
    instances = []

    def __init__(self, index_version):
        self.index_version = index_version
        FakeRetriever.instances.append(self)
        self.last_trace = {"index_version": index_version, "dense_count": 1,
                           "bm25_count": 2, "table_count": 0, "final_count": 3,
                           "plan": {"task_type": "normal_knowledge_qa"}}

    def search(self, question, **kw):
        return [{"id": "u1", "text": "hit text",
                 "payload": {"file_name": "f.pdf"}, "rerank_score": 0.9}]


class FakeLLM:
    def __init__(self, events):
        self.events = events
        self.last_truncated = False

    def stream_events(self, question, results):
        yield from self.events

    def chat(self, question, results):
        return "mock answer"


class FakeQdrantClient:
    collections = {"pki_chunks_bge_m3_v1": 463}

    def __init__(self, url=None):
        self.url = url

    def collection_exists(self, name):
        return name in FakeQdrantClient.collections

    def count(self, collection_name, exact=True):
        class R:
            pass
        r = R()
        r.count = FakeQdrantClient.collections.get(collection_name, 0)
        return r


class FakeIngestor:
    def __init__(self):
        self.ingest_calls = []

    def scan_archive(self, source_root_name=None):
        return {"archive_available": True, "items": []}

    def ingest_file(self, path, relative_path=None, source_root=None, sensitivity=None, force=False, **kw):
        self.ingest_calls.append((str(path), relative_path))
        return {"status": "indexed", "document_id": "d1"}


class _Embedder:
    @classmethod
    def instance(cls):
        class I:
            ready = True
        return I()


class _Reranker(_Embedder):
    pass


class _Worker:
    running = True

    def start(self):
        pass

    def stop(self):
        pass


_mod("backend.app.db.store", Store=FakeStore)
_mod("backend.app.ingest", Ingestor=FakeIngestor)
_mod("backend.app.llm",
     apply_security_gate=lambda hits, cfg, security_mode="standard": (hits, {"blocked_count": 0}),
     get_llm=lambda: (FakeLLM([]), {"name": "mock-model"}),
     is_local_endpoint=lambda c: False,
     mask_providers=lambda p: p,
     save_llm_config=lambda *a, **k: {},
     save_security_config=lambda *a, **k: {})
_mod("backend.app.parsers.router", is_supported=lambda s: s in {".pdf", ".txt", ".docx"})
_mod("backend.app.retrieval.embedder", Embedder=_Embedder, Reranker=_Reranker)
_mod("backend.app.retrieval.hybrid",
     Retriever=FakeRetriever,
     classify_query=lambda q: {"task_type": "normal_knowledge_qa", "has_table_signal": False})
_mod("backend.app.retrieval.qdrant", VectorIndex=FakeVectorIndex)
_mod("backend.app.worker", get_worker=lambda: _Worker())

main = _load_real("backend.app.main", "backend/app/main.py")

# shared fake state; (re)installed per test by reset()
STORE = FakeStore()
INGESTOR = FakeIngestor()
LLM = FakeLLM([])
ROOTS = [{"name": "LOCAL_D", "path": "/nonexistent", "available": False}]


def reset():
    global STORE, INGESTOR, LLM
    STORE = FakeStore()
    INGESTOR = FakeIngestor()
    LLM = FakeLLM([])
    FakeVectorIndex.instances.clear()
    FakeRetriever.instances.clear()
    FakeQdrantClient.collections = {"pki_chunks_bge_m3_v1": 463}
    main._store = lambda: STORE
    main.Ingestor = lambda: INGESTOR
    main.Retriever = FakeRetriever
    main.VectorIndex = FakeVectorIndex
    main.QdrantClient = FakeQdrantClient
    main.get_llm = lambda: (LLM, {"name": "mock-model"})
    main.apply_security_gate = lambda hits, cfg, security_mode="standard": (hits, {"blocked_count": 0})
    main.classify_query = lambda q: {"task_type": "normal_knowledge_qa", "has_table_signal": False}
    main.get_source_roots = lambda: ROOTS
    main._build_reports.clear()


# ---------------------------------------------------------------- helpers
def expect_http(fn, status):
    try:
        fn()
    except HTTPException as e:
        assert e.status_code == status, f"expected HTTP {status}, got {e.status_code} ({e.detail})"
        return e
    raise AssertionError(f"expected HTTPException {status}, no exception raised")


def sse_events(resp):
    raw = "".join(resp.body_iterator)
    out = []
    for part in raw.split("\n\n"):
        for line in part.split("\n"):
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
    return out


def run_middleware(path, method="POST", origin=None, auth=None, token="tok-1", origins=None):
    main.get_allowed_origins = lambda: (origins if origins is not None
                                        else ["http://127.0.0.1:8080", "http://localhost:8080"])
    main.get_api_token = lambda: token
    headers = []
    if origin is not None:
        headers.append((b"origin", origin.encode("latin-1")))
    if auth is not None:
        headers.append((b"authorization", auth.encode("latin-1")))
    scope = {"type": "http", "path": path, "method": method, "headers": headers}
    sent, called = [], []

    async def downstream(s, r, send):
        called.append(True)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(msg):
        sent.append(msg)

    asyncio.run(main._AuthMiddleware(downstream)(scope, receive, send))
    status = sent[0]["status"] if sent else None
    return status, bool(called)


# ---------------------------------------------------------------- tests
def test_config_token_and_origins():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "deploy").mkdir()
        (td / "deploy" / ".env").write_text(
            "# comment\nOTHER=1\nKB_API_TOKEN=test-token-123\n", encoding="utf-8")
        old = config.KNOWBASE_DIR
        config.KNOWBASE_DIR = td
        try:
            assert config.get_api_token() == "test-token-123", "token parse failed"
            (td / "deploy" / ".env").write_text("KB_API_TOKEN=\n", encoding="utf-8")
            assert config.get_api_token() is None, "empty token must be None (not configured)"
            (td / "deploy" / ".env").unlink()
            assert config.get_api_token() is None, "missing .env must be None"
            # origins: real project.yaml in the copy
            assert config.get_allowed_origins() == [
                "http://127.0.0.1:8080", "http://localhost:8080",
                "http://127.0.0.1:8080"], f"origins wrong: {config.get_allowed_origins()}"
            # origins fallback when api section missing
            proj = td / "project.yaml"
            proj.write_text("project:\n  name: KnowBase\n", encoding="utf-8")
            old_pc = config.PROJECT_CONFIG_PATH
            config.PROJECT_CONFIG_PATH = proj
            try:
                assert config.get_allowed_origins() == ["http://127.0.0.1:8080", "http://localhost:8080"]
            finally:
                config.PROJECT_CONFIG_PATH = old_pc
        finally:
            config.KNOWBASE_DIR = old


def test_auth_decision_matrix():
    A = ["http://127.0.0.1:8080", "http://localhost:8080"]
    d = main.decide_auth
    assert d("https://evil.example", "Bearer tok-1", "/api/v1/search", "POST", A, "tok-1") == (403, "Origin 不在白名单")
    assert d("https://evil.example", "Bearer tok-1", "/api/v1/health", "GET", A, "tok-1")[0] == 403
    assert d("http://127.0.0.1:8080", "Bearer tok-1", "/api/v1/search", "POST", A, "tok-1") == (None, None)
    assert d("http://127.0.0.1:8080", None, "/api/v1/search", "POST", A, "tok-1") == (401, "未授权")
    assert d("http://127.0.0.1:8080", "Bearer wrong", "/api/v1/search", "POST", A, "tok-1") == (401, "未授权")
    assert d("http://127.0.0.1:8080", "Bearer wrong", "/api/v1/search", "POST", A, "tok-1") == \
        d("http://127.0.0.1:8080", None, "/api/v1/search", "POST", A, "tok-1"), "missing/wrong token must be identical"
    assert d(None, "Bearer tok-1", "/api/v1/search", "POST", A, "tok-1") == (None, None)
    assert d(None, None, "/api/v1/search", "POST", A, "tok-1") == (401, "未授权")
    assert d(None, None, "/api/v1/health", "GET", A, "tok-1") == (None, None)
    assert d("http://127.0.0.1:8080", None, "/api/v1/health", "GET", A, "tok-1") == (None, None)
    assert d("http://127.0.0.1:8080", None, "/api/v1/search", "POST", A, None) == (503, "KB_API_TOKEN 未配置")
    assert d("http://127.0.0.1:8080", None, "/api/v1/health", "GET", A, None) == (None, None)
    assert d("http://127.0.0.1:8080", None, "/api/v1/search", "OPTIONS", A, "tok-1") == (None, None)
    assert d("https://evil.example", None, "/api/v1/search", "OPTIONS", A, "tok-1") == (403, "Origin 不在白名单")


def test_auth_middleware_live():
    st, called = run_middleware("/api/v1/search", origin="https://evil.example", auth="Bearer tok-1")
    assert (st, called) == (403, False), f"evil origin must 403 before token: {st} {called}"
    st, called = run_middleware("/api/v1/search", origin="http://127.0.0.1:8080", auth=None)
    assert (st, called) == (401, False)
    st, called = run_middleware("/api/v1/search", origin="http://127.0.0.1:8080", auth="Bearer wrong")
    assert (st, called) == (401, False)
    st, called = run_middleware("/api/v1/search", origin="http://127.0.0.1:8080", auth="Bearer tok-1")
    assert (st, called) == (200, True)
    st, called = run_middleware("/api/v1/health", origin=None, auth=None)
    assert (st, called) == (200, True), "health is token-exempt"
    st, called = run_middleware("/api/v1/health", origin="https://evil.example", auth=None)
    assert (st, called) == (403, False), "health still enforces Origin"
    st, called = run_middleware("/api/v1/search", origin="http://127.0.0.1:8080", auth=None, token=None)
    assert (st, called) == (503, False), "no token configured -> 503"
    st, called = run_middleware("/api/v1/search", method="OPTIONS", origin="http://127.0.0.1:8080", auth=None)
    assert (st, called) == (200, True), "whitelisted preflight passes to CORS"
    st, called = run_middleware("/api/v1/search", method="OPTIONS", origin="https://evil.example", auth=None)
    assert (st, called) == (403, False)
    st, called = run_middleware("/", origin="https://evil.example", auth=None)
    assert (st, called) == (200, True), "non-API paths bypass auth"


def test_cors_registration():
    mw = main.app.middlewares
    assert len(mw) == 2, f"expected 2 middlewares, got {len(mw)}"
    cors_cls, cors_args, cors_kw = mw[0]
    assert cors_cls is _CORSMiddleware
    assert cors_kw["allow_origins"] == ["http://127.0.0.1:8080", "http://localhost:8080",
                                        "http://127.0.0.1:8080"], cors_kw["allow_origins"]
    assert cors_kw["allow_methods"] == ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
    assert cors_kw["allow_headers"] == ["Authorization", "Content-Type"]
    assert mw[1][0] is main._AuthMiddleware


def test_path_rejections():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "KB"
        sib = Path(td) / "KB2"
        (root / "sub").mkdir(parents=True)
        sib.mkdir()
        (root / "sub" / "good.pdf").write_bytes(b"x")
        (sib / "evil.pdf").write_bytes(b"y")
        global ROOTS
        ROOTS = [{"name": "LOCAL_D", "path": str(root), "available": True}]
        main.get_source_roots = lambda: ROOTS
        for bad in ["../evil.pdf", "../KB2/evil.pdf", "C:\\Windows\\x.pdf",
                    "C:/Windows/x.pdf", "a.txt:stream", "a.txt\x00b",
                    "\\\\server\\share\\x.pdf", "/etc/passwd"]:
            e = expect_http(lambda b=bad: main.browse(path=b), 400)
            assert "越界" in str(e.detail), f"{bad!r} -> {e.detail}"
        # sibling-prefix escape via add_document too
        e = expect_http(lambda: main.add_document(
            main.AddDocRequest(relative_path="../KB2/evil.pdf", async_mode=False)), 400)
        # in-root browse works
        out = main.browse(path="sub")
        assert [f["name"] for f in out["files"]] == ["good.pdf"], out
        # ingest batch: explicit error entries, never silent skip
        out = main.ingest(main.IngestRequest(
            relative_paths=["sub/good.pdf", "../KB2/evil.pdf", "C:\\evil.pdf", "missing.pdf"],
            async_mode=False, force=False))
        assert out["ingested"] == 1, out
        by_file = {r["file"]: r for r in out["results"]}
        assert len(out["results"]) == 4, out
        assert "error" in by_file["../KB2/evil.pdf"] and "error" in by_file["C:/evil.pdf"]
        assert "error" in by_file["missing.pdf"] and "文件不存在" in by_file["missing.pdf"]["error"]
        assert by_file["sub/good.pdf"]["status"] == "indexed"
        assert len(INGESTOR.ingest_calls) == 1, INGESTOR.ingest_calls


def test_health():
    reset()
    out = main.health()
    assert out["active_index_version"] == "v1", out
    assert out["qdrant_collection"] == "pki_chunks_bge_m3_v1", out
    assert out["qdrant"] is True and out["qdrant_count"] == 463, out
    assert len(FakeVectorIndex.instances) == 0, "health must never instantiate VectorIndex"
    # collection missing -> false/error, NOT 500
    FakeQdrantClient.collections = {}
    out = main.health()
    assert out["qdrant"] is False and "不存在" in out["qdrant_error"], out
    assert len(FakeVectorIndex.instances) == 0
    # PG unreachable -> version unknown + db error, no guessing
    FakeQdrantClient.collections = {"pki_chunks_bge_m3_v1": 463}
    STORE.connect_error = "connection refused"
    out = main.health()
    assert out["postgres"] is False and out["active_index_version"] == "unknown", out
    assert "postgres_error" in out and "version_error" in out, out
    assert out["qdrant"] is False and "PG" in out["qdrant_error"], out


def test_patch_sensitivity():
    reset()
    out = main.update_document("doc-1", main.SensitivityRequest(sensitivity="l2"))
    assert out == {"ok": True, "document_id": "doc-1", "sensitivity": "L2"}, out
    assert STORE.update_sens_calls == [("doc-1", "L2")]
    assert len(FakeVectorIndex.instances) == 1
    vi = FakeVectorIndex.instances[0]
    assert vi.index_version == "v1", "PATCH must use the versioned VectorIndex"
    assert vi.sens_calls == [("doc-1", "L2")], "cross-collection update must be called"
    e = expect_http(lambda: main.update_document("doc-1", main.SensitivityRequest(sensitivity="L9")), 400)
    assert "L1 / L2 / L3" in str(e.detail)
    # bulk still validates + uses versioned VectorIndex
    out = main.bulk_sensitivity(main.BulkSensitivityRequest(document_ids=["doc-1"], sensitivity="l3"))
    assert out["sensitivity"] == "L3" and out["updated"] == 1


def test_single_version_read():
    reset()
    STORE.version_values = ["v1", "v2"]  # pointer flips mid-query
    out = main.search(main.SearchRequest(question="q?"))
    assert out["index_version"] == "v1", out
    assert out["trace"]["index_version"] == "v1", out
    assert STORE.version_calls == 1, f"pointer must be read exactly once, got {STORE.version_calls}"
    assert FakeRetriever.instances[-1].index_version == "v1"
    # PG unreachable -> 503, exact message, no results
    reset()
    STORE.version_error = "connection refused"
    e = expect_http(lambda: main.search(main.SearchRequest(question="q?")), 503)
    assert "无法读取活动索引版本，查询已拒绝，未使用任何回退索引" in str(e.detail), e.detail
    # test override: validated against index_generations, pointer NOT read
    reset()
    out = main.search(main.SearchRequest(question="q?", index_version="v2"))
    assert out["index_version"] == "v2" and STORE.version_calls == 0
    e = expect_http(lambda: main.search(main.SearchRequest(question="q?", index_version="v9")), 400)
    assert "v9" in str(e.detail)
    # chat gains index_version; stream resolves before streaming (503, not SSE error)
    reset()
    out = main.chat(main.ChatRequest(question="q?"))
    assert out["index_version"] == "v1" and "truncated" in out, out
    STORE.version_error = "connection refused"
    expect_http(lambda: main.chat_stream(main.ChatRequest(question="q?")), 503)


def _stream_with(events):
    global LLM
    LLM = FakeLLM(events)
    main.get_llm = lambda: (LLM, {"name": "mock-model"})
    resp = main.chat_stream(main.ChatRequest(question="q?"))
    return sse_events(resp)


def test_stream_retry():
    reset()
    evs = _stream_with([
        {"type": "token", "delta": "第一轮甲"}, {"type": "token", "delta": "第一轮乙"},
        {"type": "retry", "round": 2, "reason": "length"},
        {"type": "token", "delta": "第二轮甲"}, {"type": "token", "delta": "第二轮乙"},
        {"type": "finish", "reason": "stop"},
    ])
    assert evs[0]["stage"] == "analyze" and evs[0]["protocol"] == 1, evs[0]
    retry = [e for e in evs if e.get("stage") == "retry"]
    assert len(retry) == 1, evs
    assert retry[0] == {"stage": "retry", "round": 2, "reason": "length",
                        "message": "回答过长，正在重新生成…"}, retry[0]
    done = [e for e in evs if e.get("stage") == "done"][0]
    assert done["answer"] == "第二轮甲第二轮乙", done
    assert done["truncated"] is False and done["index_version"] == "v1", done
    toks = [e["delta"] for e in evs if e.get("stage") == "token"]
    assert toks == ["第一轮甲", "第一轮乙", "第二轮甲", "第二轮乙"], toks
    # 8192 still length: one retry only, done.truncated true, answer = final round only
    reset()
    evs = _stream_with([
        {"type": "token", "delta": "A"},
        {"type": "retry", "round": 2, "reason": "length"},
        {"type": "token", "delta": "B"},
        {"type": "finish", "reason": "length"},
    ])
    assert len([e for e in evs if e.get("stage") == "retry"]) == 1
    done = [e for e in evs if e.get("stage") == "done"][0]
    assert done["answer"] == "B" and done["truncated"] is True, done
    # clean first round: no retry event, behaviour unchanged
    reset()
    evs = _stream_with([
        {"type": "token", "delta": "X"}, {"type": "token", "delta": "Y"},
        {"type": "finish", "reason": "stop"},
    ])
    assert not [e for e in evs if e.get("stage") == "retry"], evs
    done = [e for e in evs if e.get("stage") == "done"][0]
    assert done["answer"] == "XY" and done["truncated"] is False, done


def test_admin_build():
    reset()
    sys.modules.pop("backend.app.build_index", None)
    e = expect_http(lambda: main.admin_build(main.BuildRequest(target_version="v2")), 503)
    assert "构建模块未部署" in str(e.detail), e.detail
    e = expect_http(lambda: main.admin_build(main.BuildRequest(target_version="  ")), 400)
    # module present: row created, thread runs, report stored
    calls = []

    def run_build(target_version, build_id):
        calls.append((target_version, build_id))
        return {"integrity": "ok", "checked": 7}

    sys.modules["backend.app.build_index"] = types.ModuleType(
        "backend.app.build_index")
    sys.modules["backend.app.build_index"].run_build = run_build
    try:
        out = main.admin_build(main.BuildRequest(target_version="v2"))
        build_id = out["build_id"]
        assert build_id, out
        assert any("INSERT INTO index_builds" in sql for sql, _ in STORE.executed), STORE.executed
        import time
        deadline = time.time() + 2.0
        while build_id not in main._build_reports and time.time() < deadline:
            time.sleep(0.01)
        assert calls == [("v2", build_id)], calls
        assert main._build_reports[build_id] == {"integrity": "ok", "checked": 7}
        STORE.build_row = {"id": build_id, "target_version": "v2", "status": "ready",
                           "started_at": "2026-12-19T00:00:00", "finished_at": "2026-12-19T00:01:00"}
        STORE.build_items = [
            {"document_id": "d1", "document_version_id": "v1", "status": "done", "error": None, "updated_at": "x"},
            {"document_id": "d2", "document_version_id": "v2", "status": "failed", "error": {"m": "e"}, "updated_at": "x"},
        ]
        st = main.admin_build_status(build_id)
        assert st["status"] == "ready" and st["target_version"] == "v2", st
        assert st["summary"] == {"total": 2, "done": 1, "failed": 1}, st["summary"]
        assert st["integrity_report"] == {"integrity": "ok", "checked": 7}, st
        STORE.build_row = None
        expect_http(lambda: main.admin_build_status("nope"), 404)
    finally:
        sys.modules.pop("backend.app.build_index", None)


def test_frontend_static():
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert html.count("fetch(API + ") == 0, "unconverted fetch(API sites remain"
    assert html.count("apiFetch(API + ") == 27, f"apiFetch sites: {html.count('apiFetch(API + ')}"
    assert '<script src="config.js"></script>' in html
    assert "function apiFetch(url, options = {})" in html
    assert "Authorization" in html and "'Bearer ' + window.KB_API_TOKEN" in html
    assert "d.stage === 'retry'" in html and "streamText = '';" in html
    assert "d.protocol !== undefined && d.protocol !== 1" in html
    assert "token-missing-banner" in html
    # every apiFetch call site is an /api/v1/... call (no other fetch left behind)
    assert html.count("fetch(") == 1, f"unexpected fetch( occurrences: {html.count('fetch(')}"


TESTS = [
    ("config token + origins", test_config_token_and_origins),
    ("§3.7 auth decision matrix (pure)", test_auth_decision_matrix),
    ("§3.7 auth middleware (live ASGI)", test_auth_middleware_live),
    ("§3.8 CORS registration values", test_cors_registration),
    ("§3.4 path rejections (S1-05)", test_path_rejections),
    ("§3.12 S1-08 health (read-only)", test_health),
    ("§3.12 S1-13 PATCH validation", test_patch_sensitivity),
    ("§3.13 single version read (S1-20)", test_single_version_read),
    ("§3.14 stream retry (S1-21)", test_stream_retry),
    ("admin build endpoints (Appendix)", test_admin_build),
    ("frontend static (27 apiFetch sites)", test_frontend_static),
]

if __name__ == "__main__":
    failed = 0
    for name, fn in TESTS:
        reset()
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"PASS {name}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
