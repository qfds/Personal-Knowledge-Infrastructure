"""KnowBase FastAPI application — V1.1 full-featured personal knowledge infrastructure."""
from __future__ import annotations
import copy
import hmac
import json
import unicodedata
from collections import OrderedDict
import hashlib
import logging
import time
import os
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel
from qdrant_client import QdrantClient

from .config import (
    KNOWBASE_DIR,
    get_allowed_origins,
    get_api_token,
    get_llm_config,
    get_primary_root,
    get_security_config,
    get_source_roots,
    load_config,
)
from .db.store import Store
from .ingest import Ingestor
from .abstention import (abstention_answer, compute_signals,
                         no_local_model_answer, reconcile_decision,
                         signal_gate)
from .fea import assess_answer_facts
from .llm import (
    PROMPT_VERSION,
    apply_security_gate,
    get_llm,
    is_local_endpoint,
    create_provider,
    delete_provider,
    mask_providers,
    model_availability,
    save_llm_config,
    set_active_provider,
    save_security_config,
    test_candidate,
    OpenAICompatibleLLM,
    _extract_content,
)
from .parsers.router import is_supported
from .source_roots_config import update_source_root_path
from .pathutil import resolve_in_root
from .retrieval.embedder import Embedder, Reranker
from .retrieval.hybrid import Retriever, classify_query
from .retrieval.qdrant import VectorIndex
from .ui_support import error_payload, key_sentence_spans
from .usage_stats import usage_stats
from .associations import associations_for
from . import evolution as evo
from .obs import build_id_var, new_id, request_id_var, setup_logging, trace_id_var
from .worker import get_worker, note_query_end, note_query_start, query_active

setup_logging()
log = logging.getLogger('knowbase.api')
BOOT_ID = uuid.uuid4().hex[:12]  # changes on every API restart; frontend recovery uses it to fail fast instead of polling history for an answer a restart killed (2026-12-24 13:29 incident)
BOOT_AT = time.time()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    worker = get_worker()
    worker.start()
    # Warm embedder+reranker in background so the first question after a
    # restart does not pay model-load + CPU rerank (2026-12-23 531s
    # incident: cold models + ingest contention, evidence never arrived).
    def _warm():
        try:
            Embedder.instance().encode_query("warmup")
            Reranker.instance().score("warmup", ["warmup passage"])
            log.info("model warmup done embedder=%s reranker=%s",
                     Embedder.instance().ready, Reranker.instance().ready)
        except Exception:  # noqa: BLE001 - warmup failure must not block API
            log.exception("model warmup failed")
    threading.Thread(target=_warm, daemon=True, name="model-warmup").start()
    yield
    worker.stop()


app = FastAPI(title="KnowBase API", version="1.1", lifespan=lifespan)

@app.exception_handler(HTTPException)
async def _http_exc_handler(_request, exc: HTTPException):
    # B2: structured error code alongside legacy detail (back-compat).
    return JSONResponse(status_code=exc.status_code,
                        content=error_payload(exc.status_code, exc.detail))
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


def decide_auth(origin, auth_header, path, method, allowed_origins, configured_token, host=None):
    """Pure S1-12 auth decision. Returns (status, detail) or (None, None) to allow.

    Order: Origin present and not whitelisted -> 403 (before token check,
    before business logic); OPTIONS preflight -> allow (CORS answers it);
    /api/v1/health -> allow without token (Origin check still applies); no
    token configured -> 503; missing and wrong Bearer token -> the SAME 401
    response. Never logs the Authorization header value.
    """
    if origin is not None and origin not in allowed_origins:
        # Same-origin UI served by the API itself (:8000): Origin netloc == Host
        # is allowed for any address (LAN/Tailscale/localhost) without listing
        # each in the whitelist. Cross-origin still requires the whitelist.
        netloc = origin.split("://", 1)[-1].split("/", 1)[0]
        if not host or netloc != host:
            return 403, "Origin 不在白名单"
    if method == "OPTIONS":
        return None, None
    if path == "/api/v1/health":
        return None, None
    if configured_token is None:
        return 503, "KB_API_TOKEN 未配置"
    parts = (auth_header or "").split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not hmac.compare_digest(parts[1], configured_token):
        return 401, "未授权"
    return None, None


async def _send_json(send, status, payload):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    await send({
        "type": "http.response.start", "status": status,
        "headers": [(b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii"))],
    })
    await send({"type": "http.response.body", "body": body})


class _AuthMiddleware:
    """Pure-ASGI S1-12 enforcement (outermost, before any business logic).

    Pure ASGI (not BaseHTTPMiddleware) so SSE streaming responses pass through
    untouched. Applies only to /api/v1/* paths."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        if not path.startswith("/api/v1/"):
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1")
                   for k, v in scope.get("headers", [])}
        status, detail = decide_auth(
            headers.get("origin"), headers.get("authorization"), path,
            scope.get("method", ""), get_allowed_origins(), get_api_token(),
            host=headers.get("host"),
        )
        if status is not None:
            await _send_json(send, status, error_payload(status, detail))
            return
        await self.app(scope, receive, send)


app.add_middleware(_AuthMiddleware)


class _RequestIdMiddleware:
    """M2-0: assign request_id, log every API request with correlation IDs."""
    def __init__(self, app):
        self.app = app
    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send); return
        rid = new_id(); token = request_id_var.set(rid); t0 = time.time()
        status = {}
        async def send_wrap(msg):
            if msg["type"] == "http.response.start":
                status["code"] = msg["status"]
                headers = list(msg.get("headers", []))
                headers.append((b"x-request-id", rid.encode()))
                msg = {**msg, "headers": headers}
            await send(msg)
        try:
            await self.app(scope, receive, send_wrap)
        finally:
            log.info("%s %s -> %s (%.0fms)", scope.get("method"), scope.get("path"),
                     status.get("code"), (time.time()-t0)*1000)
            request_id_var.reset(token)

app.add_middleware(_RequestIdMiddleware)


class IngestRequest(BaseModel):
    root: str | None = None
    files: list[str] | None = None
    relative_paths: list[str] | None = None
    source_root: str | None = None
    async_mode: bool = True
    force: bool = False


class SearchRequest(BaseModel):
    question: str
    top_k: int | None = None
    extension: str | None = None
    sensitivity: str | None = None
    only_tables: bool = False
    index_version: str | None = None  # test override (S1-20); validated against index_generations


class ChatRequest(BaseModel):
    question: str
    top_k: int | None = None
    security_mode: str = "standard"  # standard | strict_local
    extension: str | None = None
    sensitivity: str | None = None  # optional level filter (L1/L2/L3), both modes


class AddDocRequest(BaseModel):
    relative_path: str
    source_root: str | None = None
    sensitivity: str | None = None
    force: bool = False
    async_mode: bool = False


class SensitivityRequest(BaseModel):
    sensitivity: str


class BulkSensitivityRequest(BaseModel):
    document_ids: list[str]
    sensitivity: str


class ModelSaveRequest(BaseModel):
    active: str
    provider: dict
    params: dict | None = None


class SecuritySaveRequest(BaseModel):
    cloud_allowed_levels: list[str]
    redact_pii: bool = False


class BuildRequest(BaseModel):
    target_version: str


class SourceRootSaveRequest(BaseModel):
    name: str | None = None
    path: str


class RecipeFeedbackRequest(BaseModel):
    # Client supplies ratings + trace/chat id only; recipe attribution is
    # bound server-side from the execution log (spec v3 §3.5).
    trace_id: str | None = None
    chat_id: str | None = None
    satisfaction: int | None = None
    factual: str | None = None
    evidence: str | None = None
    reason: str | None = None
    comment: str | None = None


class RecipeSelectRequest(BaseModel):
    question: str | None = None
    question_type: str | None = None
    manual_recipe_id: str | None = None
    exploration_rate: float = 0.1
    request_id: str | None = None
    set_as_default: bool = False


class EvolutionDiagnoseRequest(BaseModel):
    limit: int = 100


class EvolutionGenerateRequest(BaseModel):
    category: str | None = None
    variant: dict | None = None
    diagnosis: dict | None = None
    diagnose_first: bool = False


class ManualRecipeRequest(BaseModel):
    name: str | None = None
    params: dict


class AiRecipeRequest(BaseModel):
    provider_keys: list[str]


class EvolutionReplayRequest(BaseModel):
    candidate_recipe_id: str | None = None
    recipe_id: str | None = None
    candidate_version: str | None = None
    limit: int = 100
    kind: str = "replay"  # replay | shadow


# In-memory store for build integrity reports (contract Appendix): run_build
# returns the report dict; the GET endpoint serves it from here. Lost on API
# restart (the index_builds / index_build_items rows in PG are the durable part).
_build_reports: dict[str, dict] = {}


def _store() -> Store:
    return Store()


_VERSION_UNAVAILABLE = "无法读取活动索引版本，查询已拒绝，未使用任何回退索引"


def _index_version_exists(version: str) -> bool:
    s = _store()
    with s.connect() as c, c.cursor() as cur:
        cur.execute("SELECT 1 FROM index_generations WHERE version = %s", (version,))
        return cur.fetchone() is not None


def _resolve_query_version(req_index_version: str | None) -> str:
    """S1-20: read the active index version ONCE per query and pass it down.

    Test override: SearchRequest.index_version, validated against
    index_generations (400 if unknown). PG unreachable / row missing -> 503,
    no results, no fallback index."""
    if req_index_version is not None:
        try:
            exists = _index_version_exists(req_index_version)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(503, f"{_VERSION_UNAVAILABLE}：{exc}")
        if not exists:
            raise HTTPException(400, f"索引版本不存在：{req_index_version}")
        return req_index_version
    try:
        return _store().get_active_index_version()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(503, f"{_VERSION_UNAVAILABLE}：{exc}")


def _resolve_root(source_root_name: str | None = None) -> dict:
    roots = get_source_roots()
    if source_root_name:
        for r in roots:
            if r["name"] == source_root_name:
                return r
    return roots[0] if roots else get_primary_root()


@app.get("/")
@app.get("/index.html")
def root_ui():
    idx = KNOWBASE_DIR / "frontend" / "index.html"
    if idx.is_file():
        return FileResponse(idx, headers={"Cache-Control": "no-cache"})
    return {"service": "KnowBase API", "version": "1.1"}


@app.get("/config.js")
def frontend_config():
    """Serve window.KB_API_TOKEN for the same-origin UI (merged into :8000).

    Generated dynamically from deploy/.env (same content the old
    start_frontend.bat wrote to frontend/config.js), so no static file or
    separate :8080 server is needed and token rotation takes effect on
    refresh. Fails loudly when the token is not configured."""
    token = get_api_token()
    if not token:
        raise HTTPException(503, "KB_API_TOKEN 未配置（deploy/.env）")
    body = "window.KB_API_TOKEN = " + json.dumps(token) + ";\n"
    return Response(body, media_type="application/javascript",
                    headers={"Cache-Control": "no-cache"})


@app.get("/api/v1/health")
def health():
    roots = get_source_roots()
    out = {
        "api": "ok",
        "boot_id": BOOT_ID,
        "boot_at": BOOT_AT,
        "postgres": False,
        "qdrant": False,
        "embedder_loaded": Embedder.instance().ready,
        "reranker_loaded": Reranker.instance().ready,
        "worker_running": get_worker().running,
        "archive_available": any(r["available"] for r in roots),
        "roots": roots,
        # S1-08: version pointer + actual collection (read-only).
        "active_index_version": "unknown",
        "qdrant_collection": None,
    }
    try:
        s = _store()
        with s.connect() as c, c.cursor() as cur:
            cur.execute("SELECT count(*) AS n FROM documents")
            out["doc_count"] = cur.fetchone()["n"]
            out["postgres"] = True
        try:
            out["active_index_version"] = s.get_active_index_version()
        except Exception as e:  # noqa: BLE001
            out["version_error"] = str(e)
    except Exception as e:  # noqa: BLE001
        out["postgres_error"] = str(e)
        out["version_error"] = str(e)
    # Qdrant: direct read-only client. Never instantiate VectorIndex here
    # (its _ensure would create a missing collection — a write side effect).
    version = out["active_index_version"]
    if version != "unknown":
        collection = f"pki_chunks_bge_m3_{version}"
        out["qdrant_collection"] = collection
        try:
            client = QdrantClient(url=os.getenv("KNOWBASE_QDRANT", "http://127.0.0.1:6333"))
            if client.collection_exists(collection):
                out["qdrant_count"] = client.count(collection_name=collection, exact=True).count
                out["qdrant"] = True
            else:
                out["qdrant_count"] = 0
                out["qdrant_error"] = f"collection {collection} 不存在（版本指针与实际 collection 不一致）"
        except Exception as e:  # noqa: BLE001
            out["qdrant_error"] = str(e)
    else:
        out["qdrant_error"] = "无法确定活动索引版本（PG 不可达或指针缺失），未检查 Qdrant"
    # M2-0: per-component status; task exit codes never substitute for this.
    out["components"] = {
        "api": {"status": "ok"},
        "postgres": {"status": "ok" if out["postgres"] else "down",
                     "error": out.get("postgres_error")},
        "qdrant": {"status": "ok" if out["qdrant"] else "down",
                   "error": out.get("qdrant_error"),
                   "collection": out.get("qdrant_collection"),
                   "count": out.get("qdrant_count")},
        "worker": {"status": "ok" if out["worker_running"] else "down"},
        "embedder": {"status": "ok" if out["embedder_loaded"] else "lazy"},
        "reranker": {"status": "ok" if out["reranker_loaded"] else "lazy"},
    }
    out["healthy"] = all(c["status"] in ("ok", "lazy") for c in out["components"].values())
    return out


# ---------------- Documents & Archive ----------------
@app.post("/api/v1/documents/scan")
def scan_documents(enqueue_new: bool = False, source_root: str | None = None):
    ing = Ingestor()
    scan = ing.scan_archive(source_root_name=source_root)
    if not scan["archive_available"]:
        return {**scan, "enqueued": 0, "notice": "源档案当前不可访问，已进入受限只读模式（现有索引仍可检索）"}
    enqueued = 0
    if enqueue_new:
        s = _store()
        for item in scan["items"]:
            if item["status"] in ("new", "changed", "failed"):
                s.enqueue_job(source_root=item["source_root"], relative_path=item["path"],
                              doc_id=item.get("document_id"))
                enqueued += 1
    return {**scan, "enqueued": enqueued}


@app.get("/api/v1/documents")
def documents(
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    q: str = "",
    status: str = "",
    extension: str = "",
    sensitivity: str = "",
):
    data = _store().list_documents_paginated(
        page=page, page_size=page_size, q=q,
        status=status, extension=extension, sensitivity=sensitivity,
    )
    return {
        "documents": data["items"],
        "total": data["total"],
        "page": data["page"],
        "page_size": data["page_size"],
        "summary": data["summary"],
    }


@app.get("/api/v1/documents/status")
def documents_status(source_root: str | None = None):
    return Ingestor().scan_archive(source_root_name=source_root)


@app.get("/api/v1/source-roots")
def source_roots():
    return {"roots": get_source_roots()}


@app.put("/api/v1/source-roots")
def save_source_root(req: SourceRootSaveRequest):
    """Persist a source-root path into config/project.yaml (backup first).

    A non-existent path is saved but reported unavailable (removable-disk
    case) instead of silently pretending the archive is reachable.
    """
    from .config import PROJECT_CONFIG_PATH
    try:
        result = update_source_root_path(PROJECT_CONFIG_PATH, req.name, req.path)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    roots = get_source_roots()
    saved = next((r for r in roots if r["name"] == result["name"]), None)
    return {"ok": True, "saved": result, "roots": roots,
            "available": bool(saved and saved.get("available")),
            "warning": None if (saved and saved.get("available"))
            else "该路径当前不存在或不可访问，已保存配置；接入磁盘后重新扫描即可。"}


@app.get("/api/v1/documents/browse")
def browse(path: str = "", source_root: str | None = None):
    root_cfg = _resolve_root(source_root)
    if not root_cfg["available"]:
        raise HTTPException(503, f"源档案 {root_cfg['path']} 当前不可访问，请检查磁盘连接")
    # S1-05 layers 1-2 (metadata only; each file is verified at open time by
    # pathutil.open_verified in the ingest path).
    root_path = Path(root_cfg["path"]).resolve()
    try:
        base = resolve_in_root(root_cfg["path"], path)
    except ValueError as exc:
        raise HTTPException(400, f"路径越界：{exc}")
    except FileNotFoundError:
        raise HTTPException(503, f"源档案 {root_cfg['path']} 当前不可访问，请检查磁盘连接")
    if not base.is_dir():
        raise HTTPException(404, "目录不存在")
    dirs, files = [], []
    for p in sorted(base.iterdir()):
        if p.is_dir():
            dirs.append({"name": p.name, "path": str(p.relative_to(root_path)).replace("\\", "/")})
        elif is_supported(p.suffix.lower()):
            files.append({
                "name": p.name,
                "path": str(p.relative_to(root_path)).replace("\\", "/"),
                "extension": p.suffix.lower(),
                "size": p.stat().st_size,
            })
    return {"source_root": root_cfg["name"], "path": path, "dirs": dirs, "files": files}


@app.get("/api/v1/documents/{doc_id}")
def document_detail(doc_id: str):
    doc = _store().get_document(doc_id)
    if not doc:
        raise HTTPException(404, "文档不存在")
    return doc


@app.patch("/api/v1/documents/{doc_id}")
def update_document(doc_id: str, req: SensitivityRequest):
    # S1-13: same validation as the bulk endpoint (case-insensitive).
    lvl = req.sensitivity.upper()
    if lvl not in ("L1", "L2", "L3"):
        raise HTTPException(400, "sensitivity 必须为 L1 / L2 / L3")
    if not _store().update_document_sensitivity(doc_id, lvl):
        raise HTTPException(404, "文档不存在")
    try:
        # Contract item 2 (parent-owned): VectorIndex(index_version) is
        # REQUIRED positional; set_document_sensitivity(document_id, level)
        # updates the payload in ALL collections holding the doc's points.
        version = _store().get_active_index_version()
        VectorIndex(version).set_document_sensitivity(doc_id, lvl)
    except Exception:
        pass
    return {"ok": True, "document_id": doc_id, "sensitivity": lvl}


@app.post("/api/v1/documents/bulk-sensitivity")
def bulk_sensitivity(req: BulkSensitivityRequest):
    lvl = req.sensitivity.upper()
    if lvl not in ("L1", "L2", "L3"):
        raise HTTPException(400, "sensitivity 必须为 L1 / L2 / L3")
    s = _store()
    try:
        vi = VectorIndex(s.get_active_index_version())
    except Exception:
        vi = None
    # B7: per-item results; vector-store failure is reported, never swallowed.
    results = []
    for did in req.document_ids:
        try:
            if not s.update_document_sensitivity(did, lvl):
                results.append({"document_id": did, "ok": False,
                                "code": "not_found", "error": "文档不存在"})
                continue
        except Exception as exc:  # noqa: BLE001
            results.append({"document_id": did, "ok": False,
                            "code": "server_error", "error": str(exc)})
            continue
        if vi is None:
            results.append({"document_id": did, "ok": False, "partial": True,
                            "code": "service_unavailable",
                            "error": "数据库已更新，向量库不可用，敏感度可能不一致"})
            continue
        try:
            vi.set_document_sensitivity(did, lvl)
            results.append({"document_id": did, "ok": True})
        except Exception as exc:  # noqa: BLE001
            results.append({"document_id": did, "ok": False, "partial": True,
                            "code": "server_error",
                            "error": f"数据库已更新，向量库更新失败：{exc}"})
    updated = sum(1 for r in results if r["ok"])
    return {"ok": updated == len(results), "updated": updated,
            "failed": len(results) - updated, "sensitivity": lvl,
            "results": results}


@app.delete("/api/v1/documents/{doc_id}")
def delete_document_index(doc_id: str):
    """Remove document from PG & Qdrant index only (never touches original archive file)."""
    try:
        # Contract item 2 (parent-owned): delete_document_everywhere removes
        # the doc's points from ALL known collections; PG cascade deletes rows.
        version = _store().get_active_index_version()
        VectorIndex(version).delete_document_everywhere(doc_id)
    except Exception:
        pass
    if not _store().delete_document(doc_id):
        raise HTTPException(404, "文档不存在")
    return {"ok": True, "deleted": doc_id}


@app.post("/api/v1/documents/add")
def add_document(req: AddDocRequest):
    root_cfg = _resolve_root(req.source_root)
    if not root_cfg["available"]:
        raise HTTPException(503, f"源档案 {root_cfg['path']} 当前不可访问，无法新增解析")
    # S1-05 layers 1-2. No .lstrip("/\\"): an absolute / drive / UNC / ADS
    # input must be REJECTED (400), not silently normalised into the root.
    rel = req.relative_path.strip().replace("\\", "/")
    try:
        target = resolve_in_root(root_cfg["path"], rel)
    except ValueError as exc:
        raise HTTPException(400, f"路径越界：必须在归档根目录内：{exc}")
    except FileNotFoundError:
        raise HTTPException(503, f"源档案 {root_cfg['path']} 当前不可访问，请检查磁盘连接")
    if not target.is_file():
        raise HTTPException(404, f"文件不存在：{rel}")
    if not is_supported(target.suffix.lower()):
        raise HTTPException(400, f"暂不支持的文件格式：{target.suffix}")

    if req.async_mode:
        jid = _store().enqueue_job(
            source_root=root_cfg["name"],
            relative_path=rel,
            stage="reindex" if req.force else "queued",
        )
        return {"queued": True, "job_id": jid, "relative_path": rel}

    res = Ingestor().ingest_file(
        target, relative_path=rel, source_root=root_cfg["name"],
        sensitivity=req.sensitivity, force=req.force,
    )
    if "error" in res:
        raise HTTPException(500, res["error"])
    return {"added": rel, **res}


@app.post("/api/v1/documents/ingest")
def ingest(req: IngestRequest):
    root_cfg = _resolve_root(req.source_root)
    s = _store()

    if req.relative_paths:
        if req.async_mode:
            job_ids = []
            errors = []
            for rp in req.relative_paths:
                rel = rp.strip().replace("\\", "/")
                try:
                    resolve_in_root(root_cfg["path"], rel)
                except ValueError as exc:
                    errors.append({"file": rel, "error": f"路径越界：{exc}"})
                    continue
                except FileNotFoundError:
                    # Root itself unavailable: cannot verify here; enqueue
                    # as before and let the worker reject/report at execution.
                    pass
                job_ids.append(s.enqueue_job(
                    source_root=root_cfg["name"],
                    relative_path=rel,
                    stage="reindex" if req.force else "queued",
                ))
            return {"queued": len(job_ids), "job_ids": job_ids, "errors": errors}
        ingestor = Ingestor()
        if not root_cfg["available"]:
            raise HTTPException(503, f"源档案 {root_cfg['path']} 不可访问")
        results = []
        for rp in req.relative_paths:
            rel = rp.strip().replace("\\", "/")
            # S1-05: out-of-root paths are NEVER silently skipped — one
            # explicit error entry per rejected path.
            try:
                p = resolve_in_root(root_cfg["path"], rel)
            except ValueError as exc:
                results.append({"file": rel, "error": f"路径越界：{exc}"})
                continue
            if not p.is_file():
                results.append({"file": rel, "error": f"文件不存在：{rel}"})
                continue
            results.append({"file": rel, **ingestor.ingest_file(p, relative_path=rel, source_root=root_cfg["name"], force=req.force)})
        ingested = sum(1 for r in results if "error" not in r)
        return {"ingested": ingested, "results": results}

    base = Path(req.root) if req.root else Path(root_cfg["path"])
    if not base.exists() or not base.is_dir():
        raise HTTPException(503, f"源档案目录 {base} 当前不可访问")

    files = [Path(f) for f in req.files] if req.files else [
        p for p in sorted(base.rglob("*")) if p.is_file() and is_supported(p.suffix.lower())
    ]

    if req.async_mode:
        job_ids = []
        for f in files:
            try:
                rel = str(f.resolve().relative_to(base.resolve())).replace("\\", "/")
            except Exception:
                rel = f.name
            job_ids.append(s.enqueue_job(
                source_root=root_cfg["name"], relative_path=rel,
                stage="reindex" if req.force else "queued",
            ))
        return {"queued": len(job_ids), "job_ids": job_ids}

    ingestor = Ingestor()
    results = []
    for f in files:
        try:
            rel = str(f.resolve().relative_to(base.resolve())).replace("\\", "/")
        except Exception:
            rel = f.name
        results.append({"file": rel, **ingestor.ingest_file(f, relative_path=rel, source_root=root_cfg["name"], force=req.force)})
    return {"ingested": len(results), "results": results}


# ---------------- Jobs ----------------
@app.get("/api/v1/jobs")
def jobs(limit: int = Query(80, ge=1, le=300), offset: int = Query(0, ge=0), status: str = ""):
    return _store().list_jobs(limit=limit, offset=offset, status=status)


@app.post("/api/v1/jobs/{job_id}/retry")
def retry_job(job_id: str):
    if not _store().retry_job(job_id):
        raise HTTPException(404, "仅 failed 且有文件路径的任务可重试（历史任务未记录文件路径，无法重试）")
    return {"ok": True, "job_id": job_id}


@app.post("/api/v1/jobs/retry-all-failed")
def retry_all_failed():
    with _store().connect() as c, c.cursor() as cur:
        cur.execute("""
            UPDATE ingestion_jobs
            SET status='queued', stage='queued', next_retry_at=NULL, updated_at=now()
            WHERE status='failed'
              AND relative_path IS NOT NULL AND relative_path <> ''
        """)
        retried = cur.rowcount
        cur.execute("""SELECT count(*) AS n FROM ingestion_jobs
                       WHERE status='failed'
                         AND (relative_path IS NULL OR relative_path='')""")
        skipped = int(cur.fetchone()["n"] or 0)
        return {"ok": True, "retried": retried,
                "skipped_no_path": skipped}


# ---------------- Admin: v2 index build (contract Appendix) ----------------
def _run_build_in_background(build_id: str, target_version: str, run_build):
    token = build_id_var.set(build_id)
    try:
        report = run_build(target_version, build_id)
        if isinstance(report, dict):
            _build_reports[build_id] = report
    except Exception:
        log.exception("background build %s (target %s) failed", build_id, target_version)
        try:
            with _store().connect() as c, c.cursor() as cur:
                cur.execute(
                    "UPDATE index_builds SET status='failed', finished_at=now() WHERE id=%s",
                    (build_id,),
                )
        except Exception:
            log.exception("background build %s: marking failed in DB also failed", build_id)
    finally:
        build_id_var.reset(token)


@app.post("/api/v1/admin/build")
def admin_build(req: BuildRequest):
    """Start a v2 index build (parent-owned backend/app/build_index.run_build).

    Creates the index_builds row, starts run_build in a background thread,
    returns {"build_id": ...}. Token + Origin enforced by middleware, like
    every other /api/v1/* endpoint. The build_index module is imported
    lazily here: if it is not deployed yet, this endpoint returns 503
    instead of crashing the app."""
    target = (req.target_version or "").strip()
    if not target:
        raise HTTPException(400, "target_version 不能为空")
    try:
        from .build_index import run_build
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(503, f"构建模块未部署（backend/app/build_index.py 缺失）：{exc}")
    build_id = str(uuid.uuid4())
    try:
        s = _store()
        with s.connect() as c, c.cursor() as cur:
            cur.execute(
                "INSERT INTO index_builds (id, target_version, status) VALUES (%s, %s, 'building')",
                (build_id, target),
            )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(503, f"无法创建构建记录：{exc}")
    threading.Thread(
        target=_run_build_in_background, args=(build_id, target, run_build),
        daemon=True,
    ).start()
    return {"build_id": build_id}


@app.get("/api/v1/admin/build/{build_id}")
def admin_build_status(build_id: str):
    """Build status + per-item summary + integrity report when finished."""
    s = _store()
    try:
        with s.connect() as c, c.cursor() as cur:
            cur.execute(
                "SELECT id, target_version, status, started_at, finished_at"
                " FROM index_builds WHERE id = %s",
                (build_id,),
            )
            row = cur.fetchone()
            if not row:
                raise HTTPException(404, "构建记录不存在")
            cur.execute(
                "SELECT document_id, document_version_id, status, error, updated_at"
                " FROM index_build_items WHERE build_id = %s",
                (build_id,),
            )
            items = cur.fetchall()
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(503, f"无法读取构建记录：{exc}")
    summary: dict[str, int] = {"total": len(items)}
    for it in items:
        st = it.get("status") if isinstance(it, dict) else None
        summary[st or "unknown"] = summary.get(st or "unknown", 0) + 1
    return {
        "build_id": row["id"],
        "target_version": row["target_version"],
        "status": row["status"],
        "started_at": row.get("started_at"),
        "finished_at": row.get("finished_at"),
        "summary": summary,
        "items": items,
        "integrity_report": _build_reports.get(str(row["id"])),
    }


def _active_recipe():
    """Recipe currently in effect; (recipe_dict_or_None, overrides).

    Overrides are query-time parameters only -- activating a candidate
    never re-embeds or re-indexes.  Baseline (or no default) means no
    overrides: production config from models.yaml applies as before.
    Failure to read the pointer is logged and falls back to baseline
    parameters explicitly in the log, never silently invents values.
    """
    try:
        recipe = evo.active_recipe(_store())
    except Exception:
        log.exception("active recipe lookup failed; using baseline params")
        return None, {}
    if not recipe or (recipe.get("recipe_id") == evo.BASELINE_RECIPE_ID
                      and recipe.get("lifecycle") == "FROZEN_BASELINE"):
        return recipe, {}
    cfg = recipe.get("config") or {}
    overrides = {k: int(v) for k, v in cfg.items()
                 if k in evo.VARIANT_BOUNDS
                 and isinstance(v, (int, float))}
    return recipe, overrides


# ---------------- Retrieval result cache (owner direction 2026-12-24) ----------------
# Same question + same recipe + same conditions + unchanged corpus:
# reuse the previous evidence set instead of re-running BM25/Dense/
# rerank.  Any change to recipe identity/params, models.yaml retrieval/
# embedding/reranker/security config, mode conditions, index version or
# corpus fingerprint is a different key and re-retrieves.  Conservative
# by design: when the corpus fingerprint cannot be read, the cache is
# bypassed entirely (re-retrieve, never guess).  Empty results and
# failures are never cached.  In-memory only: an API restart clears it.
# The rerank score cache in embedder.py remains as the second layer.
_RETRIEVAL_CACHE_MAX = 128
_RETRIEVAL_CACHE_TTL_SECONDS = 1800
_retrieval_cache: "OrderedDict[str, dict]" = OrderedDict()
_retrieval_cache_lock = threading.Lock()
_retrieval_inflight: dict = {}


def _normalize_question(question: str) -> str:
    # NFKC folds full/half-width forms; whitespace runs collapse; case
    # folds.  Punctuation is kept (conservative: a punctuation change
    # that survives NFKC is a different question and re-retrieves).
    return " ".join(unicodedata.normalize("NFKC", question or "")
                    .split()).casefold()


def _corpus_fingerprint(version: str, retriever) -> dict | None:
    """Cheap aggregate over everything that can change the evidence
    set: document add/delete/re-ingest (sha/current_version/status),
    sensitivity changes, content-unit changes in this index version,
    table objects, index-state pointer, and the Qdrant point count.
    Returns None on any failure -> caller bypasses the cache."""
    try:
        with _store().connect() as c, c.cursor() as cur:
            cur.execute("""
                SELECT
                  (SELECT count(*) FROM documents) AS doc_n,
                  (SELECT coalesce(max(updated_at)::text, '')
                     FROM documents) AS doc_max_updated,
                  (SELECT coalesce(sum(hashtext(
                       id::text || '|' || coalesce(sha256, '') || '|' ||
                       sensitivity || '|' || status || '|' ||
                       coalesce(current_version_id::text, ''))), 0)
                     FROM documents) AS doc_hash,
                  (SELECT count(*) FROM content_units
                     WHERE index_version = %s) AS cu_n,
                  (SELECT coalesce(sum(hashtext(
                       id::text || '|' || coalesce(content_hash, ''))), 0)
                     FROM content_units
                     WHERE index_version = %s) AS cu_hash,
                  (SELECT count(*) FROM tabular_objects) AS tab_n,
                  (SELECT coalesce(sum(hashtext(
                       id::text || '|' ||
                       coalesce(document_version_id::text, ''))), 0)
                     FROM tabular_objects) AS tab_hash,
                  (SELECT coalesce(active_index_version, '') || '|' ||
                          coalesce(previous_index_version, '')
                     FROM index_state LIMIT 1) AS index_state
            """, (version, version))
            row = cur.fetchone()
        fp = {k: str(v) for k, v in dict(row).items()}
        fp["qdrant_points"] = str(retriever.vectors.count())
        fp["collection"] = retriever.vectors.collection
        return fp
    except Exception:
        log.exception("corpus fingerprint failed; retrieval cache bypassed")
        return None


def _retrieval_cache_key(retriever, recipe, version, *, mode, question,
                         top_k, allowed_levels, extension, only_tables,
                         security_mode):
    corpus = _corpus_fingerprint(version, retriever)
    if corpus is None:
        return None
    cfg = load_config()
    recipe = recipe or {}
    ext = None
    if extension:
        ext = extension.lower()
        if not ext.startswith("."):
            ext = "." + ext
    payload = {
        "question": _normalize_question(question),
        "mode": mode,
        "security_mode": security_mode,
        "top_k_effective": min(max(1, top_k or retriever.final_n), 30),
        "allowed_levels": sorted(allowed_levels) if allowed_levels else None,
        "extension": ext,
        "only_tables": bool(only_tables),
        "index_version": version,
        # Recipe identity is part of the key even when parameters are
        # identical: trial start/end or baseline promotion re-retrieves
        # once, keeping applied-question attribution unambiguous.
        "recipe": {
            "recipe_id": recipe.get("recipe_id"),
            "version": recipe.get("version"),
            "name": recipe.get("name"),
            "lifecycle": recipe.get("lifecycle"),
            "config": recipe.get("config") or {},
            "components": recipe.get("components") or [],
            "package_sha256": recipe.get("package_sha256"),
        },
        # Effective query-time parameters actually used by this
        # Retriever (models.yaml merged with recipe overrides).
        "effective_params": {
            "dense_top_k": retriever.dense_k,
            "bm25_top_k": retriever.bm25_k,
            "rerank_top_n": retriever.rerank_n,
            "final_context": retriever.final_n,
            "rrf_k": retriever.rrf_k,
            "max_per_doc_final": retriever.max_per_doc_final,
            "pool_per_doc": retriever.pool_per_doc,
            "passage_truncate_chars": retriever.passage_truncate,
        },
        # Raw config sections: a models.yaml edit outside the recipe
        # (retrieval params, embedding/reranker model, security policy
        # incl. cloud_allowed_levels / redact_pii / redact_terms)
        # changes the key even before a restart applies it.
        "config_retrieval": cfg.get("retrieval", {}),
        "config_embedding": cfg.get("embedding", {}),
        "config_reranker": cfg.get("reranker", {}),
        "config_security": cfg.get("security", {}),
        "embedder_model": retriever.embedder.model_name,
        "reranker_model": retriever.reranker.model_name,
        "reranker_enabled": retriever.reranker.enabled,
        "corpus": corpus,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                     default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cached_retrieve(retriever, recipe, version, *, mode, question,
                     top_k=None, allowed_levels=None, extension=None,
                     only_tables=False, security_mode=None):
    """Return (hits, cache_info).  On a hit, BM25/Dense/rerank are
    skipped and the stored evidence set is returned verbatim (deep
    copy; scores and order identical).  Concurrent identical requests
    share one retrieval: followers wait for the leader, then hit."""
    key = _retrieval_cache_key(
        retriever, recipe, version, mode=mode, question=question,
        top_k=top_k, allowed_levels=allowed_levels,
        extension=extension, only_tables=only_tables,
        security_mode=security_mode)
    if key is None:
        hits = retriever.search(question, top_k=top_k,
                                allowed_levels=allowed_levels,
                                extension=extension,
                                only_tables=only_tables)
        return hits, {"hit": False, "bypassed": True}
    while True:
        with _retrieval_cache_lock:
            entry = _retrieval_cache.get(key)
            now = time.monotonic()
            if entry is not None and \
                    now - entry["stored_at"] <= _RETRIEVAL_CACHE_TTL_SECONDS:
                _retrieval_cache.move_to_end(key)
                age = round(now - entry["stored_at"], 1)
                hits = copy.deepcopy(entry["hits"])
                trace = copy.deepcopy(entry["trace"]) or {}
                trace["retrieval_cache"] = {"hit": True,
                                            "age_seconds": age,
                                            "key": key[:12]}
                retriever.last_trace = trace
                execution = copy.deepcopy(entry["execution"])
                if isinstance(execution, dict):
                    execution["retrieval_cache"] = {
                        "hit": True, "age_seconds": age, "key": key[:12],
                        "original_execution_id":
                            execution.get("execution_id")}
                    execution["execution_id"] = str(uuid.uuid4())
                retriever.last_execution = execution
                log.info("retrieval cache hit mode=%s age=%.1fs hits=%d",
                         mode, age, len(hits))
                return hits, {"hit": True, "age_seconds": age,
                              "key": key[:12]}
            if entry is not None:
                del _retrieval_cache[key]  # expired
            event = _retrieval_inflight.get(key)
            if event is None:
                event = threading.Event()
                _retrieval_inflight[key] = event
                break  # leader
        # Follower: wait for the leader, then loop to hit (or become
        # the new leader if the leader failed / returned empty).
        if not event.wait(timeout=900):
            log.warning("retrieval cache follower wait timed out; "
                        "retrieving directly mode=%s", mode)
            hits = retriever.search(question, top_k=top_k,
                                    allowed_levels=allowed_levels,
                                    extension=extension,
                                    only_tables=only_tables)
            return hits, {"hit": False, "bypassed": True,
                          "reason": "follower_timeout"}
    try:
        hits = retriever.search(question, top_k=top_k,
                                allowed_levels=allowed_levels,
                                extension=extension,
                                only_tables=only_tables)
        if hits:  # empty results are never cached
            with _retrieval_cache_lock:
                now = time.monotonic()
                expired = [k for k, e in _retrieval_cache.items()
                           if now - e["stored_at"]
                           > _RETRIEVAL_CACHE_TTL_SECONDS]
                for k in expired:
                    del _retrieval_cache[k]
                _retrieval_cache[key] = {
                    "stored_at": now,
                    "hits": copy.deepcopy(hits),
                    "trace": copy.deepcopy(
                        getattr(retriever, "last_trace", None)),
                    "execution": copy.deepcopy(
                        getattr(retriever, "last_execution", None)),
                }
                _retrieval_cache.move_to_end(key)
                while len(_retrieval_cache) > _RETRIEVAL_CACHE_MAX:
                    _retrieval_cache.popitem(last=False)
        return hits, {"hit": False, "key": key[:12]}
    finally:
        # Failures propagate and are never cached; followers wake and
        # one of them retries as leader.
        with _retrieval_cache_lock:
            if _retrieval_inflight.get(key) is event:
                del _retrieval_inflight[key]
        event.set()


# ---------------- Search, Citations & Chat ----------------
@app.get("/api/v1/citations/{unit_id}")
def get_citation(unit_id: str):
    res = _store().get_citation(unit_id)
    if not res:
        raise HTTPException(404, "引用证据不存在")
    return res


def _evidence_snapshot(hits):
    snap = []
    for h in hits:
        payload = h.get("payload") or {}
        text = h.get("text") or ""
        snap.append({
            "chunk_point_id": h.get("id"),
            "content_unit_id": payload.get("content_unit_id"),
            "document_id": payload.get("document_id"),
            "document_version_id": payload.get("version_id"),
            "file_name": payload.get("file_name"),
            "char_start": payload.get("char_start"), "char_end": payload.get("char_end"),
            "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "text_snapshot": text[:1800],
            "score": h.get("score", h.get("rerank_score", h.get("rrf"))),
        })
    return snap


def _save_trace(kind, question, status, version, hits, plan=None, retrieval=None,
                sec_audit=None, model=None, model_params=None, finish_reason=None,
                truncated=False, error_category=None, error=None, duration_ms=None,
                chat_id=None, execution=None, chat_verification=None,
                fact_assessment=None):
    """M2-2: persist query trace; failure to record is logged, never silent,
    and never masks the user-facing result.

    v3: also injects the baseline recipe snapshot into the plan JSONB and
    writes a recipe_execution_logs row.  Production chain/parameters are
    unchanged (baseline = FROZEN_BASELINE registration only); evolution
    bookkeeping failure is logged explicitly and never masks the trace
    or the answer."""
    snapshot = None
    try:
        cfg = load_config()
        try:
            # Snapshot the recipe actually in effect, so applied-question
            # counts attribute each question to the right recipe.
            _active, _ = _active_recipe()
            _snap_recipe = _active or evo.baseline_recipe(
                cfg.get("retrieval", {}))
            snapshot = evo.recipe_snapshot(
                _snap_recipe,
                index_version=version, answer_model=model,
                prompt_version=(model_params or {}).get("prompt_version")
                or PROMPT_VERSION,
                question_type=evo.classify_question_type(question, plan),
                selection_mode="default")
            plan = {**(plan or {}), "recipe_snapshot": snapshot}
        except Exception:
            log.exception("recipe snapshot build failed kind=%s", kind)
            snapshot = None
        trace_id = _store().save_trace({
            "request_id": request_id_var.get(), "chat_id": chat_id, "kind": kind,
            "question": question, "status": status, "index_version": version,
            "collection_name": f"pki_chunks_bge_m3_{version}" if version else None,
            "embedding_model": cfg.get("embedding", {}).get("model_name"),
            "reranker_model": cfg.get("reranker", {}).get("model_name"),
            "retrieval_config": cfg.get("retrieval", {}),
            "plan": plan, "retrieval": retrieval,
            "evidence_snapshot": _evidence_snapshot(hits),
            "security_audit": sec_audit, "model": model,
            "model_params": model_params, "finish_reason": finish_reason,
            "truncated": truncated, "error_category": error_category,
            "error": error, "duration_ms": duration_ms,
            "execution": execution,
            "fact_assessment": fact_assessment,
            "chat_verification": chat_verification})
        trace_id_var.set(trace_id)
        if snapshot is not None:
            try:
                evo.record_execution(
                    _store(), trace_id=trace_id, snapshot=snapshot,
                    kind=kind, request_id=request_id_var.get(),
                    status=status, duration_ms=duration_ms,
                    evidence_count=len(hits or []))
            except Exception:
                log.exception("recipe execution log failed kind=%s "
                              "trace_id=%s", kind, trace_id)
        return trace_id
    except Exception:
        log.exception("save_trace failed kind=%s", kind)
        return None


@app.post("/api/v1/search")
def search(req: SearchRequest):
    note_query_start()
    try:
        return _search_impl(req)
    finally:
        note_query_end()


def _search_impl(req: SearchRequest):
    _t0 = time.monotonic()
    # S1-20: read the active version ONCE, pass it explicitly. No component
    # reads the pointer itself; no KNOWBASE_COLLECTION env fallback anywhere
    # in the query paths.
    version = _resolve_query_version(req.index_version)
    _recipe, _overrides = _active_recipe()
    r = Retriever(version, overrides=_overrides)
    allowed = [req.sensitivity.upper()] if req.sensitivity else None
    hits, _cache_info = _cached_retrieve(
        r, _recipe, version, mode="quick", question=req.question,
        top_k=req.top_k, allowed_levels=allowed,
        extension=req.extension, only_tables=req.only_tables)
    # Quick search must not present junk fragments as evidence.
    # Basis: rerank mean3 < 0.05 is the calibrated extreme-low floor
    # (M5-2 offline: 0 correctly-answered harmed); a fragment of
    # <=8 chars (e.g. "无。", score 0.08) cannot carry evidence, so
    # short+low (<0.20) is dropped too.  Only applied when a real
    # rerank score exists (rrf fallback scores are ~0.01 by design).
    # Deep QA evidence selection is unchanged.
    def _junk(h):
        s = h.get("rerank_score")
        if s is None:
            return False
        s = float(s or 0)
        return s < 0.05 or (len((h.get("text") or "").strip()) <= 8
                            and s < 0.20)
    _filtered = [h for h in hits if _junk(h)]
    hits = [h for h in hits if not _junk(h)]
    trace_id = _save_trace("search", req.question, "success", version, hits,
                           plan=classify_query(req.question),
                           retrieval=getattr(r, "last_trace", None),
                           execution=getattr(r, "last_execution", None),
                           duration_ms=int((time.monotonic() - _t0) * 1000))
    return {
        "query": req.question,
        "plan": classify_query(req.question),
        "index_version": version,
        "trace_id": trace_id,
        "trace": getattr(r, "last_trace", None),
        "filtered_low_score": len(_filtered),
        "retrieval_cache": _cache_info,
        "results": [
            {
                "id": h["id"],
                "text": h["text"],
                "payload": h["payload"],
                "score": h.get("rerank_score", h.get("rrf", 0)),
                "highlights": key_sentence_spans(req.question, h["text"] or ""),
            }
            for h in hits
        ],
    }


def _pack_evidence(hits: list[dict], question: str = "",
                   answer: str = "") -> list[dict]:
    out = []
    for i, h in enumerate(hits):
        text = (h.get("text") or "")[:600]
        out.append({
            "index": i + 1, "id": h["id"], "text": text,
            "score": round(float(h.get("rerank_score", h.get("rrf", 0)) or 0), 4),
            "payload": h["payload"],
            # Deterministic literal-overlap key sentences; [] = no highlight.
            "highlights": key_sentence_spans(question, text, answer),
        })
    return out



def _assess_facts(answer, safe_hits, original_hits):
    """M5-1: parse+validate the fact-grading block. Quotes are checked
    against the prompt-visible (post-gate) evidence text the model saw;
    source_hash pins the original pre-gate text, block_id comes from
    chunk_block_mappings. Failure to assess is recorded in the result,
    never silent and never masks the answer."""
    try:
        original_by_id = {str(h.get("id")): h for h in original_hits}
        block_map = {}
        try:
            block_map = _store().block_ids_for_units(
                [h.get("id") for h in safe_hits])
        except Exception:
            log.exception("block_ids_for_units failed; facts will record "
                          "missing_block_id")
        evidence = []
        for h in safe_hits:
            payload = dict(h.get("payload") or {})
            original = original_by_id.get(str(h.get("id")), h)
            blocks = block_map.get(str(h.get("id"))) or []
            source_hash = hashlib.sha256(
                (original.get("text") or "").encode("utf-8")).hexdigest()
            block_id = blocks[0] if blocks else ""
            block_id_source = "chunk_block_mappings" if blocks else ""
            if not block_id and str(h.get("id") or "").startswith("table:"):
                # Table objects have no content block; derive a stable
                # block identity from version+table+source hash (same
                # construction as blocks.block_id) and label its source.
                version_id = payload.get("version_id") or ""
                if version_id:
                    raw = json.dumps(
                        [str(version_id),
                         {"table_id": str(h.get("id"))[6:],
                          "sheet_name": payload.get("sheet_name") or "",
                          "cell_range": payload.get("cell_range") or ""},
                         source_hash],
                        sort_keys=True, ensure_ascii=False,
                        separators=(",", ":"))
                    block_id = "blk_" + hashlib.sha256(
                        raw.encode("utf-8")).hexdigest()[:40]
                    block_id_source = "derived_table"
            evidence.append({
                "id": h.get("id"), "text": h.get("text") or "",
                "payload": payload,
                "block_id": block_id,
                "block_id_source": block_id_source,
                "source_hash": source_hash,
            })
        result = assess_answer_facts(answer, evidence)
        result["prompt_version"] = PROMPT_VERSION
        return result
    except Exception as exc:  # noqa: BLE001 - recorded, not silent
        log.exception("fact assessment failed")
        return {"schema": "fea-m5-1-v1", "facts": [],
                "parse_errors": [f"assessment_failed:{exc}"],
                "invalid_facts": [],
                "quote_substring_check": {"checked": 0, "passed": 0,
                                          "rate": None},
                "distribution": None, "prompt_version": PROMPT_VERSION}


def _signal_gate_for(question, hits, safe_hits, execution):
    cfg = load_config()
    signals = compute_signals(question, hits, execution, safe_hits)
    return signals, signal_gate(
        signals, cfg.get("reranker", {}).get("model_name"))


def _chat_verification(hits, safe_hits, sec_audit, llm, cfg):
    """M4-0 T2 state 1 (Final selected, pre-gate) + gate outcome; states
    2-4 come from llm.last_verification. Digests/counts only."""
    return {
        "final_selected_unit_ids": [h.get("id") for h in hits],
        "gate": {
            "blocked_count": sec_audit.get("blocked_count"),
            "redacted_count": sec_audit.get("redacted_count"),
            "cloud_outbound": sec_audit.get("cloud_outbound"),
            "safe_unit_ids": [h.get("id") for h in safe_hits],
        },
        "model": cfg.get("name"),
        "provider_key": cfg.get("key"),
        "llm": getattr(llm, "last_verification", None),
    }

@app.post("/api/v1/chat")
def chat(req: ChatRequest):
    note_query_start()
    try:
        return _chat_impl(req)
    finally:
        note_query_end()


def _no_model_block(req, hits, safe_hits, sec_audit, cfg):
    """Return (answer, override) when evidence exists but no model may
    read it, else None.  Covers strict-local with a cloud model and
    standard mode where every hit is above cloud-allowed levels."""
    if not hits or safe_hits:
        return None
    if not sec_audit.get("blocked_count"):
        return None
    top = max((float(h.get("rerank_score", h.get("rrf", 0)) or 0)
               for h in hits), default=None)
    strict = req.security_mode == "strict_local"
    answer = no_local_model_answer(len(hits), top, cfg.get("name"),
                                   strict_local=strict)
    override = {"decision": "ABSTAIN", "label": "无本地模型",
                "source": "no_local_model",
                "reason": ("strict_local with cloud model; evidence "
                           "retrieved but not sent" if strict else
                           "all evidence above cloud-allowed levels; "
                           "no local model")}
    return answer, override


def _chat_impl(req: ChatRequest):
    if not model_availability()["deep_available"]:
        raise HTTPException(409, "未配置可用模型（无本地模型、无已配置 Key 的云端模型），深度问答不可用，请使用快速检索或在设置页配置模型")
    _t0 = time.monotonic()
    version = _resolve_query_version(None)
    _recipe, _overrides = _active_recipe()
    r = Retriever(version, overrides=_overrides)
    hits, _cache_info = _cached_retrieve(
        r, _recipe, version, mode="deep", question=req.question,
        top_k=req.top_k, extension=req.extension,
        allowed_levels=[req.sensitivity.upper()] if req.sensitivity else None,
        security_mode=req.security_mode)
    llm, cfg = get_llm(security_mode=req.security_mode)
    safe_hits, sec_audit = apply_security_gate(hits, cfg, security_mode=req.security_mode)
    _signals, _gate = _signal_gate_for(req.question, hits, safe_hits,
                                        getattr(r, "last_execution", None))
    _blocked = _no_model_block(req, hits, safe_hits, sec_audit, cfg)
    llm_called = not _gate["forced_abstain"] and _blocked is None
    try:
        if _blocked is not None:
            answer = _blocked[0]
        else:
            answer = (llm.chat(req.question, safe_hits) if llm_called
                      else abstention_answer())
    except Exception as exc:  # noqa: BLE001
        answer = (f"（模型调用失败：{exc}）\n已检索到 {len(safe_hits)} 个允许发送的证据片段，"
                  f"可在“模型配置”页检查 Base URL / API Key / 模型名后重试。")
    # Evidence is shown locally even when it may not leave the machine.
    _shown_hits = hits if _blocked is not None else safe_hits
    evidence = _pack_evidence(_shown_hits, req.question, answer)
    fact_assessment = _assess_facts(answer, _shown_hits, hits)
    decision = reconcile_decision(
        answer, _signals, _gate, fact_assessment, llm_called=llm_called,
        override=_blocked[1] if _blocked else None)
    fact_assessment["decision"] = decision
    chat_id = _store().save_chat(req.question, answer, evidence, cfg["name"], security_mode=req.security_mode, fact_assessment=fact_assessment)
    model_failed = answer.startswith("（模型调用失败")
    trace_id = _save_trace(
        "chat", req.question, "partial_success" if model_failed else "success",
        version, safe_hits, plan=classify_query(req.question),
        retrieval=getattr(r, "last_trace", None), sec_audit=sec_audit,
        model=cfg["name"], model_params={"temperature": cfg.get("temperature"),
        "max_tokens": cfg.get("max_tokens"),
        "prompt_version": PROMPT_VERSION},
        fact_assessment=fact_assessment,
        truncated=bool(getattr(llm, "last_truncated", False)),
        error_category="model_error" if model_failed else None,
        execution=getattr(r, "last_execution", None),
        chat_verification=_chat_verification(hits, safe_hits, sec_audit,
                                             llm, cfg),
        finish_reason=getattr(llm, "last_finish_reason", None),
        duration_ms=int((time.monotonic() - _t0) * 1000), chat_id=chat_id)
    return {
        "trace_id": trace_id,
        "chat_id": chat_id,
        "question": req.question,
        "answer": answer,
        "fact_assessment": fact_assessment,
        "decision": decision,
        "evidence": evidence,
        "model": cfg["name"],
        "security_audit": sec_audit,
        "index_version": version,
        "retrieval_cache": _cache_info,
        # Contract item 10 (child A): llm.chat sets last_truncated on 8192 truncation.
        "truncated": bool(getattr(llm, "last_truncated", False)),
    }


def _llm_stream_rounds(stream_fn, question, safe_hits):
    """Drive llm.stream_events (contract item 9), handling retry items.

    Yields dicts: {"kind": "token", "delta": ...} /
    {"kind": "thinking", "chars": ...} /
    {"kind": "retry", "round": N, "reason": "length"} /
    {"kind": "finish", "truncated": bool, "answer": str}.
    On a {"type": "retry"} item the per-round chunk buffer is reset
    (chunks = []), so the final answer contains ONLY the last round's
    content. Never yields reasoning-draft text as a token.
    """
    chunks: list[str] = []
    reasoning_chars = 0
    truncated = False
    for item in stream_fn(question, safe_hits):
        itype = item.get("type")
        if itype == "reasoning":
            reasoning_chars += len(item.get("delta") or "")
            yield {"kind": "thinking", "chars": reasoning_chars}
        elif itype == "token":
            tok = item.get("delta") or ""
            chunks.append(tok)
            yield {"kind": "token", "delta": tok}
        elif itype == "retry":
            chunks = []
            yield {"kind": "retry", "round": item.get("round", 2),
                   "reason": item.get("reason", "length")}
        elif itype == "finish":
            truncated = item.get("reason") == "length"
    yield {"kind": "finish", "truncated": truncated, "answer": "".join(chunks)}


class _GateAbstain(Exception):
    """M5-2 signal-gate abstention: skip LLM streaming, keep answer."""


@app.post("/api/v1/chat/stream")
async def chat_stream(req: ChatRequest, request: Request):
    """SSE stream. B1 backend cancel layers: client disconnect sets a
    cancel event; the producer thread stops between stages/tokens,
    closes the upstream LLM stream (httpx response closed via generator
    close), and writes exactly one Trace with status=cancelled."""
    if not model_availability()["deep_available"]:
        raise HTTPException(409, "未配置可用模型（无本地模型、无已配置 Key 的云端模型），深度问答不可用，请使用快速检索或在设置页配置模型")
    version = _resolve_query_version(None)
    import asyncio
    import queue as _queue
    cancel = threading.Event()
    q: _queue.Queue = _queue.Queue()  # unbounded: producer must finish+save even if client drops

    def emit(obj):
        q.put(obj)

    def producer():
        note_query_start()
        _t0 = time.monotonic()
        hits, safe_hits, sec_audit, evidence = [], [], {}, []
        _cache_info = {"hit": False}
        plan = None; r = None; llm = None; cfg = {}
        partial = ""
        finalized = False

        def finalize_cancelled():
            nonlocal finalized
            if finalized:
                return
            finalized = True
            _save_trace(
                "chat_stream", req.question, "cancelled", version, safe_hits,
                plan=plan, retrieval=getattr(r, "last_trace", None),
                execution=getattr(r, "last_execution", None),
                chat_verification=(_chat_verification(hits, safe_hits, sec_audit, llm, cfg)
                                   if llm is not None else None),
                sec_audit=sec_audit or None,
                model=cfg.get("name"), error_category="user_cancelled",
                error=f"client disconnected; partial_answer_chars={len(partial)}",
                duration_ms=int((time.monotonic() - _t0) * 1000))

        try:
            plan = classify_query(req.question)
            emit({"stage": "analyze", "protocol": 1, "boot_id": BOOT_ID,
                  "message": f"正在分析检索策略（{plan['task_type']}）…", "plan": plan})
            _recipe, _overrides = _active_recipe()
            r = Retriever(version, overrides=_overrides)
            emit({"stage": "retrieve",
                  "message": "正在执行混合检索（BM25 + BGE-M3 + Cross-Encoder 重排）…"})
            hits, _cache_info = _cached_retrieve(
                r, _recipe, version, mode="deep", question=req.question,
                top_k=req.top_k, extension=req.extension,
                allowed_levels=[req.sensitivity.upper()] if req.sensitivity else None,
                security_mode=req.security_mode)
            if cancel.is_set():
                finalize_cancelled(); return
            llm, cfg = get_llm(security_mode=req.security_mode)
            safe_hits, sec_audit = apply_security_gate(
                hits, cfg, security_mode=req.security_mode)
            if sec_audit.get("blocked_count", 0) > 0:
                emit({"stage": "security",
                      "message": f"安全闸门已拦截 {sec_audit['blocked_count']} 条受保护证据（保留 {len(safe_hits)} 条可出站证据）",
                      "security_audit": sec_audit})
            _blocked = _no_model_block(req, hits, safe_hits, sec_audit, cfg)
            evidence = _pack_evidence(
                hits if _blocked is not None else safe_hits, req.question)
            emit({"stage": "evidence",
                  "message": (f"已检索到 {len(evidence)} 条证据，但无本地模型可生成回答"
                              if _blocked is not None else
                              f"已整理 {len(evidence)} 条可溯源证据，正在连接 {cfg['name']}…"),
                  "evidence": evidence, "security_audit": sec_audit,
                  "retrieval_cache": _cache_info})
            if cancel.is_set():
                finalize_cancelled(); return
            _signals, _gate = _signal_gate_for(
                req.question, hits, safe_hits,
                getattr(r, "last_execution", None))
            llm_called = not _gate["forced_abstain"] and _blocked is None
            emit({"stage": "llm", "message": f"正在调用 {cfg['name']} 生成回答…"
                  if llm_called else
                  "无本地模型，未调用云端模型…" if _blocked is not None else
                  "候选证据相关性极低，按拒答校准门禁直接拒答…"})
            chunks: list[str] = []
            last_reported_reasoning = 0
            truncated = False
            answer = ""
            try:
                if not llm_called:
                    answer = _blocked[0] if _blocked is not None \
                        else abstention_answer()
                    emit({"stage": "token", "delta": answer})
                    raise _GateAbstain
                stream_fn = getattr(llm, "stream_events", None)
                if callable(stream_fn):
                    rounds = _llm_stream_rounds(stream_fn, req.question, safe_hits)
                    try:
                        for sev in rounds:
                            if cancel.is_set():
                                rounds.close()  # closes upstream httpx stream
                                partial = "".join(chunks)
                                finalize_cancelled(); return
                            kind = sev["kind"]
                            if kind == "thinking":
                                reasoning_chars = sev["chars"]
                                if last_reported_reasoning == 0 or (reasoning_chars - last_reported_reasoning) >= 120:
                                    last_reported_reasoning = reasoning_chars
                                    emit({"stage": "thinking", "chars": reasoning_chars,
                                          "message": f"{cfg['name']} 正在深度推理（已思考 {reasoning_chars} 字）…"})
                            elif kind == "token":
                                chunks.append(sev["delta"]); partial = "".join(chunks)
                                emit({"stage": "token", "delta": sev["delta"]})
                            elif kind == "retry":
                                chunks = []; partial = ""
                                emit({"stage": "retry", "round": sev["round"],
                                      "reason": sev["reason"],
                                      "message": "回答过长，正在重新生成…"})
                            elif kind == "finish":
                                truncated = sev["truncated"]; answer = sev["answer"]
                    finally:
                        rounds.close()
                else:
                    for tok in llm.stream_chat(req.question, safe_hits):
                        if cancel.is_set():
                            partial = "".join(chunks)
                            finalize_cancelled(); return
                        chunks.append(tok); partial = "".join(chunks)
                        emit({"stage": "token", "delta": tok})
                    answer = "".join(chunks)
                if cancel.is_set():
                    partial = answer or partial
                    finalize_cancelled(); return
                if not answer.strip():
                    answer = "模型未返回有效文本。"
            except _GateAbstain:
                pass  # answer already set by the signal gate
            except Exception as exc:  # noqa: BLE001
                if cancel.is_set():
                    finalize_cancelled(); return
                answer = (f"（模型调用失败：{exc}）\n已检索到 {len(evidence)} 个证据片段，"
                          f"请在“模型配置”页检查配置后重试。")
            _shown_hits = hits if _blocked is not None else safe_hits
            evidence = _pack_evidence(_shown_hits, req.question, answer)
            fact_assessment = _assess_facts(answer, _shown_hits, hits)
            decision = reconcile_decision(
                answer, _signals, _gate, fact_assessment,
                llm_called=llm_called,
                override=_blocked[1] if _blocked else None)
            fact_assessment["decision"] = decision
            chat_id = _store().save_chat(req.question, answer, evidence,
                                         cfg["name"], security_mode=req.security_mode,
                                         fact_assessment=fact_assessment)
            model_failed = answer.startswith("（模型调用失败")
            trace_id = _save_trace(
                "chat_stream", req.question,
                "partial_success" if model_failed else "success", version, safe_hits,
                plan=plan, retrieval=getattr(r, "last_trace", None),
                execution=getattr(r, "last_execution", None),
                chat_verification=_chat_verification(hits, safe_hits, sec_audit, llm, cfg),
                finish_reason=getattr(llm, "last_finish_reason", None),
                sec_audit=sec_audit, model=cfg["name"], truncated=truncated,
                model_params={"temperature": cfg.get("temperature"),
                              "max_tokens": cfg.get("max_tokens"),
                              "prompt_version": PROMPT_VERSION},
                fact_assessment=fact_assessment,
                error_category="model_error" if model_failed else None,
                duration_ms=int((time.monotonic() - _t0) * 1000), chat_id=chat_id)
            finalized = True
            emit({"stage": "done", "trace_id": trace_id, "chat_id": chat_id, "answer": answer,
                  "fact_assessment": fact_assessment, "decision": decision,
                  "evidence": evidence, "model": cfg["name"],
                  "security_audit": sec_audit, "truncated": truncated,
                  "retrieval_cache": _cache_info,
                  "index_version": version,
                  "duration_ms": int((time.monotonic() - _t0) * 1000)})
        except Exception as exc:  # noqa: BLE001
            if cancel.is_set():
                finalize_cancelled(); return
            finalized = True
            emit({"stage": "error", "code": "server_error", "message": str(exc)})
        finally:
            note_query_end()
            q.put(None)

    threading.Thread(target=producer, daemon=True,
                     name="chat-stream-producer").start()

    async def gen():
        # Heartbeat as a real data event every 5s (comment lines alone
        # did not stop iPad Safari dropping the fetch, 2026-12-23 21:40
        # incident: evidence arrived, then Load failed at 172s, answer
        # never saved). Do NOT poll request.is_disconnected() and do
        # NOT cancel the producer on disconnect: it finishes, saves
        # chat+trace to history, and the frontend recovers the answer
        # from history if the stream died. Single-user system; a user
        # cancel therefore still completes in the background.
        last_beat = time.monotonic()
        while True:
            try:
                item = q.get_nowait()
            except _queue.Empty:
                if time.monotonic() - last_beat >= 5:
                    last_beat = time.monotonic()
                    yield 'data: {"stage": "heartbeat"}\n\n'
                await asyncio.sleep(0.05)
                continue
            if item is None:
                return
            last_beat = time.monotonic()
            yield "data: " + json.dumps(item, ensure_ascii=False) + "\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})


@app.get("/api/v1/traces/{trace_id}")
def get_trace(trace_id: str):
    row = _store().get_trace(trace_id)
    if not row:
        raise HTTPException(404, "Trace 不存在")
    return {k: (str(v) if k in ("trace_id", "chat_id") and v else v) for k, v in row.items()}


@app.get("/api/v1/documents/{doc_id}/evidence")
def document_evidence(doc_id: str):
    res = _store().document_evidence(doc_id)
    if not res:
        raise HTTPException(404, "文档不存在")
    return res


@app.get("/api/v1/documents/{doc_id}/associations")
def document_associations(doc_id: str,
                          limit: int = Query(10, ge=1, le=20)):
    # M6-0.5 read-only unverified candidates; no DB write, no
    # retrieval/QA impact. Rollback = revert the M6-0.5 commit.
    res = associations_for(doc_id, limit=limit)
    if res is None:
        raise HTTPException(404, "文档不存在")
    return res


# ---------------- Models & Security ----------------
@app.get("/api/v1/models")
def models():
    cfg = load_config()
    llm_cfg = get_llm_config(cfg)
    avail = model_availability(cfg)
    return {
        "active": llm_cfg["key"],
        "is_local_active": avail["active_kind"] == "local",
        "availability": avail,
        "temperature": llm_cfg["temperature"],
        "max_tokens": llm_cfg["max_tokens"],
        "timeout_seconds": llm_cfg["timeout"],
        "providers": mask_providers(llm_cfg["providers"]),
        "embedding": cfg.get("embedding", {}).get("model_name"),
        "reranker": cfg.get("reranker", {}).get("model_name"),
        "security": get_security_config(cfg),
    }


@app.post("/api/v1/models/save")
def models_save(req: ModelSaveRequest):
    try:
        saved = save_llm_config(req.active, req.provider, params=req.params, set_active=bool((req.provider or {}).get("set_active", False)))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"ok": True, "config": {**saved, "providers": mask_providers(saved["providers"]), "api_key": ""}}


@app.post("/api/v1/models/providers")
def models_create_provider(req: ModelSaveRequest):
    try:
        saved = create_provider(req.provider or {}, params=req.params,
                                set_active=bool((req.provider or {}).get("set_active", False)))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"ok": True, "created_key": saved.get("created_key"),
            "config": {**saved, "providers": mask_providers(saved["providers"]), "api_key": ""}}


@app.delete("/api/v1/models/providers/{key}")
def models_delete_provider(key: str):
    try:
        saved = delete_provider(key)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"ok": True,
            "config": {**saved, "providers": mask_providers(saved["providers"]), "api_key": ""}}


@app.post("/api/v1/models/active")
def models_set_active(req: ModelSaveRequest):
    try:
        saved = set_active_provider(req.active)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"ok": True,
            "config": {**saved, "providers": mask_providers(saved["providers"]), "api_key": ""}}


@app.post("/api/v1/models/security")
def models_security(req: SecuritySaveRequest):
    sec = save_security_config(req.cloud_allowed_levels, req.redact_pii)
    return {"ok": True, "security": sec}


@app.post("/api/v1/models/test")
def models_test(req: ModelSaveRequest | None = None):
    """Test-before-save: with a candidate config in the body, test that
    candidate WITHOUT writing models.yaml (api_key empty -> saved key).
    With no body, test the currently saved active config (legacy)."""
    try:
        if req is not None and req.active:
            msg = test_candidate(req.active, req.provider or {}, params=req.params)
            return {"ok": True, "message": msg}
        llm, _ = get_llm()
        if not hasattr(llm, "test"):
            return {"ok": True, "message": "Mock 模式：无需外部模型，本地离线联调有效。"}
        return {"ok": True, "message": llm.test()}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"模型测试失败：{exc}")



@app.get("/api/v1/usage-stats")
def get_usage_stats():
    """AI model token consumption aggregated from Trace usage records."""
    return usage_stats(_store())

# ---------------- Evolution v3 (recipes/feedback/diagnosis) ----------------
# Backend only; production retrieval parameters and the answer chain are
# unchanged.  Errors are explicit: 400 bad input, 404 unknown recipe/trace,
# 503 evolution store unavailable -- never silent fallback to fake data.
def _evo_call(fn, *args, **kwargs):
    try:
        return fn(_store(), *args, **kwargs)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except LookupError as exc:
        raise HTTPException(404, str(exc))
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - surfaced, not masked
        log.exception("evolution call failed: %s", getattr(fn, "__name__", fn))
        raise HTTPException(503, f"evolution store unavailable: {exc}")


@app.get("/api/v1/recipes")
def recipes_list():
    recipes = _evo_call(evo.list_recipes)
    return {"recipes": recipes,
            "generated_code_execution_enabled":
                evo.generated_code_execution_enabled()}


@app.get("/api/v1/recipes/{recipe_id}")
def recipe_detail(recipe_id: str, version: str | None = None):
    recipe = _evo_call(evo.get_recipe, recipe_id, version)
    if not recipe:
        raise HTTPException(404, "检索方案不存在")
    recipe["feedback_stats"] = _evo_call(
        evo.get_feedback_stats, recipe_id, recipe["version"])
    return recipe


@app.get("/api/v1/recipe-feedback/stats-by-recipe")
def recipe_feedback_stats_by_recipe():
    return _evo_call(evo.feedback_stats_by_recipe)


@app.post("/api/v1/recipe-feedback")
def recipe_feedback(req: RecipeFeedbackRequest):
    saved = _evo_call(evo.save_feedback, req.model_dump())
    return {"ok": True, "feedback": saved}


@app.post("/api/v1/recipes/select")
def recipes_select(req: RecipeSelectRequest):
    qtype = req.question_type or evo.classify_question_type(
        req.question or "")
    return _evo_call(
        evo.select_recipe_db, question_type=qtype,
        manual_recipe_id=req.manual_recipe_id,
        exploration_rate=req.exploration_rate,
        request_id=req.request_id or request_id_var.get(),
        set_as_default=req.set_as_default)


@app.post("/api/v1/recipes/{recipe_id}/enable")
def recipe_enable(recipe_id: str, version: str | None = None):
    return _evo_call(evo.set_recipe_runtime_status, recipe_id,
                     "AVAILABLE", version)


@app.post("/api/v1/recipes/{recipe_id}/disable")
def recipe_disable(recipe_id: str, version: str | None = None):
    return _evo_call(evo.set_recipe_runtime_status, recipe_id,
                     "DISABLED", version)


@app.get("/api/v1/recipes/{recipe_id}/evaluations")
def recipe_evaluations(recipe_id: str,
                       limit: int = Query(50, ge=1, le=200)):
    return {"evaluations": _evo_call(evo.list_evaluations, recipe_id, limit)}


@app.post("/api/v1/evolution/diagnose")
def evolution_diagnose(req: EvolutionDiagnoseRequest):
    try:
        current = _store().get_active_index_version()
    except Exception:  # noqa: BLE001 - diagnosis still runs, noted in log
        log.exception("diagnose: active index version unreadable")
        current = None
    return _evo_call(evo.diagnose, limit=req.limit,
                     current_index_version=current)


@app.post("/api/v1/evolution/generate")
def evolution_generate(req: EvolutionGenerateRequest):
    diagnosis = req.diagnosis
    if req.diagnose_first and diagnosis is None:
        diagnosis = _evo_call(evo.diagnose, limit=100)
    cfg = load_config()
    return _evo_call(
        evo.generate_candidate, diagnosis=diagnosis, variant=req.variant,
        category=req.category,
        base_config=_evo_call(evo.effective_baseline_config,
                              cfg.get("retrieval", {})))


@app.post("/api/v1/evolution/replay")
def evolution_replay(req: EvolutionReplayRequest):
    cand = req.candidate_recipe_id or req.recipe_id
    if not cand:
        cands = [r for r in _evo_call(evo.list_recipes)
                 if r.get("lifecycle") == "EXPERIMENTAL"]
        if not cands:
            raise HTTPException(400, "尚无候选检索方案，请先生成候选再历史回放")
        cand = cands[-1]["recipe_id"]
    return _evo_call(evo.run_replay,
                     candidate_recipe_id=cand,
                     candidate_version=req.candidate_version,
                     limit=req.limit, kind=req.kind)


@app.get("/api/v1/evolution/knowledge")
def evolution_knowledge(entry_type: str | None = None,
                        limit: int = Query(100, ge=1, le=500)):
    return {"knowledge": _evo_call(evo.list_knowledge,
                                   entry_type=entry_type, limit=limit)}


@app.get("/api/v1/evolution/status")
def evolution_status():
    return _evo_call(evo.evolution_status)


@app.post("/api/v1/evolution/enable")
def evolution_enable():
    base = _evo_call(evo.current_baseline)
    if not base:
        raise HTTPException(404, "基线不存在")
    return _evo_call(evo.set_recipe_runtime_status,
                     base["recipe_id"], "AVAILABLE", base["version"])


@app.post("/api/v1/evolution/disable")
def evolution_disable():
    # Disable = end trial, default pointer back to current baseline.
    return _evo_call(evo.rollback_to_baseline)


@app.post("/api/v1/evolution/rollback")
def evolution_rollback():
    # End trial: back to the current baseline (single way back).
    return _evo_call(evo.rollback_to_baseline)



@app.get("/api/v1/evolution/param-specs")
def evolution_param_specs():
    cfg = load_config()
    return evo.param_specs(_evo_call(
        evo.effective_baseline_config, cfg.get("retrieval", {})))


@app.post("/api/v1/recipes/manual")
def recipe_manual_create(req: ManualRecipeRequest):
    cfg = load_config()
    return _evo_call(evo.create_manual_candidate, name=req.name,
                     params=req.params,
                     base_config=_evo_call(
                         evo.effective_baseline_config,
                         cfg.get("retrieval", {})))


_PROVIDER_DISPLAY = {"deepseek": "DeepSeek", "nvidia": "NVIDIA",
                     "custom": "Azure", "openai": "OpenAI",
                     "ollama": "Ollama"}


def _ai_providers(cfg):
    llm = cfg.get("llm", {}) or {}
    out = []
    for key, entry in (llm.get("providers", {}) or {}).items():
        entry = entry or {}
        if key == "mock":
            continue
        if not (str(entry.get("api_key") or "").strip()
                and str(entry.get("base_url") or "").strip()
                and str(entry.get("model") or "").strip()):
            continue
        display = _PROVIDER_DISPLAY.get(key) or str(entry.get("name") or key)
        out.append({"key": key, "display": display,
                    "name": entry.get("name") or display,
                    "model": entry.get("model"),
                    "active": llm.get("active") == key, "_entry": entry})
    return out


@app.get("/api/v1/evolution/ai-models")
def evolution_ai_models():
    cfg = load_config()
    return {"models": [{k: v for k, v in m.items() if k != "_entry"}
                        for m in _ai_providers(cfg)]}


@app.post("/api/v1/evolution/ai-generate")
def evolution_ai_generate(req: AiRecipeRequest):
    import json as _json
    import re as _re
    cfg = load_config()
    providers = {m["key"]: m for m in _ai_providers(cfg)}
    keys = [k for k in (req.provider_keys or []) if k in providers]
    if not keys:
        raise HTTPException(400, "请至少勾选一个已配置密钥的模型")
    _base_cfg = _evo_call(evo.effective_baseline_config,
                          cfg.get("retrieval", {}))
    specs = evo.param_specs(_base_cfg)
    try:
        stats = _evo_call(evo.feedback_stats_by_recipe)
    except Exception:
        stats = {}
    prompt = (
        "你是检索系统参数顾问。系统：PostgreSQL+Qdrant+BGE-M3向量+BM25+"
        "Cross-Encoder重排，CPU无独显，重排60片段约60-170秒。"
        "硬约束：禁止重新向量化，只能调整下列查询时参数。\n"
        "参数规格：" + _json.dumps(specs["params"], ensure_ascii=False)
        + "\n当前反馈统计：" + _json.dumps(stats, ensure_ascii=False,
                                            default=str)[:3000]
        + "\n请只输出JSON，不要任何其它文字，格式："
          '{"params": {"<key>": <整数>}, "reason": "<中文理由>"}。'
          "params只包含建议修改的参数，值必须在范围内。")
    results = []
    for key in keys:
        m = providers[key]
        entry = m["_entry"]
        llm_cfg = {"key": key, "name": entry.get("name"),
                   "base_url": entry.get("base_url"),
                   "api_key": entry.get("api_key"),
                   "model": entry.get("model"), "timeout": 180}
        try:
            client = OpenAICompatibleLLM(llm_cfg)
            body = client._build_body(
                [{"role": "user", "content": prompt}], 2048, 0.2, False)
            data = client._call(body)
            text = _extract_content(data["choices"][0]["message"])
            mm = _re.search(r"\{.*\}", text, _re.S)
            if not mm:
                raise ValueError("模型未返回JSON：" + text[:200])
            parsed = _json.loads(mm.group(0))
            out = _evo_call(
                evo.create_ai_candidate, display_prefix=m["display"],
                params=parsed.get("params") or {},
                reason=parsed.get("reason") or "",
                generator_model=f"{m['display']}/{entry.get('model')}",
                base_config=_base_cfg)
            results.append({"provider": key, "display": m["display"],
                            "ok": True, "name": out.get("name"),
                            "recipe_id": out.get("recipe_id"),
                            "variant": out.get("variant"),
                            "reason": out.get("reason")})
        except Exception as exc:
            results.append({"provider": key, "display": m["display"],
                            "ok": False, "error": str(exc)[:400]})
    return {"ai": True, "results": results, "requires_reembedding": False}


@app.post("/api/v1/recipes/{recipe_id}/activate")
def recipe_activate(recipe_id: str):
    """Enable = start a trial: subsequent questions use this recipe,
    ratings are attributed to it, rollback to baseline anytime."""
    out = _evo_call(evo.select_recipe_db, manual_recipe_id=recipe_id,
                    set_as_default=True)
    _rec = _evo_call(evo.get_recipe, recipe_id)
    out["trial"] = bool(_rec) and _rec.get("lifecycle") != "FROZEN_BASELINE"
    out["message"] = ("试用已开始：后续问答使用该方案，评分按该方案统计；"
                      "结束试用即回基线，满意可设为基线。")
    return out


@app.post("/api/v1/recipes/{recipe_id}/promote-baseline")
def recipe_promote_baseline(recipe_id: str, version: str | None = None):
    """Owner-confirmed promotion: trial in effect -> long-term baseline."""
    return _evo_call(evo.promote_to_baseline, recipe_id, version)


@app.delete("/api/v1/recipes/{recipe_id}")
def recipe_delete(recipe_id: str, version: str | None = None):
    return _evo_call(evo.delete_recipe, recipe_id, version)


# ---------------- History ----------------
def _decision_of(answer):
    a=str(answer or "")
    for k in ("充分回答","部分回答","不足拒答","无本地模型"):
        if f"【决策：{k}】" in a[:200]: return k
    return None

@app.get("/api/v1/history")
def history(limit: int = Query(100, ge=1, le=500), q: str = "",
            offset: int = Query(0, ge=0), decision: str = "",
            rated: str = "", satisfaction: int = 0, day: str = "",
            recipe_id: str = "", recipe_version: str = "",
            factual: str = "", evidence: str = "", model: str = ""):
    s = _store()
    if any([decision, rated, satisfaction, day, recipe_id, factual, evidence, model]):
        # Drill-down from history-analysis charts: same caliber as stats.
        dec_case = ("CASE WHEN left(cm.answer,200) LIKE '%%【决策：充分回答】%%'"
                    " THEN '充分回答' WHEN left(cm.answer,200) LIKE '%%【决策：部分回答】%%'"
                    " THEN '部分回答' WHEN left(cm.answer,200) LIKE '%%【决策：不足拒答】%%'"
                    " THEN '不足拒答' WHEN left(cm.answer,200) LIKE '%%【决策：无本地模型】%%'"
                    " THEN '无本地模型' ELSE '未声明' END")
        where, params = ["1=1"], []
        if q.strip():
            where.append("(cm.question ILIKE %s OR cm.answer ILIKE %s)")
            params += [f"%{q.strip()}%"] * 2
        if decision:
            where.append(f"{dec_case} = %s"); params.append(decision)
        if rated == "rated":
            where.append("rf.id IS NOT NULL")
        elif rated == "unrated":
            where.append("rf.id IS NULL")
        if satisfaction:
            where.append("rf.satisfaction = %s"); params.append(satisfaction)
        if day:
            where.append("(cm.created_at AT TIME ZONE 'Asia/Shanghai')::date = %s::date")
            params.append(day)
        if recipe_id:
            if recipe_id == "__unknown__":
                where.append("(rf.recipe_id IS NULL)")
            else:
                where.append("rf.recipe_id = %s"); params.append(recipe_id)
        if recipe_version:
            where.append("rf.recipe_version = %s"); params.append(recipe_version)
        if factual:
            where.append("rf.factual = %s"); params.append(factual)
        if evidence:
            where.append("rf.evidence = %s"); params.append(evidence)
        if model:
            if model == "未记录":
                where.append("(cm.model IS NULL OR btrim(cm.model) = '')")
            else:
                where.append("cm.model = %s"); params.append(model)
        sql_from = (" FROM chat_messages cm LEFT JOIN recipe_feedback rf"
                    " ON rf.chat_id = cm.id WHERE " + " AND ".join(where))
        with s.connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT count(*) AS n" + sql_from, params)
            total = int(cur.fetchone()["n"])
            cur.execute(
                "SELECT cm.id::text AS id, cm.question, cm.model, cm.created_at,"
                " jsonb_array_length(cm.evidence) AS evidence_count,"
                f" {dec_case} AS decision, rf.satisfaction, rf.factual,"
                " rf.evidence AS evidence_rating, rf.recipe_id, rf.recipe_version,"
                " (rf.id IS NOT NULL) AS rated" + sql_from +
                " ORDER BY cm.created_at DESC LIMIT %s OFFSET %s",
                params + [limit, offset])
            chats = [dict(r) for r in cur.fetchall()]
        return {"chats": chats, "total": total}
    chats = s.list_chats(limit=limit, q=q, offset=offset)
    try:
        fb = evo.get_feedback_by_chat_ids(s, [c.get("id") for c in chats])
    except Exception:
        fb = {}
    answers = {}
    try:
        with s.connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT id::text AS id, left(answer,200) AS head"
                        " FROM chat_messages WHERE id::text = ANY(%s)",
                        ([str(c.get("id")) for c in chats],))
            answers = {r["id"]: r["head"] for r in cur.fetchall()}
    except Exception:
        answers = {}
    for c in chats:
        f = fb.get(str(c.get("id")))
        c["rated"] = bool(f)
        c["satisfaction"] = (f or {}).get("satisfaction")
        c["decision"] = _decision_of(c.get("answer") or answers.get(str(c.get("id"))))
    return {"chats": chats, "total": s.count_chats(q=q)}


@app.get("/api/v1/history/{chat_id}")
def history_one(chat_id: str):
    row = _store().get_chat(chat_id)
    if not row:
        raise HTTPException(404, "记录不存在")
    ev = row.get("evidence")
    if isinstance(ev, str):
        ev = json.loads(ev)
    fb = {}
    try:
        fb = evo.get_feedback_by_chat_ids(_store(), [chat_id]).get(str(chat_id), {})
    except Exception:
        fb = {}
    return {**row, "chat_id": str(row.get("id") or chat_id),
            "rated": bool(fb), "satisfaction": fb.get("satisfaction"),
            "factual": fb.get("factual"), "evidence_rating": fb.get("evidence"),
            "decision": _decision_of(row.get("answer")),
            "evidence": ev}


@app.delete("/api/v1/history/{chat_id}")
def history_delete(chat_id: str):
    _store().delete_chat(chat_id)
    return {"ok": True}


@app.delete("/api/v1/history")
def history_clear():
    _store().clear_chats()
    return {"ok": True}


# ---------------- Offline vector import ----------------
class OfflineVectorImportRequest(BaseModel):
    path: str  # vectors.jsonl path on this machine, or its directory
    manifest_path: str | None = None


@app.get("/api/v1/admin/offline-vectors/status")
def offline_vectors_status():
    from .offline_vectors import cache_stats
    emb = Embedder.instance()
    return cache_stats(_store(), emb.model_name, emb.dimension)


@app.post("/api/v1/admin/offline-vectors/import")
def offline_vectors_import(req: OfflineVectorImportRequest):
    """Import offline vectors.jsonl into the embedding cache.

    Reuse is by text_sha256 (same key ingest uses); chunks not covered
    are auto-computed at ingest, so partial offline data is safe.
    """
    from .offline_vectors import import_vectors
    p = Path(req.path)
    if p.is_dir():
        vectors = p / "vectors.jsonl"
        manifest_p = Path(req.manifest_path) if req.manifest_path else p / "manifest.json"
    else:
        vectors = p
        manifest_p = (Path(req.manifest_path) if req.manifest_path
                      else p.parent / "manifest.json")
    manifest = None
    if manifest_p.is_file():
        try:
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise HTTPException(400, f"manifest 解析失败: {exc}")
    emb = Embedder.instance()
    try:
        return import_vectors(_store(), vectors, model_name=emb.model_name,
                              dimension=emb.dimension, manifest=manifest)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))


# ---------------- System backup / factory reset (independent) ----------------
class SystemResetRequest(BaseModel):
    confirm_text: str


class SystemBackupRequest(BaseModel):
    backup_dir: str | None = None


@app.post("/api/v1/admin/backup")
def admin_backup(req: SystemBackupRequest | None = None):
    """Independent manual backup (green button): pg_dump + Qdrant
    snapshots + config copies, verified, deletes nothing.
    backup_dir: owner-chosen absolute folder; default D:\\KnowBaseBackup."""
    from .system_admin import AdminBusy, AdminError, run_backup
    try:
        return run_backup(_store(), QdrantClient(
            url=os.getenv("KNOWBASE_QDRANT", "http://127.0.0.1:6333")),
            backup_root=(req.backup_dir if req else None),
            register_root=bool(req and req.backup_dir))
    except AdminBusy as exc:
        raise HTTPException(409, str(exc))
    except AdminError as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/v1/admin/reset")
def admin_reset(req: SystemResetRequest):
    """Independent factory reset (red button): exact typed confirmation,
    wipes all DB data + model config/keys. Does not auto-backup."""
    from .system_admin import AdminBusy, AdminError, run_reset
    try:
        return run_reset(
            _store(),
            QdrantClient(url=os.getenv("KNOWBASE_QDRANT", "http://127.0.0.1:6333")),
            req.confirm_text,
            worker=get_worker(), query_active_fn=query_active,
            ensure_evolution_fn=evo.ensure_evolution_tables)
    except AdminBusy as exc:
        raise HTTPException(409, str(exc))
    except AdminError as exc:
        raise HTTPException(400, str(exc))


class SystemRestoreRequest(BaseModel):
    backup_name: str | None = None
    confirm_text: str
    backup_path: str | None = None


class SystemInspectBackupRequest(BaseModel):
    backup_path: str


@app.get("/api/v1/admin/backups")
def admin_backups():
    from .system_admin import BACKUP_ROOT, list_backups
    return {"backups": list_backups(),
            "default_backup_dir": str(BACKUP_ROOT)}


@app.post("/api/v1/admin/backups/inspect")
def admin_inspect_backup(req: SystemInspectBackupRequest):
    """Validate a manually specified backup package path (registered or
    not, renamed copies included): manifest + size/SHA256 of every file.
    Read-only; restore still needs the typed confirmation."""
    from .system_admin import AdminError, inspect_backup_path
    try:
        return inspect_backup_path(req.backup_path)
    except AdminError as exc:
        raise HTTPException(400, str(exc))


@app.delete("/api/v1/admin/backups/{backup_name}")
def admin_delete_backup(backup_name: str, backup_path: str | None = None):
    """Delete one manual backup folder (UI confirms first)."""
    from .system_admin import AdminBusy, AdminError, delete_backup
    try:
        return delete_backup(backup_name, backup_path=backup_path)
    except AdminBusy as exc:
        raise HTTPException(409, str(exc))
    except AdminError as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/v1/admin/restore")
def admin_restore(req: SystemRestoreRequest):
    """Restore selected manual backup: DB + vectors + config.
    Exact typed confirmation; code.zip is not auto-applied."""
    from .system_admin import AdminBusy, AdminError, run_restore
    try:
        return run_restore(
            _store(),
            QdrantClient(url=os.getenv("KNOWBASE_QDRANT", "http://127.0.0.1:6333")),
            req.backup_name, req.confirm_text,
            worker=get_worker(), query_active_fn=query_active,
            backup_path=req.backup_path)
    except AdminBusy as exc:
        raise HTTPException(409, str(exc))
    except AdminError as exc:
        raise HTTPException(400, str(exc))
