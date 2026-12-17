"""KnowBase FastAPI application — V1.1 full-featured personal knowledge infrastructure."""
from __future__ import annotations
import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from .config import (
    KNOWBASE_DIR,
    get_llm_config,
    get_primary_root,
    get_security_config,
    get_source_roots,
    load_config,
)
from .db.store import Store
from .ingest import Ingestor
from .llm import (
    apply_security_gate,
    get_llm,
    is_local_endpoint,
    mask_providers,
    save_llm_config,
    save_security_config,
)
from .parsers.router import is_supported
from .retrieval.embedder import Embedder, Reranker
from .retrieval.hybrid import Retriever, classify_query
from .retrieval.qdrant import VectorIndex
from .worker import get_worker


@asynccontextmanager
async def lifespan(_app: FastAPI):
    worker = get_worker()
    worker.start()
    yield
    worker.stop()


app = FastAPI(title="KnowBase API", version="1.1", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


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


class ChatRequest(BaseModel):
    question: str
    top_k: int | None = None
    security_mode: str = "standard"  # standard | strict_local
    extension: str | None = None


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


def _store() -> Store:
    return Store()


def _resolve_root(source_root_name: str | None = None) -> dict:
    roots = get_source_roots()
    if source_root_name:
        for r in roots:
            if r["name"] == source_root_name:
                return r
    return roots[0] if roots else get_primary_root()


@app.get("/")
def root_ui():
    idx = KNOWBASE_DIR / "frontend" / "index.html"
    if idx.is_file():
        return FileResponse(idx)
    return {"service": "KnowBase API", "version": "1.1"}


@app.get("/api/v1/health")
def health():
    roots = get_source_roots()
    out = {
        "api": "ok",
        "postgres": False,
        "qdrant": False,
        "embedder_loaded": Embedder.instance().ready,
        "reranker_loaded": Reranker.instance().ready,
        "worker_running": get_worker().running,
        "archive_available": any(r["available"] for r in roots),
        "roots": roots,
    }
    try:
        s = _store()
        with s.connect() as c, c.cursor() as cur:
            cur.execute("SELECT count(*) AS n FROM documents")
            out["doc_count"] = cur.fetchone()["n"]
            out["postgres"] = True
    except Exception as e:  # noqa: BLE001
        out["postgres_error"] = str(e)
    try:
        out["qdrant_count"] = VectorIndex().count()
        out["qdrant"] = True
    except Exception as e:  # noqa: BLE001
        out["qdrant_error"] = str(e)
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


@app.get("/api/v1/documents/browse")
def browse(path: str = "", source_root: str | None = None):
    root_cfg = _resolve_root(source_root)
    if not root_cfg["available"]:
        raise HTTPException(503, f"源档案 {root_cfg['path']} 当前不可访问，请检查磁盘连接")
    root_path = Path(root_cfg["path"]).resolve()
    base = (root_path / path).resolve()
    if not str(base).startswith(str(root_path)):
        raise HTTPException(400, "路径越界")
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
    lvl = req.sensitivity.upper()
    if not _store().update_document_sensitivity(doc_id, lvl):
        raise HTTPException(404, "文档不存在")
    try:
        VectorIndex().set_document_sensitivity(doc_id, lvl)
    except Exception:
        pass
    return {"ok": True, "document_id": doc_id, "sensitivity": lvl}


@app.post("/api/v1/documents/bulk-sensitivity")
def bulk_sensitivity(req: BulkSensitivityRequest):
    lvl = req.sensitivity.upper()
    if lvl not in ("L1", "L2", "L3"):
        raise HTTPException(400, "sensitivity 必须为 L1 / L2 / L3")
    s = _store()
    vi = VectorIndex()
    updated = 0
    for did in req.document_ids:
        if s.update_document_sensitivity(did, lvl):
            updated += 1
            try:
                vi.set_document_sensitivity(did, lvl)
            except Exception:
                pass
    return {"ok": True, "updated": updated, "sensitivity": lvl}


@app.delete("/api/v1/documents/{doc_id}")
def delete_document_index(doc_id: str):
    """Remove document from PG & Qdrant index only (never touches original archive file)."""
    try:
        VectorIndex().delete_by_document(doc_id)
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
    root_path = Path(root_cfg["path"]).resolve()
    rel = req.relative_path.strip().lstrip("/\\").replace("\\", "/")
    target = (root_path / rel).resolve()
    if not str(target).startswith(str(root_path)):
        raise HTTPException(400, "路径越界：必须在归档根目录内")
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
            job_ids = [
                s.enqueue_job(
                    source_root=root_cfg["name"],
                    relative_path=rp.strip().lstrip("/\\").replace("\\", "/"),
                    stage="reindex" if req.force else "queued",
                )
                for rp in req.relative_paths
            ]
            return {"queued": len(job_ids), "job_ids": job_ids}
        ingestor = Ingestor()
        if not root_cfg["available"]:
            raise HTTPException(503, f"源档案 {root_cfg['path']} 不可访问")
        root_path = Path(root_cfg["path"]).resolve()
        results = []
        for rp in req.relative_paths:
            rel = rp.strip().lstrip("/\\").replace("\\", "/")
            p = (root_path / rel).resolve()
            if str(p).startswith(str(root_path)) and p.is_file():
                results.append({"file": rel, **ingestor.ingest_file(p, relative_path=rel, source_root=root_cfg["name"], force=req.force)})
        return {"ingested": len(results), "results": results}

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
def jobs(limit: int = Query(80, ge=1, le=300)):
    return _store().list_jobs(limit=limit)


@app.post("/api/v1/jobs/{job_id}/retry")
def retry_job(job_id: str):
    if not _store().retry_job(job_id):
        raise HTTPException(404, "仅 failed 状态的任务可重试")
    return {"ok": True, "job_id": job_id}


@app.post("/api/v1/jobs/retry-all-failed")
def retry_all_failed():
    with _store().connect() as c, c.cursor() as cur:
        cur.execute("""
            UPDATE ingestion_jobs
            SET status='queued', stage='queued', next_retry_at=NULL, updated_at=now()
            WHERE status='failed'
        """)
        return {"ok": True, "retried": cur.rowcount}


# ---------------- Search, Citations & Chat ----------------
@app.get("/api/v1/citations/{unit_id}")
def get_citation(unit_id: str):
    res = _store().get_citation(unit_id)
    if not res:
        raise HTTPException(404, "引用证据不存在")
    return res


@app.post("/api/v1/search")
def search(req: SearchRequest):
    r = Retriever()
    allowed = [req.sensitivity.upper()] if req.sensitivity else None
    hits = r.search(
        req.question,
        top_k=req.top_k,
        allowed_levels=allowed,
        extension=req.extension,
        only_tables=req.only_tables,
    )
    return {
        "query": req.question,
        "plan": classify_query(req.question),
        "results": [
            {
                "id": h["id"],
                "text": h["text"],
                "payload": h["payload"],
                "score": h.get("rerank_score", h.get("rrf", 0)),
            }
            for h in hits
        ],
    }


def _pack_evidence(hits: list[dict]) -> list[dict]:
    return [
        {
            "index": i + 1,
            "id": h["id"],
            "text": (h.get("text") or "")[:600],
            "score": round(float(h.get("rerank_score", h.get("rrf", 0)) or 0), 4),
            "payload": h["payload"],
        }
        for i, h in enumerate(hits)
    ]


@app.post("/api/v1/chat")
def chat(req: ChatRequest):
    r = Retriever()
    hits = r.search(req.question, top_k=req.top_k, extension=req.extension)
    llm, cfg = get_llm()
    safe_hits, sec_audit = apply_security_gate(hits, cfg, security_mode=req.security_mode)
    try:
        answer = llm.chat(req.question, safe_hits)
    except Exception as exc:  # noqa: BLE001
        answer = (f"（模型调用失败：{exc}）\n已检索到 {len(safe_hits)} 个允许发送的证据片段，"
                  f"可在“模型配置”页检查 Base URL / API Key / 模型名后重试。")
    evidence = _pack_evidence(safe_hits)
    _store().save_chat(req.question, answer, evidence, cfg["name"], security_mode=req.security_mode)
    return {
        "question": req.question,
        "answer": answer,
        "evidence": evidence,
        "model": cfg["name"],
        "security_audit": sec_audit,
    }


@app.post("/api/v1/chat/stream")
def chat_stream(req: ChatRequest):
    """SSE stream with stage progress, security audit, and token-level streaming."""

    def gen():
        def ev(obj):
            return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"

        try:
            plan = classify_query(req.question)
            yield ev({"stage": "analyze", "message": f"正在分析检索策略（{plan['task_type']}）…", "plan": plan})
            r = Retriever()
            yield ev({"stage": "retrieve", "message": "正在执行混合检索（BM25 + BGE-M3 + Cross-Encoder 重排）…"})
            hits = r.search(req.question, top_k=req.top_k, extension=req.extension)

            llm, cfg = get_llm()
            safe_hits, sec_audit = apply_security_gate(hits, cfg, security_mode=req.security_mode)
            if sec_audit.get("blocked_count", 0) > 0:
                yield ev({
                    "stage": "security",
                    "message": f"安全闸门已拦截 {sec_audit['blocked_count']} 条受保护证据（保留 {len(safe_hits)} 条可出站证据）",
                    "security_audit": sec_audit,
                })

            evidence = _pack_evidence(safe_hits)
            yield ev({
                "stage": "evidence",
                "message": f"已整理 {len(evidence)} 条可溯源证据，正在连接 {cfg['name']}…",
                "evidence": evidence,
                "security_audit": sec_audit,
            })

            yield ev({"stage": "llm", "message": f"正在调用 {cfg['name']} 生成回答…"})
            chunks: list[str] = []
            try:
                for tok in llm.stream_chat(req.question, safe_hits):
                    chunks.append(tok)
                    yield ev({"stage": "token", "delta": tok})
                answer = "".join(chunks)
                if not answer.strip():
                    answer = "模型未返回有效文本。"
            except Exception as exc:  # noqa: BLE001
                answer = (f"（模型调用失败：{exc}）\n已检索到 {len(evidence)} 个证据片段，"
                          f"请在“模型配置”页检查配置后重试。")

            _store().save_chat(req.question, answer, evidence, cfg["name"], security_mode=req.security_mode)
            yield ev({
                "stage": "done",
                "answer": answer,
                "evidence": evidence,
                "model": cfg["name"],
                "security_audit": sec_audit,
            })
        except Exception as exc:  # noqa: BLE001
            yield ev({"stage": "error", "message": str(exc)})

    return StreamingResponse(gen(), media_type="text/event-stream")


# ---------------- Models & Security ----------------
@app.get("/api/v1/models")
def models():
    cfg = load_config()
    llm_cfg = get_llm_config(cfg)
    return {
        "active": llm_cfg["key"],
        "is_local_active": is_local_endpoint(llm_cfg),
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
    saved = save_llm_config(req.active, req.provider, params=req.params)
    return {"ok": True, "config": {**saved, "providers": mask_providers(saved["providers"]), "api_key": ""}}


@app.post("/api/v1/models/security")
def models_security(req: SecuritySaveRequest):
    sec = save_security_config(req.cloud_allowed_levels, req.redact_pii)
    return {"ok": True, "security": sec}


@app.post("/api/v1/models/test")
def models_test():
    llm, _ = get_llm()
    if not hasattr(llm, "test"):
        return {"ok": True, "message": "Mock 模式：无需外部模型，本地离线联调有效。"}
    try:
        msg = llm.test()
        return {"ok": True, "message": msg}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"模型测试失败：{exc}")


# ---------------- History ----------------
@app.get("/api/v1/history")
def history(limit: int = Query(100, ge=1, le=500), q: str = ""):
    return {"chats": _store().list_chats(limit=limit, q=q)}


@app.get("/api/v1/history/{chat_id}")
def history_one(chat_id: str):
    row = _store().get_chat(chat_id)
    if not row:
        raise HTTPException(404, "记录不存在")
    ev = row.get("evidence")
    if isinstance(ev, str):
        ev = json.loads(ev)
    return {**row, "evidence": ev}


@app.delete("/api/v1/history/{chat_id}")
def history_delete(chat_id: str):
    _store().delete_chat(chat_id)
    return {"ok": True}


@app.delete("/api/v1/history")
def history_clear():
    _store().clear_chats()
    return {"ok": True}
