"""Ingestion pipeline: scan -> hash -> dedup/version -> parse -> canonical JSON -> chunk -> embed -> PG + Qdrant.

Idempotent: identical SHA256 skips re-indexing unless force=True; changed content
creates a new DocumentVersion and cleanly replaces old Qdrant vectors & units.
"""
from __future__ import annotations
import hashlib
import json
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

from qdrant_client.models import PointStruct

from .config import get_primary_root, get_runtime_dirs, get_source_roots, load_config
from .db.store import Store
from .parsers.router import is_supported, parse_document
from .retrieval.embedder import Embedder
from .retrieval.qdrant import VectorIndex
from .retrieval.text_utils import build_search_text

CHUNK = 800
OVERLAP = 100


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def jieba_tokens(text: str) -> str:
    """Build CJK-friendly BM25 search_text."""
    return build_search_text(text)


def chunk_text(text: str, size: int = CHUNK, overlap: int = OVERLAP) -> list[str]:
    if len(text) <= size:
        return [text]
    chunks, start, step = [], 0, size - overlap
    while start < len(text):
        chunks.append(text[start:start + size])
        start += step
        if len(chunks) > 4000:
            break
    return chunks


class Ingestor:
    def __init__(self):
        self.store = Store()
        cfg = load_config()
        self.embedder = Embedder.instance()
        self.index = VectorIndex(dimension=int(cfg.get("embedding", {}).get("dimension", 1024)))
        self.default_sensitivity = "L2"
        self.runtime_dirs = get_runtime_dirs()

    def scan_archive(self, source_root_name: str | None = None) -> dict:
        """Read-only scan of configured source_roots; aborts gracefully if drive missing."""
        roots = get_source_roots()
        if source_root_name:
            roots = [r for r in roots if r["name"] == source_root_name]
        if not roots:
            return {"archive_available": False, "error": "未配置数据源根目录", "roots": [], "items": []}

        indexed_map: dict[tuple[str, str], dict] = {}
        for d in self.store.list_documents():
            indexed_map[(d["source_root"], d["relative_path"])] = d

        items: list[dict] = []
        any_available = False
        for root_cfg in roots:
            self.store.upsert_source_root(
                name=root_cfg["name"],
                root_path=root_cfg["path"],
                volume_serial=root_cfg.get("volume_serial"),
                source_type=root_cfg.get("type", "local_ssd"),
                available=root_cfg["available"],
            )
            if not root_cfg["available"]:
                continue
            any_available = True
            root_path = Path(root_cfg["path"])
            for p in sorted(root_path.rglob("*")):
                if not p.is_file():
                    continue
                if any(part in ("$RECYCLE.BIN", "System Volume Information", "__pycache__") for part in p.parts):
                    continue
                ext = p.suffix.lower()
                if not is_supported(ext):
                    continue
                rel = str(p.relative_to(root_path)).replace("\\", "/")
                st = p.stat()
                doc = indexed_map.get((root_cfg["name"], rel))
                if doc:
                    mtime_changed = abs((st.st_mtime or 0) - (doc["modified_at"].timestamp() if doc.get("modified_at") else 0)) > 2 and doc.get("file_size") != st.st_size
                    if doc["status"] == "needs_ocr":
                        status = "needs_ocr"
                    elif doc["status"] == "failed":
                        status = "failed"
                    elif doc["status"] in ("queued", "parsing"):
                        status = doc["status"]
                    elif mtime_changed or doc.get("file_size") != st.st_size:
                        status = "changed"
                    else:
                        status = "indexed"
                else:
                    status = "new"
                items.append({
                    "source_root": root_cfg["name"],
                    "path": rel,
                    "name": p.name,
                    "extension": ext,
                    "size": st.st_size,
                    "status": status,
                    "document_id": doc["id"] if doc else None,
                    "sensitivity": doc["sensitivity"] if doc else self.default_sensitivity,
                })

        counts = {
            "total": len(items),
            "indexed": sum(1 for x in items if x["status"] == "indexed"),
            "new": sum(1 for x in items if x["status"] == "new"),
            "changed": sum(1 for x in items if x["status"] == "changed"),
            "needs_ocr": sum(1 for x in items if x["status"] == "needs_ocr"),
            "failed": sum(1 for x in items if x["status"] == "failed"),
        }
        return {
            "archive_available": any_available,
            "roots": roots,
            "items": items,
            "counts": counts,
        }

    def ingest_file(self, path: str | Path, relative_path: str | None = None,
                    source_root: str | None = None, *,
                    sensitivity: str | None = None,
                    force: bool = False,
                    job_id: str | None = None) -> dict:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"源文件不存在或不可访问: {path}")

        root_cfg = get_primary_root()
        s_root = source_root or root_cfg["name"]
        rel = (relative_path or path.name).replace("\\", "/")
        jid = job_id or str(uuid.uuid4())
        doc_id: str | None = None
        version_id: str | None = None
        parse_run_id: str | None = None

        try:
            self._job(jid, None, "hash", "running", source_root=s_root, relative_path=rel)
            digest = sha256_file(path)
            ext = path.suffix.lower()
            if not is_supported(ext):
                raise ValueError(f"暂不支持的文件格式: {ext}")

            st = path.stat()
            mod_dt = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc)
            existing = self.store.get_document_by_path(s_root, rel)
            eff_sens = sensitivity or (existing["sensitivity"] if existing else self.default_sensitivity)

            s_root_id = self.store.upsert_source_root(
                name=s_root,
                root_path=root_cfg["path"],
                volume_serial=root_cfg.get("volume_serial"),
                source_type=root_cfg.get("type", "local_ssd"),
                available=True,
            )

            doc_id, version_id, version_no, is_new_content = self.store.upsert_document(
                source_root=s_root,
                source_root_id=s_root_id,
                relative_path=rel,
                file_name=path.name,
                extension=ext,
                file_size=st.st_size,
                sha256=digest,
                sensitivity=eff_sens,
                modified_at=mod_dt,
                status="parsing",
            )

            # Incremental SHA256 deduplication
            if not is_new_content and not force:
                cur_status = existing["status"] if existing else "indexed"
                self.store.set_document_status(doc_id, cur_status, version_id)
                self._job(jid, doc_id, "skipped_unchanged", "done", source_root=s_root, relative_path=rel)
                return {
                    "document_id": doc_id,
                    "version_id": version_id,
                    "version_no": version_no,
                    "skipped": True,
                    "status": cur_status,
                    "units": 0,
                    "tables": 0,
                    "points": 0,
                }

            self._job(jid, doc_id, "parse", "running", source_root=s_root, relative_path=rel)
            parsed = parse_document(
                path,
                parquet_dir=self.runtime_dirs["tables"],
                file_stem_id=f"{doc_id}_v{version_no}",
            )
            parser_name = str(parsed.metadata.get("parser", "router"))
            parser_version = str(parsed.metadata.get("parser_version", "1.0"))
            parse_run_id = self.store.start_parse_run(version_id, parser_name, parser_version)

            # Save Canonical JSON artifact per design doc section 4 & 6.5
            json_path = self.runtime_dirs["json"] / f"{doc_id}_v{version_no}.json"
            canonical_obj = parsed.to_canonical(document_id=doc_id, version_id=version_id)
            json_path.write_text(json.dumps(canonical_obj, ensure_ascii=False, indent=2), encoding="utf-8")

            # Clean old vectors & DB units for this document before inserting new ones
            self.index.delete_by_document(doc_id)
            self.store.clear_document_units(doc_id)

            # Store email metadata if any
            for em in parsed.emails:
                self.store.insert_email(doc_id, em, version_id=version_id)

            # Zero-text / image documents
            if not any((u.text_content or "").strip() for u in parsed.units):
                self.store.finish_parse_run(parse_run_id, "needs_ocr", artifact_uri=str(json_path))
                self.store.set_document_status(doc_id, "needs_ocr", version_id)
                self._job(jid, doc_id, "needs_ocr", "done", source_root=s_root, relative_path=rel)
                return {
                    "document_id": doc_id,
                    "version_id": version_id,
                    "version_no": version_no,
                    "units": 0,
                    "tables": 0,
                    "points": 0,
                    "status": "needs_ocr",
                    "note": "文档无可提取文字（可能为纯图片/扫描件/流程图），已标记待 OCR，不参与检索",
                }

            self._job(jid, doc_id, "chunk", "running", source_root=s_root, relative_path=rel)
            ordinal_to_unit_id: dict[int, str] = {}
            inserted_tables: set[int] = set()
            points: list[dict] = []

            for unit in parsed.units:
                text = unit.text_content or ""
                if not text.strip():
                    continue
                parent_uid = ordinal_to_unit_id.get(unit.parent_ordinal) if unit.parent_ordinal is not None else None
                search_text = jieba_tokens(text)
                unit_id = self.store.insert_unit(
                    doc_id, unit.to_dict(), search_text,
                    version_id=version_id, parent_id=parent_uid,
                )
                ordinal_to_unit_id[unit.ordinal] = unit_id

                if unit.unit_type == "table":
                    ti = unit.metadata.get("table_index", 0)
                    if ti < len(parsed.tables) and ti not in inserted_tables:
                        self.store.insert_table(doc_id, unit_id, parsed.tables[ti].to_dict(), version_id=version_id)
                        inserted_tables.add(ti)

                for ci, piece in enumerate(chunk_text(text)):
                    points.append({
                        "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{unit_id}:{ci}")),
                        "text": piece,
                        "payload": {
                            "content_unit_id": unit_id,
                            "document_id": doc_id,
                            "version_id": version_id,
                            "file_name": path.name,
                            "relative_path": rel,
                            "extension": ext,
                            "unit_type": unit.unit_type,
                            "page_no": unit.page_no,
                            "slide_no": unit.slide_no,
                            "sheet_name": unit.sheet_name or "",
                            "section": unit.section or "",
                            "cell_range": unit.cell_range or "",
                            "sensitivity": eff_sens,
                        },
                    })

            # Ensure standalone tables without units are still inserted
            for ti, tbl in enumerate(parsed.tables):
                if ti not in inserted_tables:
                    self.store.insert_table(doc_id, None, tbl.to_dict(), version_id=version_id)

            self._job(jid, doc_id, "embed", "running", source_root=s_root, relative_path=rel)
            if points:
                vectors = self.embedder.encode([p["text"] for p in points])
                ps = [PointStruct(id=p["id"], vector=v, payload=p["payload"]) for p, v in zip(points, vectors)]
                self.index.upsert(ps, batch_size=64)

            self.store.finish_parse_run(parse_run_id, "done", artifact_uri=str(json_path))
            self.store.set_document_status(doc_id, "indexed", version_id)
            self._job(jid, doc_id, "indexed", "done", source_root=s_root, relative_path=rel)
            return {
                "document_id": doc_id,
                "version_id": version_id,
                "version_no": version_no,
                "units": len(ordinal_to_unit_id),
                "tables": len(parsed.tables),
                "points": len(points),
                "status": "indexed",
            }
        except Exception as exc:  # noqa: BLE001
            err_obj = {"message": str(exc), "trace": traceback.format_exc()[-2000:]}
            if parse_run_id:
                try:
                    self.store.finish_parse_run(parse_run_id, "failed", error=err_obj)
                except Exception:
                    pass
            if doc_id:
                try:
                    self.store.set_document_status(doc_id, "failed", version_id)
                except Exception:
                    pass
            self._job(jid, doc_id, "failed", "failed", error=err_obj, source_root=s_root, relative_path=rel)
            return {"error": str(exc), "document_id": doc_id}

    def ingest_directory(self, root: str | Path, force: bool = False) -> list[dict]:
        root = Path(root)
        out = []
        for p in sorted(root.rglob("*")):
            if p.is_file() and is_supported(p.suffix.lower()):
                out.append({"file": str(p), **self.ingest_file(p, str(p.relative_to(root)), force=force)})
        return out

    def _job(self, job_id, doc_id, stage, status, error=None,
             source_root: str | None = None, relative_path: str | None = None):
        self.store.job(job_id, doc_id, stage, status, error,
                       source_root=source_root, relative_path=relative_path)
