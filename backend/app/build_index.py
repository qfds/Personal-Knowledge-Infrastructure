"""Build a new index version (S1-19) without touching the live one.

run_build(target_version, build_id):
- snapshots every `documents` row into index_build_items (the manifest);
- re-chunks each document's CURRENT content version from its canonical JSON
  (data/parsed/json/{doc_id}_v{version_no}.json; re-parse only if missing,
  logged); the source file is re-read through pathutil's verified open;
- writes ONLY target-version rows/points (units + chunks + Qdrant points);
  v1 rows/points are never written, deleted or modified;
- tables/emails are per-content-version and shared across index versions,
  so the build does not rewrite them;
- verifies per-document point count == chunk-row count;
- catch-up loop: while v1 accepts adds/changes/deletes, re-scan until a
  full quiet pass (new/changed added or rebuilt; deleted marked `removed`
  with their v2 rows/points deleted by scoped deletes);
- pre-switch integrity check (a)(b)(c); item (d) -- the 8-question v2
  regression -- runs externally via the eval script, NOT here;
- never switches the pointer; on re-trigger, `building` items reset to
  `pending` and `done` items are skipped (resume).

The build runs inside the API process (background thread from the admin
endpoint), so it uses the in-process Embedder and the live Store/Qdrant.
"""
from __future__ import annotations
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

from qdrant_client.models import PointStruct

from .config import get_runtime_dirs, get_source_roots
from .db.store import Store
from .ingest import MAX_CHILD_CHUNKS, chunk_text, jieba_tokens
from .parsers.router import parse_document
from .pathutil import open_verified_with_path
from .retrieval.embedder import Embedder
from .retrieval.qdrant import VectorIndex

log = logging.getLogger(__name__)

# Generation metadata for the v2 build. The v1 seed values (migration) are
# the measured deployment values; v2 uses the SAME parser/normalizer/
# embedding versions (only the chunker generation changes: parent-child
# location mapping was added, but chunk size/overlap are unchanged).
GENERATION_META = {
    "parser_name": "mixed (pdf_parser/docx_parser/excel_parser/ppt_parser/text_parser/email_parser)",
    "parser_version": "pdf 1.0; docx 2.0; excel 1.0; ppt 1.0; text 1.0; email 1.0",
    "normalizer_name": "jieba+cjk-bigram",
    "normalizer_version": "jieba version unmeasured (dsh python not readable locally); rules: jieba.cut + CJK bigram + WORD_RE (text_utils.py)",
    "chunker_name": "sliding-window",
    "chunker_version": "2",
    "chunk_size": 800,
    "overlap": 100,
    "parent_rule": "parser-natural-unit",
    "embedding_model": "BAAI/bge-m3",
    "embedding_model_version": "unmeasured (model revision not readable locally; model files in the local model cache)",
    "embedding_dim": 1024,
    # config_hash covers parser/normalizer/chunker/embedding only
    # (max_tokens/redact_pii are query-time, not generation metadata).
    "config_hash": "63e63ad1d2bcdc14f34264f07f790245d3c3c641316dbe864fa748b1474e280e",
}


def _canonical_path(doc_id: str, version_no: int) -> Path:
    return get_runtime_dirs()["json"] / f"{doc_id}_v{version_no}.json"


def _load_canonical(store: Store, doc: dict, version_no: int) -> dict:
    """Load the canonical JSON for the document's current content version.
    Missing JSON -> re-parse the source file (logged) and write the JSON."""
    doc_id = str(doc["id"])
    path = _canonical_path(doc_id, version_no)
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    # Re-parse only if the canonical JSON is missing (S1-19).
    log.warning("build: canonical JSON missing for %s v%s, re-parsing", doc_id, version_no)
    roots = {r["name"]: r for r in get_source_roots()}
    src_cfg = roots.get(doc["source_root"])
    if not src_cfg or not src_cfg.get("available", False):
        raise RuntimeError(f"源档案 {doc['source_root']} 当前不可访问，无法重解析 {doc['relative_path']}")
    rel = doc["relative_path"]
    handle, final_path = open_verified_with_path(src_cfg["path"], rel)
    try:
        handle.close()
    except Exception:
        pass
    parsed = parse_document(final_path, parquet_dir=get_runtime_dirs()["tables"],
                            file_stem_id=f"{doc_id}_v{version_no}")
    canonical = parsed.to_canonical(document_id=doc_id, version_id=str(doc["current_version_id"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(canonical, f, ensure_ascii=False, indent=2)
    return canonical


def _build_one(store: Store, index: VectorIndex, embedder, doc: dict,
               target_version: str, build_id: str) -> dict:
    """Build one document's current content version into the target index.
    Returns the item result dict (units/chunks/points counts)."""
    doc_id = str(doc["id"])
    version_id = str(doc["current_version_id"])
    version = store.get_version(version_id)
    if version is None:
        raise RuntimeError(f"document_versions 缺少行: {version_id}")
    canonical = _load_canonical(store, doc, int(version["version_no"]))
    units = canonical.get("content", [])
    ordinal_to_unit_id: dict = {}
    points: list[dict] = []
    chunk_rows: list[tuple] = []
    child_count = 0
    unit_text_by_id: dict[str, str] = {}
    for unit in units:
        text = unit.get("text_content") or ""
        if not text.strip():
            continue
        parent_uid = (ordinal_to_unit_id.get(unit.get("parent_ordinal"))
                      if unit.get("parent_ordinal") is not None else None)
        unit_id = store.insert_unit(doc_id, unit, jieba_tokens(text),
                                    version_id=version_id, parent_id=parent_uid,
                                    index_version=target_version, attempt_id=None)
        ordinal_to_unit_id[unit["ordinal"]] = unit_id
        unit_text_by_id[unit_id] = text
        for ci, piece in enumerate(chunk_text(text)):
            if child_count >= MAX_CHILD_CHUNKS:
                raise RuntimeError(
                    f"文档 {doc_id} 子 chunk 超过上限 {MAX_CHILD_CHUNKS}（截断点 unit ordinal "
                    f"{unit['ordinal']}, chunk {ci}）；v2 构建停止，需人工确认后再继续")
            pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{unit_id}:{ci}"))
            char_start = ci * 700
            char_end = min(char_start + 800, len(text))
            chunk_rows.append((unit_id, ci, char_start, char_end, pid))
            points.append({"id": pid, "text": piece, "payload": {
                "content_unit_id": unit_id, "document_id": doc_id,
                "version_id": version_id, "file_name": doc["file_name"],
                "relative_path": doc["relative_path"], "extension": doc["extension"],
                "unit_type": unit.get("unit_type"), "page_no": unit.get("page_no"),
                "slide_no": unit.get("slide_no"), "sheet_name": unit.get("sheet_name"),
                "section": unit.get("section"), "cell_range": unit.get("cell_range"),
                "sensitivity": doc.get("sensitivity"),
                "chunk_index": ci, "char_start": char_start, "char_end": char_end,
                "chunk_role": "child", "index_version": target_version,
                "attempt_id": None,
            }})
            child_count += 1
    for (unit_id, ci, cs, ce, pid) in chunk_rows:
        store.insert_chunk(unit_id, ci, cs, ce, pid,
                           index_version=target_version, attempt_id=None)
    if points:
        vectors = embedder.encode([p["text"] for p in points])
        ps = [PointStruct(id=p["id"], vector=v, payload=p["payload"])
              for p, v in zip(points, vectors)]
        index.upsert(ps, batch_size=64)
    n_points = index.count(document_id=doc_id, version_id=version_id)
    if n_points != len(chunk_rows):
        raise RuntimeError(
            f"验证失败：文档 {doc_id} 目标版本 {target_version} 点数 "
            f"{n_points} != chunk 行数 {len(chunk_rows)}")
    for (unit_id, ci, cs, ce, pid), p in zip(chunk_rows, points):
        if unit_text_by_id[unit_id][cs:ce] != p["text"]:
            raise RuntimeError(f"验证失败：文档 {doc_id} chunk {pid} 位置映射不一致")
    return {"units": len(ordinal_to_unit_id), "chunks": len(chunk_rows), "points": len(points)}


def _remove_one(store: Store, index: VectorIndex, doc_id: str, version_id: str,
                target_version: str) -> None:
    """Scoped delete of one document's target-version rows/points (catch-up
    for a document deleted from v1 during the build)."""
    store.delete_version_data(doc_id, version_id, target_version)
    index.delete_by_filter(doc_id, version_id=version_id)


def check_integrity(store: Store, index: VectorIndex, target_version: str) -> dict:
    """Pre-switch integrity check (S1-19 a/b/c). Item (d) -- the 8-question
    v2 regression -- runs externally via the eval script, not here.
    Returns {"ok": bool, "missing": [...], "stale": [...], "count_mismatch": [...]}."""
    missing: list[dict] = []
    stale: list[dict] = []
    count_mismatch: list[dict] = []
    for row in store.index_coverage(target_version):
        doc_id = row["document_id"]
        current_version_id = row["current_version_id"]
        if current_version_id is None:
            missing.append({"document_id": doc_id, "reason": "无 current_version_id"})
            continue
        # A doc is missing only if it SHOULD have units: the v1 baseline
        # for its current version is > 0 but v2 has none. A 0-unit doc
        # (needs_ocr, empty canonical JSON) is covered at 0, not missing.
        if int(row["units_at_current"]) == 0 and int(row.get("units_v1_current") or 0) > 0:
            missing.append({"document_id": doc_id, "version_id": current_version_id,
                            "reason": "目标版本缺少当前内容版本的 unit 集"})
        if int(row["units_at_other"]) > 0:
            stale.append({"document_id": doc_id, "version_id": current_version_id,
                          "stale_units": int(row["units_at_other"])})
        n_points = index.count(document_id=doc_id, version_id=current_version_id)
        if n_points != int(row["chunks_at_current"]):
            count_mismatch.append({"document_id": doc_id, "version_id": current_version_id,
                                   "points": n_points, "chunk_rows": int(row["chunks_at_current"])})
    ok = not (missing or stale or count_mismatch)
    return {"ok": ok, "missing": missing, "stale": stale, "count_mismatch": count_mismatch}


def run_build(target_version: str, build_id: str) -> dict:
    """Run (or resume) the build of target_version. Returns a summary dict
    with the integrity report. Never switches the pointer."""
    store = Store()
    index = VectorIndex(index_version=target_version)
    embedder = Embedder.instance()
    store.create_build(build_id, target_version)
    store.upsert_generation(target_version, GENERATION_META, build_id=build_id, status="building")

    # Manifest snapshot at build start; on re-trigger, `building` items
    # reset to `pending` and `done` items are skipped (resume).
    docs = store.list_documents()
    store.snapshot_build_items(build_id, docs)
    items = {i["document_id"]: i for i in store.list_build_items(build_id)}
    for item in items.values():
        if item["status"] == "building":
            store.set_build_item(build_id, item["document_id"],
                                 item["document_version_id"], "pending")

    built = 0
    failed: list[dict] = []
    removed = 0
    # Catch-up loop: re-scan until a full quiet pass (no add/change/delete).
    while True:
        changed_this_pass = False
        current_docs = {str(d["id"]): d for d in store.list_documents()}
        # Deleted during the build -> mark removed, delete v2 rows/points.
        for doc_id, item in list(items.items()):
            if doc_id not in current_docs:
                try:
                    _remove_one(store, index, doc_id, item["document_version_id"], target_version)
                    store.set_build_item(build_id, doc_id, item["document_version_id"], "removed")
                    removed += 1
                    changed_this_pass = True
                except Exception as exc:  # noqa: BLE001
                    store.set_build_item(build_id, doc_id, item["document_version_id"], "failed",
                                         {"error": str(exc)})
                    failed.append({"document_id": doc_id, "error": str(exc)})
                del items[doc_id]
        # New/changed documents (not in the manifest, or a different current
        # content version) -> add or rebuild.
        for doc_id, doc in current_docs.items():
            item = items.get(doc_id)
            if item is None:
                store.set_build_item(build_id, doc_id, str(doc["current_version_id"]), "pending")
                items[doc_id] = {"document_id": doc_id,
                                 "document_version_id": str(doc["current_version_id"]),
                                 "status": "pending"}
                changed_this_pass = True
            elif item["document_version_id"] != str(doc["current_version_id"]):
                # The superseded content version's v2 rows/points must go
                # BEFORE the rebuild (S1-19 section 3.16: no stale residue;
                # the integrity check (b) forbids non-current-version units).
                # _remove_one is the scoped delete (old version only).
                try:
                    _remove_one(store, index, doc_id, item["document_version_id"], target_version)
                except Exception as exc:  # noqa: BLE001
                    store.set_build_item(build_id, doc_id, item["document_version_id"], "failed",
                                         {"error": str(exc)})
                    items[doc_id]["status"] = "failed"
                    failed.append({"document_id": doc_id, "error": str(exc)})
                    log.error("build %s: %s stale-version cleanup failed: %s", build_id, doc_id, exc)
                    continue
                store.set_build_item(build_id, doc_id, str(doc["current_version_id"]), "pending")
                items[doc_id]["document_version_id"] = str(doc["current_version_id"])
                items[doc_id]["status"] = "pending"
                changed_this_pass = True
        # Build every pending item.
        for doc_id, item in list(items.items()):
            if item["status"] != "pending":
                continue
            doc = current_docs.get(doc_id)
            if doc is None:
                continue
            store.set_build_item(build_id, doc_id, item["document_version_id"], "building")
            try:
                res = _build_one(store, index, embedder, doc, target_version, build_id)
                store.set_build_item(build_id, doc_id, item["document_version_id"], "done")
                items[doc_id]["status"] = "done"
                built += 1
                changed_this_pass = True
                log.info("build %s: %s done (%s)", build_id, doc_id, res)
            except Exception as exc:  # noqa: BLE001
                # A document deleted while its _build_one is in flight is a
                # catch-up removal, not a build failure. The DELETE lands
                # during embedding (slow), so this race is near-deterministic
                # for the drill's DELETE step (the first item sorts first and
                # its first insert hits the FK constraint once the row is
                # gone). Re-check liveness; if the doc is gone, clean up its
                # target-version data and mark it removed.
                if doc_id not in {str(d["id"]) for d in store.list_documents()}:
                    try:
                        _remove_one(store, index, doc_id, item["document_version_id"], target_version)
                    except Exception:
                        pass
                    store.set_build_item(build_id, doc_id, item["document_version_id"], "removed")
                    items[doc_id]["status"] = "removed"
                    del items[doc_id]
                    removed += 1
                    changed_this_pass = True
                    log.info("build %s: %s deleted during build, marked removed", build_id, doc_id)
                else:
                    store.set_build_item(build_id, doc_id, item["document_version_id"], "failed",
                                         {"error": str(exc)})
                    items[doc_id]["status"] = "failed"
                    failed.append({"document_id": doc_id, "error": str(exc)})
                    log.error("build %s: %s failed: %s", build_id, doc_id, exc)
        if not changed_this_pass:
            break

    # Pre-switch integrity check (a)(b)(c). The build is marked 'verifying'
    # while the check runs; item (d) (the 8-question regression) is external.
    store.set_build_status(build_id, "verifying")
    integrity = check_integrity(store, index, target_version)
    if failed or not integrity["ok"]:
        store.set_build_status(build_id, "failed")
        store.set_generation_status(target_version, "failed")
        return {"build_id": build_id, "target_version": target_version,
                "status": "failed", "built": built, "removed": removed,
                "failed_items": failed, "integrity": integrity,
                "note": "完整性检查或构建项失败；未切换指针，需人工处理后重新触发构建"}
    store.set_build_status(build_id, "ready")
    return {"build_id": build_id, "target_version": target_version,
            "status": "ready", "built": built, "removed": removed,
            "failed_items": [], "integrity": integrity,
            "note": "构建就绪；切换指针前还需运行 8 题 v2 回归（eval --index-version v2）并确认通过"}
