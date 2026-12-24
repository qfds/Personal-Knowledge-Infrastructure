"""Ingestion: parse documents into versioned content units, chunk, embed,
index into Qdrant and record evidence metadata in PostgreSQL.

Stage 1 changes (see KnowBase阶段1技术规范-2026-12-19-修订版v3):
- S1-03: parent units are parser natural units; child chunks 800/100 go to
  Qdrant; the 4000-chunk silent tail drop is removed; an explicit per-doc
  child cap of 20,000 marks the document PARTIAL with a truncation position.
- S1-04: scan changed-detection uses SHA-256 as the ONLY verdict (mtime/size
  are display only); new/missing statuses; hash failure fails the scan.
- S1-05: path safety via backend.app.pathutil (5 layers) in scan_archive,
  ingest_directory, ingest_file and the worker.
- S1-16: index_version is threaded everywhere; units/chunks carry the
  index_version and attempt_id; retrieval visibility = index_version AND
  document_version_id == documents.current_version_id.
- S1-17: publish order -- insert new version, embed+upsert, verify counts,
  then ONE atomic publish; only after publish, async cleanup of the old
  version. Old version is never deleted before publish.
- S1-18: ingestion_attempt_id per ingest_file execution; compensation
  deletes only this attempt's UNPUBLISHED rows/points; retry is idempotent
  via natural-key upserts and deterministic point IDs.
"""
from __future__ import annotations
import hashlib
import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from qdrant_client.models import PointStruct

from .blocks import categorize_error, coverage as compute_coverage, make_block
from .config import (get_primary_root, get_runtime_dirs, get_source_roots,
                     load_config)
from .db.store import Store
from .parsers.router import is_supported, parse_document
from .pathutil import iter_files_no_reparse_dir, open_verified_with_path, resolve_in_root
from .retrieval.embedder import Embedder
from .retrieval.qdrant import VectorIndex

log = logging.getLogger(__name__)

CHUNK = 800
OVERLAP = 100
# S1-03: explicit per-document child-chunk cap; exceeding it records PARTIAL
# with the truncation position instead of silently dropping the tail.
MAX_CHILD_CHUNKS = 20000


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            data = f.read(1024 * 1024)
            if not data:
                break
            h.update(data)
    return h.hexdigest()


def sha256_fileobj(f) -> str:
    """SHA-256 from an already-open (verified) handle; the file is hashed
    exactly as opened, so a symlink swap between open and read cannot
    change what is hashed (S1-05 layer 4)."""
    h = hashlib.sha256()
    while True:
        data = f.read(1024 * 1024)
        if not data:
            break
        h.update(data)
    return h.hexdigest()


def chunk_text(text: str, size: int = CHUNK, overlap: int = OVERLAP) -> list[str]:
    """Sliding-window child chunks: piece ci is text[ci*(size-overlap) :
    ci*(size-overlap)+size]. S1-03: the old 4000-chunk break (silent tail
    drop) is removed; the cap is per-document in ingest_file."""
    if len(text) <= size:
        return [text] if text else []
    step = size - overlap
    out = []
    for start in range(0, len(text), step):
        out.append(text[start:start + size])
    return out


def jieba_tokens(text: str) -> str:
    try:
        import jieba
        tokens = [t for t in jieba.cut(text) if t.strip()]
    except Exception:
        tokens = [t for t in text.split() if t.strip()]
    return " ".join(tokens)


class Ingestor:
    def __init__(self):
        self.store = Store()
        cfg = load_config()
        self.default_sensitivity = cfg.get("security", {}).get("default_sensitivity", "L2")
        self.embedder = Embedder.instance()
        self.runtime_dirs = get_runtime_dirs()
        # S1-16: no VectorIndex here -- the index version is known only per
        # call, so ingest_file creates VectorIndex(index_version=target).

    def scan_archive(self, source_root_name: str | None = None) -> dict:
        """S1-04: SHA-256 is the only verdict for changed-detection.

        - every file is hashed every scan (streaming, 1 MB chunks);
        - same size/mtime/content-changed -> 'changed';
        - mtime/size changed but content identical -> 'indexed' (zero writes
          apart from refreshing the stored mtime/size display fields);
        - hash differs -> 'changed' even when the doc status is
          failed/needs_ocr (a changed file needs re-processing);
        - hash matches -> the processing status (needs_ocr/failed/queued/
          parsing) is kept, otherwise 'indexed';
        - 'missing' = in the DB but absent on disk (reported, not enqueued);
        - 'needs_download' = cloud file not materialized (never downloaded);
        - 'rejected' = reparse-point file whose target is outside the root;
        - any hash failure -> top-level scan_failed=True + hash_errors list
          (items for other files are still returned).
        """
        roots = get_source_roots()
        if source_root_name:
            roots = [r for r in roots if r["name"] == source_root_name]
        if not roots:
            return {"archive_available": False, "error": "未配置数据源根目录", "roots": [], "items": []}

        indexed_map = {(d["source_root"], d["relative_path"]): d
                       for d in self.store.list_documents()}
        items: list[dict] = []
        skipped_dirs: list[str] = []
        needs_download: list[str] = []
        hash_errors: list[dict] = []
        seen_keys: set[tuple[str, str]] = set()
        any_available = False

        for root_cfg in roots:
            try:
                self.store.upsert_source_root(
                    name=root_cfg["name"],
                    root_path=root_cfg["path"],
                    volume_serial=root_cfg.get("volume_serial"),
                    source_type=root_cfg.get("type", "local_ssd"),
                    available=root_cfg.get("available", False),
                )
            except Exception as exc:
                log.warning("scan_archive: upsert_source_root %s failed: %s", root_cfg["name"], exc)
            if not root_cfg.get("available", False):
                continue
            any_available = True
            root_path = Path(root_cfg["path"])
            # S1-05 layer 3: never descend into symlinked/reparse-point dirs;
            # reparse files and cloud files are yielded with their kind.
            for entry in iter_files_no_reparse_dir(root_path):
                if entry.kind == "skipped_dir":
                    skipped_dirs.append(str(entry.path))
                    continue
                p = entry.path
                if any(part in ("$RECYCLE.BIN", "System Volume Information", "__pycache__")
                       for part in p.parts):
                    continue
                ext = p.suffix.lower()
                if not is_supported(ext):
                    continue
                try:
                    rel = str(p.relative_to(root_path.resolve())).replace("\\", "/")
                except ValueError:
                    items.append({"source_root": root_cfg["name"], "path": str(p), "name": p.name,
                                  "extension": ext, "size": None, "status": "rejected",
                                  "error": "路径越界：不在根目录内", "document_id": None,
                                  "sensitivity": self.default_sensitivity, "sha256": None})
                    continue
                seen_keys.add((root_cfg["name"], rel))
                if entry.kind == "needs_download":
                    needs_download.append(rel)
                    items.append({"source_root": root_cfg["name"], "path": rel, "name": p.name,
                                  "extension": ext, "size": None, "status": "needs_download",
                                  "document_id": None, "sensitivity": self.default_sensitivity,
                                  "sha256": None})
                    continue
                if entry.kind == "reparse_file":
                    # Layer 3: resolve + check each reparse-point file;
                    # outside the root -> rejected, never hashed/ingested.
                    try:
                        p = resolve_in_root(root_path, rel)
                    except ValueError as exc:
                        items.append({"source_root": root_cfg["name"], "path": rel, "name": p.name,
                                      "extension": ext, "size": None, "status": "rejected",
                                      "error": str(exc), "document_id": None,
                                      "sensitivity": self.default_sensitivity, "sha256": None})
                        continue
                try:
                    digest = sha256_file(p)
                except OSError as exc:
                    hash_errors.append({"path": rel, "error": str(exc)})
                    continue
                st = p.stat()
                doc = indexed_map.get((root_cfg["name"], rel))
                if doc is None:
                    status = "new"
                elif doc.get("sha256") and digest == doc["sha256"]:
                    ds = str(doc["status"]).lower()
                    status = ds if ds in ("needs_ocr", "failed", "queued", "parsing", "partial") else "indexed"
                    try:
                        self.store.touch_document_meta(doc["id"], st.st_size,
                                                       datetime.fromtimestamp(st.st_mtime, tz=timezone.utc))
                    except Exception as exc:
                        log.warning("scan_archive: touch meta %s failed: %s", doc["id"], exc)
                else:
                    status = "changed"
                items.append({"source_root": root_cfg["name"], "path": rel, "name": p.name,
                              "extension": ext, "size": st.st_size, "status": status,
                              "document_id": doc["id"] if doc else None,
                              "sensitivity": doc["sensitivity"] if doc else self.default_sensitivity,
                              "sha256": digest,
                              "modified_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()})

        # Missing: in the DB, absent on disk (only for roots we scanned).
        for key, doc in indexed_map.items():
            if key in seen_keys:
                continue
            if not any(r["name"] == key[0] and r.get("available", False) for r in roots):
                continue
            items.append({"source_root": key[0], "path": key[1], "name": Path(key[1]).name,
                          "extension": Path(key[1]).suffix.lower(), "size": None,
                          "status": "missing", "document_id": doc["id"],
                          "sensitivity": doc.get("sensitivity", self.default_sensitivity),
                          "sha256": doc.get("sha256")})

        counts: dict[str, int] = {}
        for x in items:
            counts[x["status"]] = counts.get(x["status"], 0) + 1
        counts["total"] = len(items)
        result: dict = {"archive_available": any_available, "roots": roots, "items": items,
                        "counts": counts, "skipped_dirs": skipped_dirs,
                        "needs_download": needs_download}
        if hash_errors:
            result["scan_failed"] = True
            result["hash_errors"] = hash_errors
            log.warning("scan_archive: %d file(s) could not be hashed; scan marked failed",
                        len(hash_errors))
        return result

    def _job(self, job_id, doc_id, stage, status, source_root=None, relative_path=None,
             attempt_id=None, error=None):
        # Store.job's 5th parameter is `error`, NOT source_root: pass
        # everything by keyword. The old positional call put source_root
        # into `error` and then `error=error` raised "multiple values for
        # argument 'error'", breaking EVERY worker ingestion at the first
        # progress update (hash stage). Found live 2026-12-19: both TEST
        # drill jobs failed with exactly that TypeError.
        self.store.job(job_id, doc_id, stage, status, error=error,
                       source_root=source_root, relative_path=relative_path,
                       attempt_id=attempt_id)

    def _compensate(self, doc_id: str, version_id: str, attempt_id: str, index: VectorIndex):
        """S1-18 failure compensation: delete ONLY this attempt's UNPUBLISHED
        rows/points. If the version was already published, nothing is
        deleted (the published-blocked check) and the attempt is logged."""
        doc = self.store.get_document(doc_id)
        if doc is not None and doc.get("current_version_id") == version_id:
            log.error("compensate blocked: version %s of document %s is already published; "
                      "attempt %s data kept", version_id, doc_id, attempt_id)
            return {"blocked_published": True}
        pg = self.store.compensate_attempt(doc_id, attempt_id)
        qdrant_deleted = None
        try:
            # Qdrant compensation deletes this attempt's points in the target
            # collection; points are unscoped here only because the
            # attempt_id scope IS the scope (delete_by_filter enforces it).
            index.delete_by_filter(doc_id, attempt_id=attempt_id)
            qdrant_deleted = True
        except Exception as exc:
            log.warning("compensate: qdrant delete by attempt failed for %s: %s", doc_id, exc)
            qdrant_deleted = False
        return {"pg": pg, "qdrant_deleted": qdrant_deleted}

    def ingest_file(self, path, relative_path=None, source_root=None, *,
                    sensitivity=None, force=False, job_id=None,
                    target_index_version=None, attempt_id=None) -> dict:
        """S1-17 publish order:
        1. parse + canonical JSON (no delete yet);
        2. insert the new content version's units/chunks (target index_version,
           new document_version_id, this attempt's attempt_id);
           document status stays 'parsing';
        3. embed all chunks, upsert points to the TARGET collection with
           attempt_id payload;
        4. verify point count == chunk-row count + location round-trip;
        5. ONE atomic publish (current_version_id + status);
        6. only after publish, async cleanup of the old version (scoped,
           retryable; failure does not affect publish);
        7. on failure, compensation deletes only this attempt's unpublished
           data; the document is marked failed; the job is retryable.
        Zero-text is checked BEFORE any deletion (old data stays searchable).
        """
        path = Path(path)
        root_cfg = get_primary_root()
        s_root = source_root or root_cfg["name"]
        rel = (relative_path or path.name).replace("\\", "/")
        jid = job_id or str(uuid.uuid4())
        attempt = attempt_id or str(uuid.uuid4())
        # S1-20: the version is read once at the entry point; worker/main
        # pass it explicitly. S1-16: VectorIndex requires it.
        target_version = target_index_version or self.store.get_active_index_version()
        index = VectorIndex(index_version=target_version)

        doc_id = version_id = parse_run_id = None
        old_version_id = None
        _t0 = time.perf_counter()
        _stage_t: dict[str, tuple] = {}
        _cur_stage = ["detect"]
        _cur_start = [time.perf_counter(), datetime.now(timezone.utc)]
        def _mark(stage):
            now_pc = time.perf_counter()
            _stage_t[_cur_stage[0]] = (_cur_start[0], now_pc, _cur_start[1],
                                       datetime.now(timezone.utc))
            _cur_stage[0] = stage
            _cur_start[0] = now_pc
            _cur_start[1] = datetime.now(timezone.utc)
        try:
            self._job(jid, None, "hash", "running", source_root=s_root, relative_path=rel,
                      attempt_id=attempt)
            # S1-05 layer 4: resolve the source root, verify the path, open
            # the handle, hash from the handle, parse the final real path.
            roots = {r["name"]: r for r in get_source_roots()}
            src_cfg = roots.get(s_root) or root_cfg
            if not src_cfg.get("available", False):
                raise ValueError(f"源档案 {src_cfg['path']} 当前不可访问")
            handle, final_path = open_verified_with_path(src_cfg["path"], rel)
            try:
                digest = sha256_fileobj(handle)
                st = os.fstat(handle.fileno())
            finally:
                handle.close()
            ext = Path(rel).suffix.lower()
            if not is_supported(ext):
                raise ValueError(f"暂不支持的文件格式: {ext}")
            mod_dt = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc)

            existing = self.store.get_document_by_path(s_root, rel)
            eff_sens = sensitivity or (existing["sensitivity"] if existing else self.default_sensitivity)
            s_root_id = self.store.upsert_source_root(
                name=src_cfg["name"],
                root_path=src_cfg["path"],
                volume_serial=src_cfg.get("volume_serial"),
                source_type=src_cfg.get("type", "local_ssd"),
                available=True,
            )
            if existing is not None:
                old_version_id = existing.get("current_version_id")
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
            )

            if not is_new_content and not force:
                cur_status = existing["status"] if existing else "indexed"
                self.store.set_document_status(doc_id, cur_status, version_id)
                self._job(jid, doc_id, "skipped_unchanged", "done", source_root=s_root,
                          relative_path=rel, attempt_id=attempt)
                return {"status": "skipped", "document_id": doc_id, "version_id": version_id,
                        "version_no": version_no, "attempt_id": attempt,
                        "target_index_version": target_version}

            _mark("parse")
            self.store.set_document_status(doc_id, "parsing", version_id)
            self._job(jid, doc_id, "parse", "running", source_root=s_root, relative_path=rel,
                      attempt_id=attempt)
            parsed = parse_document(final_path, parquet_dir=self.runtime_dirs["tables"],
                                    file_stem_id=f"{doc_id}_v{version_no}")
            parser_name = str(parsed.metadata.get("parser", "router"))
            parser_version = str(parsed.metadata.get("parser_version", "1.0"))
            parse_run_id = self.store.start_parse_run(version_id, parser_name, parser_version)
            json_path = self.runtime_dirs["json"] / f"{doc_id}_v{version_no}.json"
            canonical_obj = parsed.to_canonical(document_id=doc_id, version_id=version_id)
            json_path.parent.mkdir(parents=True, exist_ok=True)
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(canonical_obj, f, ensure_ascii=False, indent=2)

            for em in parsed.emails:
                self.store.insert_email(doc_id, em, version_id=version_id, attempt_id=attempt)

            # Zero-text check BEFORE any delete/insert of new units: the old
            # version stays searchable if this file turns out to need OCR.
            if not any((u.text_content or "").strip() for u in parsed.units):
                self.store.finish_parse_run(parse_run_id, "needs_ocr", artifact_uri=str(json_path))
                self.store.set_parse_coverage(
                    parse_run_id,
                    compute_coverage(ext, [u.to_dict() for u in parsed.units],
                                     parsed.metadata or [], []),
                    error_category="needs_ocr", job_id=jid)
                self.store.record_step(parse_run_id, "parse", "needs_ocr",
                                       error_category="needs_ocr")
                self.store.set_document_status(doc_id, "needs_ocr", version_id)
                self._job(jid, doc_id, "needs_ocr", "done", source_root=s_root,
                          relative_path=rel, attempt_id=attempt)
                return {"status": "needs_ocr", "document_id": doc_id, "version_id": version_id,
                        "version_no": version_no, "attempt_id": attempt,
                        "target_index_version": target_version}

            # S1-14: parser truncations -> PARTIAL with position/counts.
            # Child C contract: the COMPLETE per-site list lives on
            # parsed.metadata["truncations"]; unit-level metadata carries the
            # same record again (pdf page parent / excel sheet unit), so the
            # unit/table scan only adds records not already covered (dedup
            # by kind+location). TabularObject has no metadata field.
            truncations: list[dict] = []
            doc_truncs = parsed.metadata.get("truncations") or []
            if isinstance(doc_truncs, list):
                truncations.extend(doc_truncs)
            elif parsed.metadata.get("truncated"):
                truncations.append({"truncated": True})
            seen_keys = {(t.get("kind"), t.get("location")) for t in truncations
                         if isinstance(t, dict)}
            for unit in parsed.units:
                meta = unit.metadata or {}
                tr = meta.get("truncation")
                if isinstance(tr, dict) and (tr.get("kind"), tr.get("location")) not in seen_keys:
                    seen_keys.add((tr.get("kind"), tr.get("location")))
                    truncations.append({"unit_ordinal": unit.ordinal, "truncation": tr})
                elif meta.get("truncated") and not isinstance(tr, dict):
                    truncations.append({"unit_ordinal": unit.ordinal, "truncation": {"truncated": True}})
            for tbl in parsed.tables:
                td = tbl.to_dict()
                tr = td.get("truncation")
                if isinstance(tr, dict) and (tr.get("kind"), tr.get("location")) not in seen_keys:
                    seen_keys.add((tr.get("kind"), tr.get("location")))
                    truncations.append({"table": td.get("table_name"), "truncation": tr})

            self.store.set_state_timestamp(version_id, "parsed_at")
            _mark("chunk")
            self._job(jid, doc_id, "chunk", "running", source_root=s_root, relative_path=rel,
                      attempt_id=attempt)
            ordinal_to_unit_id: dict = {}
            inserted_tables: set = set()
            points: list[dict] = []
            chunk_rows: list[tuple] = []
            child_count = 0
            capped: dict | None = None
            unit_text_by_id: dict[str, str] = {}
            unit_records: list = []  # (unit_dict, unit_id) for blocks (M2-1)
            chunk_id_by_key: dict = {}
            for unit in parsed.units:
                if capped is not None:
                    break
                text = unit.text_content or ""
                if not text.strip():
                    continue
                parent_uid = (ordinal_to_unit_id.get(unit.parent_ordinal)
                              if unit.parent_ordinal is not None else None)
                search_text = jieba_tokens(text)
                unit_id = self.store.insert_unit(doc_id, unit.to_dict(), search_text,
                                                 version_id=version_id, parent_id=parent_uid,
                                                 index_version=target_version, attempt_id=attempt)
                ordinal_to_unit_id[unit.ordinal] = unit_id
                unit_records.append((unit.to_dict(), unit_id))
                unit_text_by_id[unit_id] = text
                if unit.unit_type == "table":
                    ti = unit.metadata.get("table_index", 0)
                    if ti < len(parsed.tables) and ti not in inserted_tables:
                        self.store.insert_table(doc_id, unit_id, parsed.tables[ti].to_dict(),
                                                version_id=version_id, attempt_id=attempt)
                        inserted_tables.add(ti)
                for ci, piece in enumerate(chunk_text(text)):
                    if child_count >= MAX_CHILD_CHUNKS:
                        # S1-03: record PARTIAL + the truncation position.
                        capped = {"reason": "child_cap_20000", "unit_ordinal": unit.ordinal,
                                  "chunk_index": ci, "kept_children": child_count}
                        break
                    pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{unit_id}:{ci}"))
                    char_start = ci * (CHUNK - OVERLAP)
                    char_end = min(char_start + CHUNK, len(text))
                    chunk_rows.append((unit_id, ci, char_start, char_end, pid))
                    points.append({"id": pid, "text": piece, "payload": {
                        "content_unit_id": unit_id, "document_id": doc_id,
                        "version_id": version_id, "file_name": path.name,
                        "relative_path": rel, "extension": ext,
                        "unit_type": unit.unit_type, "page_no": unit.page_no,
                        "slide_no": unit.slide_no, "sheet_name": unit.sheet_name,
                        "section": unit.section, "cell_range": unit.cell_range,
                        "sensitivity": eff_sens,
                        "chunk_index": ci, "char_start": char_start, "char_end": char_end,
                        "chunk_role": "child", "index_version": target_version,
                        "attempt_id": attempt,
                    }})
                    child_count += 1

            for ti, tbl in enumerate(parsed.tables):
                if ti not in inserted_tables:
                    self.store.insert_table(doc_id, None, tbl.to_dict(),
                                            version_id=version_id, attempt_id=attempt)
            chunk_id_by_key = self.store.insert_chunks_bulk(
                chunk_rows, index_version=target_version, attempt_id=attempt)

            self.store.set_state_timestamp(version_id, "text_searchable_at")
            _mark("embed")
            self._job(jid, doc_id, "embed", "running", source_root=s_root, relative_path=rel,
                      attempt_id=attempt)
            if points:
                # M4-P embedding cache: exact-text hash key; hit skips encode.
                _mv = self.embedder.model_name
                _cv = f"dim{self.embedder.dimension}-norm1"
                _hashes = [hashlib.sha256(p["text"].encode("utf-8")).hexdigest()
                           for p in points]
                try:
                    _cached = self.store.embedding_cache_get(set(_hashes), _mv, _cv)
                except Exception:
                    _cached = {}
                _miss = [i for i, h in enumerate(_hashes) if h not in _cached]
                vectors: list = [None] * len(points)
                for i, h in enumerate(_hashes):
                    if h in _cached:
                        vectors[i] = _cached[h]
                if _miss:
                    _vecs = self.embedder.encode(
                        [points[i]["text"] for i in _miss], ingest=True)
                    for i, v in zip(_miss, _vecs):
                        vectors[i] = v
                    try:
                        self.store.embedding_cache_put(
                            [(_hashes[i], vectors[i]) for i in _miss], _mv, _cv)
                    except Exception as _ce:
                        log.warning("embedding cache put failed: %s", _ce)
                log.info("embed cache hits=%d miss=%d", len(points)-len(_miss), len(_miss))
                ps = [PointStruct(id=p["id"], vector=v, payload=p["payload"])
                      for p, v in zip(points, vectors)]
                index.upsert(ps, batch_size=256)

            self.store.set_state_timestamp(version_id, "vector_searchable_at")
            _mark("index")
            # S1-17 step 4 verification: point count == chunk-row count and
            # every chunk piece round-trips from its parent unit text.
            n_points = index.count(document_id=doc_id, version_id=version_id)
            if n_points != len(chunk_rows):
                raise RuntimeError(
                    f"验证失败：文档 {doc_id} 目标版本 {target_version} 点数 "
                    f"{n_points} != chunk 行数 {len(chunk_rows)}")
            for (unit_id, ci, cs, ce, pid), p in zip(chunk_rows, points):
                if unit_text_by_id[unit_id][cs:ce] != p["text"]:
                    raise RuntimeError(
                        f"验证失败：文档 {doc_id} chunk {pid} 位置映射不一致")

            # M2-1: evidence layer before publish; failure here fails the
            # ingest explicitly (compensation removes this attempt's rows).
            _mark("blocks")
            blocks = [make_block(version_id, u) for (u, _uid) in unit_records]
            block_by_unit = {uid: b for (_u, uid), b in zip(unit_records, blocks)}
            mappings = []
            for (unit_id, ci, cs, ce, pid) in chunk_rows:
                blk = block_by_unit.get(unit_id)
                cid = chunk_id_by_key.get((unit_id, ci))
                if blk and cid:
                    mappings.append({"chunk_id": cid, "block_id": blk["block_id"],
                                     "source_start": cs, "source_end": ce,
                                     "chunk_start": 0, "chunk_end": ce - cs,
                                     "mapping_type": "overlap" if ci > 0 else "direct"})
            cov = compute_coverage(ext, [u for (u, _i) in unit_records],
                                   parsed.metadata or {}, truncations)
            self.store.record_blocks(doc_id, version_id, parse_run_id, attempt,
                                     blocks, mappings)
            self.store.set_parse_coverage(parse_run_id, cov, job_id=jid)
            _mark("publish")
            for stage_name in ("detect", "parse", "chunk", "embed", "index", "blocks"):
                st = _stage_t.get(stage_name)
                if st:
                    self.store.record_step(
                        parse_run_id, stage_name, "done",
                        duration_ms=int((st[1] - st[0]) * 1000),
                        started_at=st[2], finished_at=st[3])
                else:
                    self.store.record_step(parse_run_id, stage_name, "done",
                                           duration_ms=0)
            self.store.record_artifact(parse_run_id, "canonical_json", str(json_path))

            publish_status = "PARTIAL" if (capped is not None or truncations) else "indexed"
            self.store.publish_version(doc_id, version_id, status=publish_status)
            self.store.finish_parse_run(parse_run_id,
                                        "done" if publish_status == "indexed" else "partial",
                                        artifact_uri=str(json_path))
            self.store.set_current_parse_run(version_id, parse_run_id)

            # Step 6: cleanup of the OLD version only AFTER publish (scoped;
            # retryable; failure is logged and does not affect publish).
            cleanup: dict | None = None
            if old_version_id and old_version_id != version_id:
                try:
                    pg_cleanup = self.store.delete_version_data(doc_id, old_version_id, target_version)
                    index.delete_by_filter(doc_id, version_id=old_version_id)
                    cleanup = {"pg": pg_cleanup, "qdrant_version_id": old_version_id}
                except Exception as exc:
                    log.warning("ingest_file: post-publish cleanup failed for %s "
                                "(old version %s): %s", doc_id, old_version_id, exc)
                    cleanup = {"error": str(exc)}

            self._job(jid, doc_id, publish_status, "done", source_root=s_root,
                      relative_path=rel, attempt_id=attempt)
            return {"status": publish_status, "document_id": doc_id, "version_id": version_id,
                    "version_no": version_no, "units": len(ordinal_to_unit_id),
                    "tables": len(parsed.tables), "points": len(points),
                    "attempt_id": attempt, "target_index_version": target_version,
                    "truncated": capped, "truncations": truncations, "cleanup": cleanup}
        except Exception as exc:
            err_obj = {"error": str(exc), "message": str(exc),
                       "error_type": type(exc).__name__}
            if parse_run_id:
                try:
                    self.store.finish_parse_run(parse_run_id, "failed", error=err_obj)
                    self.store.set_parse_coverage(parse_run_id, None,
                                                  error_category=categorize_error(exc), job_id=jid)
                    self.store.record_step(parse_run_id, "parse", "failed",
                                           error_category=categorize_error(exc),
                                           detail=err_obj)
                except Exception:
                    pass
            if doc_id is not None and version_id is not None:
                try:
                    self._compensate(doc_id, version_id, attempt, index)
                except Exception as comp_exc:
                    log.warning("ingest_file: compensation failed for %s: %s", doc_id, comp_exc)
                try:
                    self.store.set_document_status(doc_id, "failed", version_id)
                except Exception:
                    pass
            self._job(jid, doc_id, "failed", "failed", source_root=s_root, relative_path=rel,
                      attempt_id=attempt, error=err_obj)
            return {"error": str(exc), "error_type": type(exc).__name__,
                    "document_id": doc_id, "version_id": version_id,
                    "attempt_id": attempt, "target_index_version": target_version}

    def ingest_directory(self, root: str | Path, force: bool = False) -> list[dict]:
        root = Path(root)
        # The source-root name (if the dir matches a configured root) so
        # ingest_file can resolve+verify against the right root.
        s_root = None
        try:
            resolved = root.resolve()
            for r in get_source_roots():
                if Path(r["path"]).resolve() == resolved:
                    s_root = r["name"]
                    break
        except Exception:
            pass
        out: list[dict] = []
        for entry in iter_files_no_reparse_dir(root):
            if entry.kind == "skipped_dir":
                out.append({"file": str(entry.path), "status": "skipped_dir",
                            "note": "目录型 reparse 点，不下钻"})
                continue
            if entry.kind == "needs_download":
                out.append({"file": str(entry.path), "status": "needs_download",
                            "note": "云端未物化文件，未下载"})
                continue
            p = entry.path
            if not is_supported(p.suffix.lower()):
                continue
            try:
                rel = str(p.relative_to(root.resolve())).replace("\\", "/")
            except ValueError:
                out.append({"file": str(p), "error": "路径越界"})
                continue
            out.append({"file": rel, **self.ingest_file(p, rel, source_root=s_root, force=force)})
        return out
