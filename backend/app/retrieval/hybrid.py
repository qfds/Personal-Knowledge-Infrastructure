"""Hybrid retrieval: BM25 + Dense + RRF + Cross-Encoder rerank + MMR diversity + Query Planner."""
from __future__ import annotations
import json
import logging
import re
import uuid
from collections import Counter, defaultdict

from ..config import load_config
from ..db.store import Store
from .embedder import Embedder, Reranker
from .qdrant import VectorIndex
from .text_utils import query_tsquery
from . import trace_capture as tc

log = logging.getLogger("knowbase.retrieval")

DATE_RE = re.compile(r"20\d{2}[年/-]\d{1,2}[月/-]\d{1,2}|20\d{2}[年/-]\d{1,2}")
NUMBER_RE = re.compile(r"\d+")
TABLE_HINT_RE = re.compile(r"表|表格|客户|授权|到期|数量|多少|几台|清单|名单|预算|金额|用户数|统计|汇总|费用|价格")


def classify_query(query: str) -> dict:
    has_table_signal = bool(TABLE_HINT_RE.search(query)) and bool(DATE_RE.search(query) or NUMBER_RE.search(query))
    if has_table_signal:
        task_type = "table_query"
    elif any(k in query for k in ("对比", "分别", "哪些", "跨", "总结", "归纳")):
        task_type = "cross_project_reasoning"
    else:
        task_type = "normal_knowledge_qa"
    return {"task_type": task_type, "has_table_signal": has_table_signal}


class Retriever:
    def __init__(self, index_version: str, overrides: dict | None = None):
        # S1-20: the version is read ONCE by the query entry point and passed
        # in explicitly; no component reads the pointer itself.
        if not index_version:
            raise ValueError("Retriever requires an explicit index_version")
        self.index_version = index_version
        self.last_trace: dict = {}
        # M4-0 T1: full layer snapshots of the last search() execution,
        # persisted via the trace; not part of the search API response.
        self.last_execution: dict | None = None
        cfg = dict(load_config().get("retrieval", {}))
        for _k, _v in (overrides or {}).items():
            if _k in ("dense_top_k","bm25_top_k","rerank_top_n","final_context",
                      "rrf_k","max_per_doc_final","pool_per_doc",
                      "passage_truncate_chars") and isinstance(_v,(int,float)):
                cfg[_k] = int(_v)
        self.passage_truncate = int(cfg.get("passage_truncate_chars", 600))
        self.capture_limit = int(cfg.get(
            "trace_capture_limit", tc.CAPTURE_LIMIT_DEFAULT))
        self.dense_k = int(cfg.get("dense_top_k", 50))
        self.bm25_k = int(cfg.get("bm25_top_k", 100))
        self.rerank_n = int(cfg.get("rerank_top_n", 60))
        self.final_n = int(cfg.get("final_context", 10))
        self.rrf_k = int(cfg.get("rrf_k", 60))
        self.max_per_doc_final = int(cfg.get("max_per_doc_final", 4))
        self.pool_per_doc = int(cfg.get("pool_per_doc", 20))
        self.store = Store()
        self.vectors = VectorIndex(index_version=index_version)
        self.embedder = Embedder.instance()
        self.reranker = Reranker.instance()

    def _dense(self, query: str, top_k: int | None = None,
               allowed_levels: list[str] | None = None,
               extension: str | None = None) -> list[dict]:
        vec = self.embedder.encode_query(query)
        hits = self.vectors.search(
            vec,
            top_k or (self.dense_k * 4),
            sensitivity=allowed_levels,
            extension=extension,
        )
        out = []
        for h in hits:
            p = h.payload or {}
            out.append({
                "id": p.get("content_unit_id"),
                "text": "",
                "payload": dict(p),
                "score": float(h.score),
                "_dense_rank": 0,
            })
        return out

    def _fill_texts(self, results: list[dict]) -> list[dict]:
        ids = [r["id"] for r in results if r.get("id")]
        if not ids:
            return []
        mapping = {}
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            with self.store.connect() as c, c.cursor() as cur:
                cur.execute("""
                    SELECT cu.id::text, cu.text_content, cu.section, cu.unit_type,
                           cu.page_no, cu.slide_no, cu.sheet_name, cu.cell_range,
                           cu.index_version, cu.document_version_id::text AS document_version_id,
                           cu.document_id::text AS document_id,
                           d.file_name, d.relative_path, d.extension, d.sensitivity,
                           d.current_version_id::text AS current_version_id
                    FROM content_units cu
                    JOIN documents d ON d.id = cu.document_id
                    WHERE cu.id = ANY(%s::uuid[])
                """, (part,))
                for row in cur.fetchall():
                    mapping[str(row["id"])] = row
        valid: list[dict] = []
        for r in results:
            row = mapping.get(str(r.get("id")))
            if not row or not (row["text_content"] or "").strip():
                continue
            # S1-16 depth defence: drop units of the wrong index version or
            # of a non-current content version (a stale version's leftovers).
            if row.get("index_version") != self.index_version:
                continue
            if row.get("document_version_id") != row.get("current_version_id"):
                continue
            r["text"] = row["text_content"]
            r["payload"].update({
                # M5-1: FEA evidence identity needs document + version on
                # every hit path (dense payload already carries them;
                # BM25/table paths did not).
                "document_id": r["payload"].get("document_id") or row.get("document_id"),
                "version_id": row.get("document_version_id"),
                "file_name": row["file_name"],
                "relative_path": row["relative_path"],
                "extension": row["extension"],
                "unit_type": row["unit_type"],
                "section": row["section"] or "",
                "page_no": row["page_no"],
                "slide_no": row["slide_no"],
                "sheet_name": row["sheet_name"] or "",
                "cell_range": row["cell_range"] or "",
                "sensitivity": row["sensitivity"],
            })
            valid.append(r)
        return valid

    def _bm25(self, query: str, top_k: int | None = None,
              allowed_levels: list[str] | None = None,
              extension: str | None = None) -> list[dict]:
        or_query = query_tsquery(query)
        if not or_query:
            return []
        where = ["to_tsvector('simple', coalesce(cu.search_text,'')) @@ %s::tsquery"]
        params: list = [or_query, or_query]
        if allowed_levels:
            where.append("d.sensitivity = ANY(%s)")
            params.append(list(allowed_levels))
        if extension:
            ext = extension.lower() if extension.startswith(".") else "." + extension.lower()
            where.append("lower(d.extension) = %s")
            params.append(ext)
        # S1-16: only the passed index version, only current content versions.
        where.append("cu.index_version = %s")
        params.append(self.index_version)
        where.append("cu.document_version_id = d.current_version_id")
        params.append(top_k or self.bm25_k)

        with self.store.connect() as c, c.cursor() as cur:
            cur.execute(f"""
                SELECT cu.id::text AS id, cu.text_content, cu.unit_type, cu.section,
                       cu.page_no, cu.slide_no, cu.sheet_name, cu.cell_range,
                       cu.document_version_id::text AS document_version_id,
                       d.id::text AS document_id, d.file_name, d.relative_path,
                       d.extension, d.sensitivity,
                       ts_rank(to_tsvector('simple', coalesce(cu.search_text,'')),
                               %s::tsquery) AS rank
                FROM content_units cu JOIN documents d ON d.id=cu.document_id
                WHERE {" AND ".join(where)}
                ORDER BY rank DESC, cu.id ASC LIMIT %s
            """, params)
            rows = cur.fetchall()
        return [{
            "id": r["id"],
            "text": r["text_content"] or "",
            "payload": {
                "content_unit_id": r["id"],
                "document_id": r["document_id"],
                "version_id": r.get("document_version_id"),
                "file_name": r["file_name"],
                "relative_path": r["relative_path"],
                "extension": r["extension"],
                "unit_type": r["unit_type"],
                "page_no": r["page_no"],
                "slide_no": r["slide_no"],
                "sheet_name": r["sheet_name"] or "",
                "section": r["section"] or "",
                "cell_range": r["cell_range"] or "",
                "sensitivity": r["sensitivity"],
            },
            "score": float(r["rank"]),
            "_bm25_rank": 0,
        } for r in rows]

    @staticmethod
    def _doc_key(r: dict) -> str:
        p = r.get("payload") or {}
        return str(p.get("relative_path") or p.get("file_name") or "?")

    def _balanced_pool(self, fused: list[dict], size: int) -> list[dict]:
        seen: Counter = Counter()
        out = []
        for r in fused:
            key = self._doc_key(r)
            if seen[key] >= self.pool_per_doc:
                continue
            seen[key] += 1
            out.append(r)
            if len(out) >= size:
                break
        return out

    def _rrf(self, dense: list[dict], bm25: list[dict]) -> list[dict]:
        for i, r in enumerate(dense):
            r["_dense_rank"] = i + 1
        for i, r in enumerate(bm25):
            r["_bm25_rank"] = i + 1
        fused: dict[str, dict] = {}
        for r in dense + bm25:
            key = str(r.get("id"))
            if key not in fused:
                fused[key] = {**r, "rrf": 0.0}
            score = 0.0
            if r.get("_dense_rank"):
                score += 1.0 / (self.rrf_k + r["_dense_rank"])
            if r.get("_bm25_rank"):
                score += 1.0 / (self.rrf_k + r["_bm25_rank"])
            fused[key]["rrf"] += score
            if not fused[key].get("text") and r.get("text"):
                fused[key]["text"] = r["text"]
        return sorted(fused.values(), key=lambda x: -x["rrf"])

    def _diversify(self, ranked: list[dict], limit: int,
                   process: list | None = None) -> list[dict]:
        # M4-0 T1: `process`, when given, only *records* each round
        # (chosen unit, raw rerank score, doc count, penalty); the
        # selection arithmetic and order are unchanged.
        pool = list(ranked)
        out: list[dict] = []
        doc_count: Counter = Counter()
        rerank_rank = {id(r): i + 1 for i, r in enumerate(ranked)}
        while pool and len(out) < limit:
            best_idx = None
            best_val = None
            best_penalty = 0.0
            quota_blocked = 0
            for i, r in enumerate(pool):
                key = self._doc_key(r)
                if doc_count[key] >= self.max_per_doc_final:
                    quota_blocked += 1
                    continue
                rel = float(r.get("_rel", 0.0))
                penalty = doc_count[key] * 0.04 * (1 + abs(rel))
                val = rel - penalty
                if best_val is None or val > best_val:
                    best_val, best_idx, best_penalty = val, i, penalty
            if best_idx is None:
                break
            chosen = pool.pop(best_idx)
            if process is not None:
                key = self._doc_key(chosen)
                process.append({
                    "round": len(out) + 1,
                    "chosen_unit_id": chosen.get("id"),
                    "chosen_rerank_rank": rerank_rank.get(id(chosen)),
                    "chosen_rel": float(chosen.get("_rel", 0.0)),
                    "doc_key_hash": tc.doc_key_hash(key),
                    "doc_count_before": doc_count[key],
                    "penalty": best_penalty,
                    "val": best_val,
                    "remaining_before_pick": len(pool) + 1,
                    "quota_blocked_before_pick": quota_blocked,
                })
            out.append(chosen)
            doc_count[self._doc_key(chosen)] += 1
        return out

    def _table_hits(self, query: str, allowed_levels: list[str] | None = None,
                    extension: str | None = None) -> list[dict]:
        year = None
        m = DATE_RE.search(query)
        if m:
            year = re.search(r"20\d{2}", m.group()).group()
        number = None
        for token in NUMBER_RE.findall(query):
            n = int(token)
            if 1900 <= n <= 2100:
                year = year or str(n)
            elif 10 <= n <= 10000:
                number = number or n
        # R20: tables are versioned by content version; only the current
        # version's table rows are visible (old rows coexist until cleanup).
        conditions = ["t.document_version_id = d.current_version_id"]
        params: list = []
        if allowed_levels:
            conditions.append("d.sensitivity = ANY(%s)")
            params.append(list(allowed_levels))
        if extension:
            ext = extension.lower() if extension.startswith(".") else "." + extension.lower()
            conditions.append("lower(d.extension) = %s")
            params.append(ext)
        if year:
            conditions.append("(t.rows_json::text LIKE %s OR t.columns_json::text LIKE %s)")
            params.extend([f"%{year}%", f"%{year}%"])
        if number:
            conditions.append("t.rows_json::text LIKE %s")
            params.append(f"%{number}%")
        rows = self.store.table_query(" AND ".join(conditions), params)
        out = []
        for r in rows[:12]:
            cols = r["columns_json"]
            data = r["rows_json"]
            if isinstance(cols, str):
                cols = json.loads(cols)
            if isinstance(data, str):
                data = json.loads(data)
            preview = " | ".join(cols) + "\n" + "\n".join(" | ".join(row) for row in data[:25])
            out.append({
                "id": f"table:{r['id']}",
                "text": preview,
                "payload": {
                    "content_unit_id": f"table:{r['id']}",
                    "document_id": r["document_id"],
                    "version_id": r.get("document_version_id"),
                    "file_name": r["file_name"],
                    "relative_path": r["relative_path"],
                    "unit_type": "table_object",
                    "sheet_name": r.get("sheet_name") or "",
                    "section": r.get("table_name") or "",
                    "cell_range": r.get("cell_range") or "",
                    "sensitivity": r.get("sensitivity", "L2"),
                },
                "score": 0.0,
                "rrf": 0.05,
            })
        return out

    def search(self, query: str, *, top_k: int | None = None,
               allowed_levels: list[str] | None = None,
               extension: str | None = None,
               only_tables: bool = False) -> list[dict]:
        limit = min(max(1, top_k or self.final_n), 30)
        plan = classify_query(query)
        dense_count = 0
        bm25_count = 0
        table_count = 0
        # M4-0 T1 capture state. Capture only reads; a capture failure is
        # recorded as a FAILED layer and never breaks retrieval.
        execution_id = str(uuid.uuid4())
        started_at = tc.utcnow_iso()
        layers: list[dict] = []
        seq = {name: i + 1 for i, name in enumerate(tc.LAYER_ORDER)}

        def capture(layer_name, build):
            try:
                layers.append(build())
            except Exception as exc:  # noqa: BLE001 - recorded, not silent
                log.exception("trace capture failed layer=%s", layer_name)
                layers.append(tc.failed_layer(
                    layer_name=layer_name, layer_seq=seq[layer_name],
                    error=exc))

        dense_rank_of: dict = {}
        bm25_rank_of: dict = {}
        if only_tables:
            table_hits = self._table_hits(query, allowed_levels=allowed_levels, extension=extension)
            table_count = len(table_hits)
            pool = table_hits
            for name in ("dense", "bm25", "rrf"):
                capture(name, lambda name=name: tc.build_layer(
                    layer_name=name, layer_seq=seq[name],
                    configured_top_k=None, actual_top_k=None, candidates=[],
                    detail={"skipped": "only_tables"},
                    capture_limit=self.capture_limit))
            fused = table_hits
        else:
            # BM25 (PostgreSQL) runs concurrently with dense encode+
            # vector search (CPU): independent inputs, same outputs,
            # saves the BM25 wall time on every query.
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=1) as _ex:
                _bm25_fut = _ex.submit(self._bm25, query,
                                       allowed_levels=allowed_levels,
                                       extension=extension)
                raw_dense = self._dense(query, allowed_levels=allowed_levels, extension=extension)
                dense = self._fill_texts(raw_dense)
                bm25 = _bm25_fut.result()
            dense_count = len(dense)
            dense_rank_of = {r.get("id"): i + 1 for i, r in enumerate(dense)}
            # Dense actual top-k is dense_top_k*4 (recorded, not corrected).
            capture("dense", lambda: tc.build_layer(
                layer_name="dense", layer_seq=seq["dense"],
                configured_top_k=self.dense_k,
                actual_top_k=self.dense_k * 4,
                candidates=[{"unit_id": r.get("id"),
                             "score": float(r.get("score", 0.0)),
                             "rank": i + 1}
                            for i, r in enumerate(dense)],
                detail={"raw_hits": len(raw_dense),
                        "dropped_fill_texts": len(raw_dense) - len(dense),
                        "actual_multiplier": 4},
                capture_limit=self.capture_limit))
            bm25_count = len(bm25)
            bm25_rank_of = {r.get("id"): i + 1 for i, r in enumerate(bm25)}
            capture("bm25", lambda: tc.build_layer(
                layer_name="bm25", layer_seq=seq["bm25"],
                configured_top_k=self.bm25_k, actual_top_k=self.bm25_k,
                candidates=[{"unit_id": r.get("id"),
                             "score": float(r.get("score", 0.0)),
                             "rank": i + 1}
                            for i, r in enumerate(bm25)],
                capture_limit=self.capture_limit))
            fused = self._rrf(dense, bm25)
            # Rank maps come from the source lists: fused dicts keep only
            # the first occurrence's _dense_rank/_bm25_rank fields.
            capture("rrf", lambda: tc.build_layer(
                layer_name="rrf", layer_seq=seq["rrf"],
                configured_top_k=None, actual_top_k=None,
                candidates=[{"unit_id": r.get("id"),
                             "score": float(r.get("rrf", 0.0)),
                             "rank": i + 1,
                             "dense_rank": dense_rank_of.get(r.get("id")),
                             "bm25_rank": bm25_rank_of.get(r.get("id"))}
                            for i, r in enumerate(fused)],
                upstream_layer="dense+bm25",
                input_unit_ids=([r.get("id") for r in dense]
                                + [r.get("id") for r in bm25]),
                detail={"rrf_k": self.rrf_k},
                capture_limit=self.capture_limit))

            if plan["has_table_signal"]:
                table_hits = self._table_hits(query, allowed_levels=allowed_levels, extension=extension)
                table_count = len(table_hits)
                fused = table_hits + fused
            pool = self._balanced_pool(fused, self.rerank_n)

        fused_rank_of = {id(r): i + 1 for i, r in enumerate(fused)}
        pool_rank_of = {id(r): i + 1 for i, r in enumerate(pool)}
        capture("pool", lambda: tc.build_layer(
            layer_name="pool", layer_seq=seq["pool"],
            configured_top_k=self.rerank_n, actual_top_k=self.rerank_n,
            candidates=[{"unit_id": r.get("id"),
                         "score": float(r.get("rrf", 0.0)),
                         "rank": i + 1,
                         "fused_rank": fused_rank_of.get(id(r))}
                        for i, r in enumerate(pool)],
            upstream_layer="rrf" if not only_tables else "table_hits",
            input_unit_ids=[r.get("id") for r in fused],
            detail={"pool_per_doc": self.pool_per_doc,
                    "fused_count": len(fused),
                    "table_count": table_count},
            capture_limit=self.capture_limit))

        passages = [r.get("text", "")[:self.passage_truncate] for r in pool]
        reranker_used = bool(passages and self.reranker.enabled)
        if reranker_used:
            scores = self.reranker.score(query, passages)
            for r, s in zip(pool, scores):
                r["rerank_score"] = s
                r["_rel"] = s
        else:
            for r in pool:
                r["_rel"] = r.get("rrf", 0.0)
        pool.sort(key=lambda x: -x.get("_rel", 0.0))
        rerank_rank_of = {id(r): i + 1 for i, r in enumerate(pool)}
        capture("rerank", lambda: tc.build_layer(
            layer_name="rerank", layer_seq=seq["rerank"],
            configured_top_k=self.rerank_n, actual_top_k=self.rerank_n,
            candidates=[{"unit_id": r.get("id"),
                         "score": float(r.get("_rel", 0.0)),
                         "rank": i + 1,
                         "pool_rank": pool_rank_of.get(id(r)),
                         "fused_rank": fused_rank_of.get(id(r))}
                        for i, r in enumerate(pool)],
            upstream_layer="pool",
            input_unit_ids=[r.get("id") for r in
                            sorted(pool, key=lambda r: pool_rank_of[id(r)])],
            detail={"reranker_enabled": reranker_used,
                    "score_source": "rerank" if reranker_used else "rrf",
                    "passage_truncate_chars": self.passage_truncate},
            capture_limit=self.capture_limit))

        process: list = []
        result = self._diversify(pool, limit, process=process)
        ranked_records = [{
            "unit_id": r.get("id"), "rel": float(r.get("_rel", 0.0)),
            "rerank_rank": i + 1,
            "doc_key_hash": tc.doc_key_hash(self._doc_key(r)),
        } for i, r in enumerate(pool)]
        capture("diversify_final", lambda: tc.build_layer(
            layer_name="diversify_final", layer_seq=seq["diversify_final"],
            configured_top_k=limit, actual_top_k=limit,
            candidates=[{"unit_id": r.get("id"),
                         "score": float(r.get("_rel", 0.0)),
                         "rank": i + 1,
                         "selection_order": i + 1,
                         "rerank_rank": rerank_rank_of.get(id(r)),
                         "fused_rank": fused_rank_of.get(id(r))}
                        for i, r in enumerate(result)],
            upstream_layer="rerank",
            input_unit_ids=[r.get("id") for r in pool],
            detail={
                "max_per_doc_final": self.max_per_doc_final,
                "rounds": process,
                "eliminated": tc.analyze_eliminated(
                    ranked_records, [r.get("id") for r in result],
                    limit=limit, max_per_doc=self.max_per_doc_final),
            },
            capture_limit=self.capture_limit))
        layers.sort(key=lambda l: l["layer_seq"])
        self.last_execution = {
            "execution_id": execution_id,
            "index_version": self.index_version,
            "started_at": started_at,
            "finished_at": tc.utcnow_iso(),
            "plan": plan,
            "config": {
                "dense_top_k": self.dense_k,
                "dense_actual_top_k": self.dense_k * 4,
                "bm25_top_k": self.bm25_k,
                "rerank_top_n": self.rerank_n,
                "final_context": self.final_n,
                "limit": limit,
                "rrf_k": self.rrf_k,
                "max_per_doc_final": self.max_per_doc_final,
                "pool_per_doc": self.pool_per_doc,
                "trace_capture_limit": self.capture_limit,
                "only_tables": only_tables,
            },
            "capture_status": tc.execution_status(layers),
            "capture_error": None,
            "layers": layers,
        }
        # S1-20: one query, one version everywhere; the trace is the proof.
        self.last_trace = {
            "index_version": self.index_version,
            "dense_count": dense_count,
            "bm25_count": bm25_count,
            "table_count": table_count,
            "final_count": len(result),
            "plan": plan,
        }
        return result
