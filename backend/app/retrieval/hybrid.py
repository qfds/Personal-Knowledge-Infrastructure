"""Hybrid retrieval: BM25 + Dense + RRF + Cross-Encoder rerank + MMR diversity + Query Planner."""
from __future__ import annotations
import json
import re
from collections import Counter, defaultdict

from ..config import load_config
from ..db.store import Store
from .embedder import Embedder, Reranker
from .qdrant import VectorIndex
from .text_utils import query_tsquery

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
    def __init__(self):
        cfg = load_config().get("retrieval", {})
        self.dense_k = int(cfg.get("dense_top_k", 50))
        self.bm25_k = int(cfg.get("bm25_top_k", 100))
        self.rerank_n = int(cfg.get("rerank_top_n", 60))
        self.final_n = int(cfg.get("final_context", 10))
        self.rrf_k = int(cfg.get("rrf_k", 60))
        self.max_per_doc_final = int(cfg.get("max_per_doc_final", 4))
        self.pool_per_doc = int(cfg.get("pool_per_doc", 20))
        self.store = Store()
        self.vectors = VectorIndex()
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
                           d.file_name, d.relative_path, d.extension, d.sensitivity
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
            r["text"] = row["text_content"]
            r["payload"].update({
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
        params.append(top_k or self.bm25_k)

        with self.store.connect() as c, c.cursor() as cur:
            cur.execute(f"""
                SELECT cu.id::text AS id, cu.text_content, cu.unit_type, cu.section,
                       cu.page_no, cu.slide_no, cu.sheet_name, cu.cell_range,
                       d.id::text AS document_id, d.file_name, d.relative_path,
                       d.extension, d.sensitivity,
                       ts_rank(to_tsvector('simple', coalesce(cu.search_text,'')),
                               %s::tsquery) AS rank
                FROM content_units cu JOIN documents d ON d.id=cu.document_id
                WHERE {" AND ".join(where)}
                ORDER BY rank DESC LIMIT %s
            """, params)
            rows = cur.fetchall()
        return [{
            "id": r["id"],
            "text": r["text_content"] or "",
            "payload": {
                "content_unit_id": r["id"],
                "document_id": r["document_id"],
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

    def _diversify(self, ranked: list[dict], limit: int) -> list[dict]:
        pool = list(ranked)
        out: list[dict] = []
        doc_count: Counter = Counter()
        while pool and len(out) < limit:
            best_idx = None
            best_val = None
            for i, r in enumerate(pool):
                key = self._doc_key(r)
                if doc_count[key] >= self.max_per_doc_final:
                    continue
                rel = float(r.get("_rel", 0.0))
                penalty = doc_count[key] * 0.04 * (1 + abs(rel))
                val = rel - penalty
                if best_val is None or val > best_val:
                    best_val, best_idx = val, i
            if best_idx is None:
                break
            chosen = pool.pop(best_idx)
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
        conditions = ["1=1"]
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
        if only_tables:
            pool = self._table_hits(query, allowed_levels=allowed_levels, extension=extension)
        else:
            dense = self._fill_texts(self._dense(query, allowed_levels=allowed_levels, extension=extension))
            bm25 = self._bm25(query, allowed_levels=allowed_levels, extension=extension)
            fused = self._rrf(dense, bm25)

            plan = classify_query(query)
            if plan["has_table_signal"]:
                fused = self._table_hits(query, allowed_levels=allowed_levels, extension=extension) + fused
            pool = self._balanced_pool(fused, self.rerank_n)

        passages = [r.get("text", "")[:600] for r in pool]
        if passages and self.reranker.enabled:
            scores = self.reranker.score(query, passages)
            for r, s in zip(pool, scores):
                r["rerank_score"] = s
                r["_rel"] = s
        else:
            for r in pool:
                r["_rel"] = r.get("rrf", 0.0)
        pool.sort(key=lambda x: -x.get("_rel", 0.0))

        return self._diversify(pool, limit)
