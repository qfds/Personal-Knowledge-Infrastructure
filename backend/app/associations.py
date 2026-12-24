"""Stage-6 M6-0.5: read-only association candidates (unverified).

Deterministic rare-anchor co-occurrence (pilot-frozen parameters) plus
the preregistered template-anchor filter: a block whose anchor set is
>=0.80 Jaccard-similar to a block in another document (smaller set
>=8 anchors) is a template block; anchors occurring only inside
template blocks never form candidate edges.

Candidates are browsing suggestions only. M6-0 human labels measured
strict precision 0.100 / value rate 0.633 with no monotone score
trend, so nothing here is a reliable knowledge relation, nothing is
persisted, and retrieval/QA paths are untouched. Rollback = revert.
"""
from __future__ import annotations

import hashlib
import math
import re
import threading
from collections import Counter, defaultdict

DF_MIN, DF_MAX = 2, 6
TOP_ANCHORS_PER_EDGE = 12
TEMPLATE_JACCARD = 0.80
TEMPLATE_MIN_ANCHORS = 8
EXCERPT_RADIUS = 120

_FULLWIDTH = {0x3000: 0x20}
for _i in range(0xFF01, 0xFF5F):
    _FULLWIDTH[_i] = _i - 0xFEE0
_CJK_RUN = re.compile(r"[一-鿿]+")
_LATIN = re.compile(r"[a-z0-9][a-z0-9._/-]*")
_EMAIL_LIKE = re.compile(r"[a-z0-9._%+-]+@[a-z0-9.-]+")


def normalize(text: str) -> str:
    return text.translate(_FULLWIDTH).lower()


def extract_anchors(text: str) -> set[str]:
    norm = normalize(text)
    anchors: set[str] = set()
    for run in _CJK_RUN.findall(norm):
        for i in range(len(run) - 2):
            anchors.add(run[i:i + 3])
    for tok in _LATIN.findall(norm):
        tok = tok.strip("._/-")
        if len(tok) < 4 and not any(ch.isdigit() for ch in tok):
            continue
        if len(tok) < 3:
            continue
        if tok.isdigit() and len(tok) >= 7:
            continue
        if _EMAIL_LIKE.search(tok):
            continue
        anchors.add(tok)
    return anchors


def template_block_ids(blocks_by_doc: dict[str, list[dict]]) -> set[str]:
    """Blocks near-duplicated across documents (header/footer/boilerplate).

    Candidate pairs come from an inverted index over anchors so this
    stays bounded; exact Jaccard decides.
    """
    blocks = [(doc_id, b) for doc_id in sorted(blocks_by_doc)
              for b in blocks_by_doc[doc_id]
              if len(b["anchors"]) >= TEMPLATE_MIN_ANCHORS]
    postings: dict[str, list[int]] = defaultdict(list)
    for idx, (_doc, blk) in enumerate(blocks):
        for a in blk["anchors"]:
            postings[a].append(idx)
    pair_overlap: Counter[tuple[int, int]] = Counter()
    for idxs in postings.values():
        if len(idxs) > 200:  # ubiquitous anchor, no discriminating power
            continue
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                if blocks[idxs[i]][0] != blocks[idxs[j]][0]:
                    pair_overlap[(idxs[i], idxs[j])] += 1
    template: set[str] = set()
    for (i, j), overlap in pair_overlap.items():
        a, b = blocks[i][1]["anchors"], blocks[j][1]["anchors"]
        smaller = min(len(a), len(b))
        if smaller < TEMPLATE_MIN_ANCHORS:
            continue
        jaccard = overlap / (len(a) + len(b) - overlap)
        if jaccard >= TEMPLATE_JACCARD:
            template.add(blocks[i][1]["block_id"])
            template.add(blocks[j][1]["block_id"])
    return template


def build_candidates(blocks_by_doc: dict[str, list[dict]]):
    """Return (edges_by_doc, stats). Edge dicts carry provenance."""
    doc_ids = sorted(blocks_by_doc)
    n_docs = len(doc_ids)
    template_ids = template_block_ids(blocks_by_doc)

    # Anchor occurrences: template-only anchors are excluded.
    anchor_in_template: dict[str, bool] = {}
    anchor_in_content: dict[str, bool] = {}
    doc_anchors: dict[str, set[str]] = {}
    for doc_id in doc_ids:
        union: set[str] = set()
        for blk in blocks_by_doc[doc_id]:
            is_tpl = blk["block_id"] in template_ids
            for a in blk["anchors"]:
                if is_tpl:
                    anchor_in_template[a] = True
                else:
                    anchor_in_content[a] = True
                    union.add(a)
        doc_anchors[doc_id] = union
    template_only = {a for a in anchor_in_template
                     if a not in anchor_in_content}

    df: Counter[str] = Counter()
    for anchors in doc_anchors.values():
        df.update(anchors)
    rare = {a for a, c in df.items() if DF_MIN <= c <= DF_MAX}
    idf = {a: math.log(n_docs / df[a]) for a in rare} if n_docs else {}

    postings: dict[str, list[str]] = defaultdict(list)
    for doc_id in doc_ids:
        for a in doc_anchors[doc_id] & rare:
            postings[a].append(doc_id)
    pair_score: dict[tuple[str, str], float] = defaultdict(float)
    pair_anchors: dict[tuple[str, str], list[str]] = defaultdict(list)
    for anchor in sorted(rare):
        docs = postings[anchor]
        w = idf[anchor] ** 2
        for i in range(len(docs)):
            for j in range(i + 1, len(docs)):
                key = (docs[i], docs[j])
                pair_score[key] += w
                pair_anchors[key].append(anchor)

    edges_by_doc: dict[str, list[dict]] = defaultdict(list)
    for (a, b), score in pair_score.items():
        anchors = sorted(pair_anchors[(a, b)], key=lambda x: (-idf[x], x))
        edge = {"doc_a": a, "doc_b": b, "score": round(score, 6),
                "shared_anchor_count": len(anchors),
                "top_anchors": anchors[:TOP_ANCHORS_PER_EDGE],
                "_anchors": anchors}
        edges_by_doc[a].append(edge)
        edges_by_doc[b].append(edge)
    for doc_id in edges_by_doc:
        edges_by_doc[doc_id].sort(
            key=lambda e: (-e["score"],
                           e["doc_b"] if e["doc_a"] == doc_id else e["doc_a"]))
    stats = {
        "documents_with_blocks": n_docs,
        "template_blocks": len(template_ids),
        "template_only_anchors": len(template_only),
        "rare_anchors": len(rare),
        "edges": len(pair_score),
    }
    return dict(edges_by_doc), idf, stats


def best_block_pair(shared, blocks_a, blocks_b, idf):
    shared_set = set(shared)
    pair_score: dict[tuple[str, str], float] = defaultdict(float)
    by_a: dict[str, list[str]] = defaultdict(list)
    by_b: dict[str, list[str]] = defaultdict(list)
    for blk in blocks_a:
        for a in blk["anchors"] & shared_set:
            by_a[a].append(blk["block_id"])
    for blk in blocks_b:
        for a in blk["anchors"] & shared_set:
            by_b[a].append(blk["block_id"])
    for anchor in shared:
        w = idf[anchor] ** 2
        for ba in by_a.get(anchor, []):
            for bb in by_b.get(anchor, []):
                pair_score[(ba, bb)] += w
    if not pair_score:
        return None, None, []
    (ba, bb), _ = sorted(pair_score.items(),
                         key=lambda kv: (-kv[1], kv[0]))[0]
    anchors_a = next(b["anchors"] for b in blocks_a if b["block_id"] == ba)
    anchors_b = next(b["anchors"] for b in blocks_b if b["block_id"] == bb)
    both = sorted(shared_set & anchors_a & anchors_b,
                  key=lambda x: (-idf[x], x))
    return ba, bb, both[:TOP_ANCHORS_PER_EDGE]


def anchor_excerpt(text: str, anchors: list[str],
                   radius: int = EXCERPT_RADIUS) -> str:
    """Window centered on the first anchor hit (never head-truncated)."""
    if not text:
        return ""
    norm = normalize(text)
    pos = -1
    for a in anchors:
        p = norm.find(a)
        if p >= 0 and (pos < 0 or p < pos):
            pos = p
    if pos < 0:
        return text[: radius * 2]
    lo = max(0, pos - radius)
    hi = min(len(text), pos + radius)
    prefix = "…" if lo > 0 else ""
    suffix = "…" if hi < len(text) else ""
    return prefix + text[lo:hi].replace("\n", " ") + suffix


# ---------------------------------------------------------------- cache

_lock = threading.Lock()
_cache: dict = {"fingerprint": None, "data": None}


def _load_corpus():
    from .db.store import conn_str
    import psycopg
    with psycopg.connect(conn_str()) as conn:
        cur = conn.cursor()
        cur.execute("SET TRANSACTION READ ONLY")
        cur.execute("select id::text, file_name, sensitivity from documents")
        docs = {r[0]: {"file_name": r[1], "sensitivity": r[2]}
                for r in cur.fetchall()}
        cur.execute("select document_id::text, block_id, text_content "
                    "from content_blocks order by document_id, ordinal")
        blocks_by_doc: dict[str, list[dict]] = defaultdict(list)
        block_text: dict[str, str] = {}
        for doc_id, block_id, text in cur.fetchall():
            text = text or ""
            blocks_by_doc[doc_id].append({
                "block_id": block_id, "text": text,
                "anchors": extract_anchors(text)})
            block_text[block_id] = text
    fingerprint = hashlib.sha256(
        f"{len(docs)}|{len(block_text)}|"
        f"{max(block_text) if block_text else ''}".encode()).hexdigest()
    return docs, dict(blocks_by_doc), block_text, fingerprint


def _get_data():
    docs, blocks_by_doc, block_text, fingerprint = _load_corpus()
    with _lock:
        if _cache["fingerprint"] == fingerprint and _cache["data"]:
            return _cache["data"]
        edges_by_doc, idf, stats = build_candidates(blocks_by_doc)
        data = {"docs": docs, "blocks_by_doc": blocks_by_doc,
                "block_text": block_text, "edges_by_doc": edges_by_doc,
                "idf": idf, "stats": stats}
        _cache["fingerprint"] = fingerprint
        _cache["data"] = data
        return data


def associations_for(doc_id: str, limit: int = 10) -> dict | None:
    """Unverified candidates for one document; None if doc unknown."""
    data = _get_data()
    if doc_id not in data["docs"]:
        return None
    out = []
    for edge in data["edges_by_doc"].get(doc_id, [])[:limit]:
        other = edge["doc_b"] if edge["doc_a"] == doc_id else edge["doc_a"]
        ba, bb, both = best_block_pair(
            edge["_anchors"], data["blocks_by_doc"].get(doc_id, []),
            data["blocks_by_doc"].get(other, []), data["idf"])
        if ba is None:
            continue
        anchors = both or edge["top_anchors"]
        out.append({
            "document_id": other,
            "file_name": data["docs"].get(other, {}).get("file_name", ""),
            "sensitivity": data["docs"].get(other, {}).get("sensitivity"),
            "label": "可能相关",
            "verification": "unverified",
            "shared_anchors": anchors,
            "shared_anchor_count": edge["shared_anchor_count"],
            "excerpt_self": anchor_excerpt(data["block_text"].get(ba, ""),
                                           anchors),
            "excerpt_other": anchor_excerpt(data["block_text"].get(bb, ""),
                                            anchors),
            "block_self": ba,
            "block_other": bb,
        })
    return {"document_id": doc_id, "candidates": out,
            "note": "候选关联未经人工验证，不代表可靠知识关系",
            "stats": data["stats"]}
