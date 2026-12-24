#!/usr/bin/env python3
"""Backfill v1 content_chunks rows (spec v3 S1-22).

Recomputes chunk_text deterministically from PG content_units text (v1
params 800/100, step 700, cap 4001 pieces), matches recomputed pieces to
the v1 Qdrant collection by deterministic point id
uuid5(NAMESPACE_URL, f"{unit_id}:{chunk_index}"), and INSERTs matched rows
into content_chunks (index_version='v1', attempt_id=NULL).

Read-only except those INSERTs: never deletes any point or row. Orphan
points are left in the v1 collection untouched and listed in the report.
Missing pieces are never invented.

Runs under a bare embeddable Python on dell: stdlib + psycopg +
qdrant-client only; the app package is NOT imported. The chunk logic is
inlined here so it stays identical to backend/app/ingest.py chunk_text.

Exit codes: 0 ok; 2 if any recomputed piece has no point, or orphans
exceed 5% of total points (nothing is inserted in that case); 1 on
unexpected errors (connection failure, etc.).
"""
import argparse
import json
import os
import sys
import uuid

CHUNK_SIZE = 800
OVERLAP = 100
STEP = CHUNK_SIZE - OVERLAP  # 700
MAX_PIECES = 4001
INDEX_VERSION = "v1"
ORPHAN_LIMIT_RATIO = 0.05


def chunk_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    """Deterministic reimplementation of backend/app/ingest.py chunk_text.

    len(text) <= size -> [text]; otherwise sliding window with step 700;
    the loop breaks after appending the 4001st piece, so at most 4001
    pieces are ever produced.
    """
    if len(text) <= size:
        return [text]
    chunks, start, step = [], 0, size - overlap
    while start < len(text):
        chunks.append(text[start:start + size])
        start += step
        if len(chunks) > 4000:
            break
    return chunks


def point_id_for(unit_id, chunk_index):
    return uuid.uuid5(uuid.NAMESPACE_URL, f"{unit_id}:{chunk_index}")


def recompute_unit(unit_id, text):
    """Return the list of chunk dicts for one content_units row."""
    text = text or ""
    pieces = chunk_text(text)
    out = []
    for ci, piece in enumerate(pieces):
        char_start = ci * STEP
        char_end = min(ci * STEP + CHUNK_SIZE, len(text))
        out.append({
            "unit_id": str(unit_id),
            "chunk_index": ci,
            "char_start": char_start,
            "char_end": char_end,
            "point_id": str(point_id_for(unit_id, ci)),
            "text": piece,
        })
    return out


def fetch_units(conn):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, document_id, text_content FROM content_units"
            " ORDER BY document_id, ordinal"
        )
        return cur.fetchall()


def fetch_points(client, collection):
    """Scroll the whole collection; return {point_id_str: payload_summary}."""
    points = {}
    offset = None
    while True:
        result = client.scroll(
            collection_name=collection, limit=100, with_payload=True,
            offset=offset,
        )
        # qdrant-client returns (points, next_offset) or a ScrollResult.
        if isinstance(result, tuple):
            batch, offset = result
        else:
            batch, offset = result.points, result.next_page_offset
        for p in batch:
            pid = p.id if isinstance(p.id, str) else str(p.id)
            payload = dict(getattr(p, "payload", None) or {})
            points[pid] = {
                "content_unit_id": str(payload.get("content_unit_id", "")),
                "document_id": str(payload.get("document_id", "")),
                "unit_type": payload.get("unit_type"),
                "extension": payload.get("extension"),
            }
        if offset is None:
            break
    return points


def build_report(units, points):
    """Pure reconciliation: returns (matched, no_point, orphans, summary)."""
    recomputed = {}  # point_id -> chunk dict
    for unit_id, _doc_id, text in units:
        for chunk in recompute_unit(unit_id, text):
            recomputed[chunk["point_id"]] = chunk
    matched = []
    no_point = []
    for pid, chunk in recomputed.items():
        if pid in points:
            matched.append({k: v for k, v in chunk.items() if k != "text"})
        else:
            no_point.append({
                "unit_id": chunk["unit_id"],
                "chunk_index": chunk["chunk_index"],
                "char_start": chunk["char_start"],
                "char_end": chunk["char_end"],
                "point_id": pid,
            })
    orphans = [
        {"point_id": pid, "payload": payload}
        for pid, payload in points.items() if pid not in recomputed
    ]
    total_points = len(points)
    summary = {
        "units": len(units),
        "recomputed_pieces": len(recomputed),
        "total_v1_points": total_points,
        "matched": len(matched),
        "no_point_pieces": len(no_point),
        "orphan_points": len(orphans),
        "reconciled": len(matched) + len(orphans) == total_points,
        "orphan_ratio": (len(orphans) / total_points) if total_points else 0.0,
    }
    return matched, no_point, orphans, summary


def insert_matched(conn, matched):
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO content_chunks"
            " (unit_id, chunk_index, char_start, char_end, point_id,"
            "  index_version, attempt_id)"
            " VALUES (%s, %s, %s, %s, %s, 'v1', NULL)"
            " ON CONFLICT (unit_id, chunk_index, index_version) DO NOTHING",
            [(m["unit_id"], m["chunk_index"], m["char_start"], m["char_end"],
              m["point_id"]) for m in matched],
        )
    conn.commit()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pg-dsn", default=None,
                    help="psycopg DSN; else PGHOST/PGUSER/PGPASSWORD/PGDATABASE env")
    ap.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    ap.add_argument("--collection", default="pki_chunks_bge_m3_v1")
    ap.add_argument("--dry-run", action="store_true",
                    help="compute + report, insert nothing")
    args = ap.parse_args(argv)

    import psycopg
    from qdrant_client import QdrantClient

    dsn = args.pg_dsn
    if dsn is None:
        dsn = (
            f"host={os.environ.get('PGHOST', '127.0.0.1')} "
            f"user={os.environ.get('PGUSER', 'knowbase')} "
            f"password={os.environ.get('PGPASSWORD', '')} "
            f"dbname={os.environ.get('PGDATABASE', 'knowbase')}"
        )
    conn = psycopg.connect(dsn)
    try:
        units = fetch_units(conn)
        client = QdrantClient(url=args.qdrant_url)
        points = fetch_points(client, args.collection)
        matched, no_point, orphans, summary = build_report(units, points)
    finally:
        conn.close()

    report = {
        "collection": args.collection,
        "index_version": INDEX_VERSION,
        "summary": summary,
        "matched": matched,
        "no_point_pieces": no_point,
        "orphan_points": orphans,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(
        f"SUMMARY units={summary['units']} recomputed={summary['recomputed_pieces']}"
        f" total_points={summary['total_v1_points']} matched={summary['matched']}"
        f" no_point={summary['no_point_pieces']} orphans={summary['orphan_points']}"
        f" reconciled={summary['reconciled']}"
        f" orphan_ratio={summary['orphan_ratio']:.4f}"
    )

    # Gate first: never insert when the mapping is incomplete or orphans
    # exceed the 5% threshold (S1-22: stop and report, do not force through).
    if no_point:
        print(f"FAIL: {len(no_point)} recomputed piece(s) have no point; "
              "nothing inserted.", file=sys.stderr)
        return 2
    if summary["orphan_ratio"] > ORPHAN_LIMIT_RATIO:
        print(f"FAIL: orphan ratio {summary['orphan_ratio']:.4f} exceeds "
              f"{ORPHAN_LIMIT_RATIO:.2f}; nothing inserted.", file=sys.stderr)
        return 2
    if not summary["reconciled"]:
        print("FAIL: matched + orphans != total points; nothing inserted.",
              file=sys.stderr)
        return 2
    if args.dry_run:
        print("DRY-RUN: nothing inserted.")
        return 0

    conn = psycopg.connect(dsn)
    try:
        insert_matched(conn, matched)
    finally:
        conn.close()
    print(f"INSERTED {len(matched)} content_chunks rows (index_version='v1').")
    return 0


if __name__ == "__main__":
    sys.exit(main())
