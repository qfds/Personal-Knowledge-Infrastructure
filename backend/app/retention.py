"""Trace retention policy (spec supplement).

- formal_diagnostic traces (81-question retrieval-only + 7-question chat
  and later formal runs): kept until 90 days after stage-4 closure; never
  auto-deleted, never touched by rolling cleanup. Deletion requires owner
  approval, an exported manifest (run_id / trace count / snapshot_hash
  summary) and a backup first -- that path is intentionally not automated
  here.
- standard traces: rolling 30 days, weekly cleanup. Cleanup writes a
  manifest first, logs the action, never deletes silently, no extra backup.
- capacity: monthly check; abnormal growth is reported, retention is never
  auto-shortened.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

STANDARD_RETENTION_DAYS = 30
FORMAL_RETENTION_AFTER_CLOSURE_DAYS = 90


def should_delete_standard(row: dict, now: datetime,
                           days: int = STANDARD_RETENTION_DAYS) -> bool:
    """Pure predicate: only standard traces past the rolling window."""
    if row.get("retention_class") != "standard":
        return False
    created = row.get("created_at")
    if created is None:
        return False
    if isinstance(created, str):
        created = datetime.fromisoformat(created)
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    return created < now - timedelta(days=days)


def mark_formal_diagnostic(store, run_id: str, trace_ids: list[str]) -> int:
    with store.connect() as c, c.cursor() as cur:
        cur.execute("""UPDATE query_traces
                       SET retention_class='formal_diagnostic',
                           diagnostic_run_id=%s
                       WHERE trace_id = ANY(%s::uuid[])""",
                    (run_id, trace_ids))
        return cur.rowcount


def plan_cleanup(store, now: datetime | None = None,
                 days: int = STANDARD_RETENTION_DAYS) -> dict:
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)
    with store.connect() as c, c.cursor() as cur:
        # formal_diagnostic is excluded in SQL *and* re-checked by the
        # pure predicate below (defence in depth against误删).
        cur.execute("""SELECT trace_id::text, kind, retention_class,
                              diagnostic_run_id, created_at
                       FROM query_traces
                       WHERE retention_class='standard' AND created_at < %s
                       ORDER BY created_at""", (cutoff,))
        rows = cur.fetchall()
        cur.execute("""SELECT count(*) AS n FROM query_traces
                       WHERE retention_class='formal_diagnostic'""")
        formal_total = cur.fetchone()["n"]
    deletable = [r for r in rows if should_delete_standard(r, now, days)]
    return {
        "planned_at": now.isoformat(),
        "cutoff": cutoff.isoformat(),
        "standard_retention_days": days,
        "formal_diagnostic_total_untouched": formal_total,
        "delete_count": len(deletable),
        "traces": [{"trace_id": r["trace_id"], "kind": r["kind"],
                    "created_at": str(r["created_at"])} for r in deletable],
    }


def execute_cleanup(store, manifest_dir: str, dry_run: bool = False,
                    now: datetime | None = None) -> dict:
    """Manifest first, then delete standard-expired only, then log."""
    plan = plan_cleanup(store, now=now)
    manifest_dir = Path(manifest_dir)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    manifest_path = manifest_dir / f"trace-cleanup-{stamp}.json"
    manifest = {**plan, "dry_run": dry_run, "deleted_count": 0}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False,
                                        indent=2), encoding="utf-8")
    if dry_run or not plan["traces"]:
        _log(store, "cleanup_dry_run" if dry_run else "cleanup_noop",
             manifest, str(manifest_path))
        return {**manifest, "manifest_path": str(manifest_path)}
    ids = [t["trace_id"] for t in plan["traces"]]
    with store.transaction() as c, c.cursor() as cur:
        # retention_class re-checked in the DELETE itself: even a stale
        # manifest cannot delete a trace since marked formal_diagnostic.
        cur.execute("""DELETE FROM query_traces
                       WHERE trace_id = ANY(%s::uuid[])
                         AND retention_class='standard'""", (ids,))
        deleted = cur.rowcount
    manifest["deleted_count"] = deleted
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False,
                                        indent=2), encoding="utf-8")
    _log(store, "cleanup", manifest, str(manifest_path))
    return {**manifest, "manifest_path": str(manifest_path)}


def _log(store, action: str, manifest: dict, manifest_path: str) -> None:
    with store.connect() as c, c.cursor() as cur:
        cur.execute("""INSERT INTO trace_retention_log
                       (action, manifest_path, delete_count, detail)
                       VALUES (%s,%s,%s,%s::jsonb)""",
                    (action, manifest_path,
                     manifest.get("deleted_count", 0),
                     json.dumps({k: manifest.get(k) for k in (
                         "planned_at", "cutoff", "delete_count",
                         "formal_diagnostic_total_untouched", "dry_run")},
                         ensure_ascii=False)))


def formal_manifest(store, run_id: str) -> dict:
    """Export manifest for a formal diagnostic run (pre-deletion evidence;
    deletion itself needs owner approval + backup, not automated)."""
    with store.connect() as c, c.cursor() as cur:
        cur.execute("""SELECT count(*) AS n, min(created_at) AS oldest,
                              max(created_at) AS newest
                       FROM query_traces
                       WHERE retention_class='formal_diagnostic'
                         AND diagnostic_run_id=%s""", (run_id,))
        row = cur.fetchone()
        cur.execute("""SELECT count(*) AS snapshots,
                              md5(string_agg(snapshot_hash, ','
                                             ORDER BY snapshot_hash)) AS hash_summary
                       FROM retrieval_layer_snapshots s
                       JOIN retrieval_executions e
                         ON e.execution_id = s.execution_id
                       JOIN query_traces t ON t.trace_id = e.trace_id
                       WHERE t.diagnostic_run_id=%s""", (run_id,))
        snap = cur.fetchone()
    return {"run_id": run_id, "trace_count": row["n"],
            "oldest": str(row["oldest"]), "newest": str(row["newest"]),
            "snapshot_count": snap["snapshots"],
            "snapshot_hash_summary_md5": snap["hash_summary"]}


def capacity_report(store) -> dict:
    with store.connect() as c, c.cursor() as cur:
        cur.execute("""SELECT retention_class, kind, count(*) AS n,
                              min(created_at) AS oldest,
                              max(created_at) AS newest
                       FROM query_traces
                       GROUP BY retention_class, kind
                       ORDER BY retention_class, kind""")
        by_class = [{**r, "oldest": str(r["oldest"]),
                     "newest": str(r["newest"])} for r in cur.fetchall()]
        cur.execute("""SELECT relname,
                              pg_total_relation_size(relid) AS bytes
                       FROM pg_catalog.pg_statio_user_tables
                       WHERE relname IN ('query_traces',
                           'retrieval_executions',
                           'retrieval_layer_snapshots',
                           'chat_send_verifications')
                       ORDER BY relname""")
        sizes = {r["relname"]: r["bytes"] for r in cur.fetchall()}
    return {"checked_at": datetime.now(timezone.utc).isoformat(),
            "by_retention_class": by_class, "table_bytes": sizes,
            "policy": {"standard_days": STANDARD_RETENTION_DAYS,
                       "formal_after_closure_days":
                           FORMAL_RETENTION_AFTER_CLOSURE_DAYS}}


def main() -> None:
    ap = argparse.ArgumentParser(description="KnowBase trace retention")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("cleanup")
    p.add_argument("--manifest-dir", required=True)
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("capacity")
    p.add_argument("--out", default="")
    p = sub.add_parser("mark")
    p.add_argument("--run-id", required=True)
    p.add_argument("--jsonl", required=True,
                   help="paired/chat run JSONL with trace_id per line")
    p = sub.add_parser("formal-manifest")
    p.add_argument("--run-id", required=True)
    args = ap.parse_args()

    from .db.store import Store
    store = Store()
    if args.cmd == "cleanup":
        result = execute_cleanup(store, args.manifest_dir,
                                 dry_run=args.dry_run)
        print(json.dumps({k: result[k] for k in (
            "delete_count", "deleted_count", "dry_run", "manifest_path",
            "formal_diagnostic_total_untouched")}, ensure_ascii=False))
    elif args.cmd == "capacity":
        report = capacity_report(store)
        if args.out:
            Path(args.out).write_text(json.dumps(
                report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.cmd == "mark":
        ids = []
        for line in Path(args.jsonl).read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                tid = json.loads(line).get("trace_id")
                if tid:
                    ids.append(tid)
        print("marked", mark_formal_diagnostic(store, args.run_id, ids),
              "run", args.run_id)
    elif args.cmd == "formal-manifest":
        print(json.dumps(formal_manifest(store, args.run_id),
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
