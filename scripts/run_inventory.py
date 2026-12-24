#!/usr/bin/env python3
"""CLI for the read-only inventory scanner (stage 3 M3-4).

Usage:
  python scripts/run_inventory.py --root D:\\Archive \
      --json-out inventory-report.json
  python scripts/run_inventory.py --root <dir> --resume-run <run_id>
  python scripts/run_inventory.py --root <dir> --follow-symlinks
  python scripts/run_inventory.py --root <dir> --include-ext .docx,.pdf

Read-only on the scanned tree; writes only inventory/asset tables.
Exit codes: 0 = scan finished (completeness in report), 2 = interrupted
(resume with --resume-run), 1 = error. Full JSON report goes to
--json-out (UTF-8); stdout carries counts only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app.assets import AssetStore  # noqa: E402
from app.db.store import Store  # noqa: E402
from app.inventory_scan import InventoryScanner, ScanOptions  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--resume-run", default=None)
    ap.add_argument("--follow-symlinks", action="store_true")
    ap.add_argument("--include-ext", default=None,
                    help="comma list like .docx,.pdf (default: all files)")
    ap.add_argument("--exclude", action="append", default=[],
                    help="fnmatch pattern on relative path (repeatable)")
    ap.add_argument("--interrupt-after", type=int, default=None,
                    help="drill: stop after N classified files")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    exts = None
    if args.include_ext:
        exts = {e.strip().lower() if e.strip().startswith(".")
                else "." + e.strip().lower()
                for e in args.include_ext.split(",") if e.strip()}
    scanner = InventoryScanner(AssetStore(Store()), ScanOptions(
        follow_symlinks=args.follow_symlinks,
        include_extensions=exts,
        exclude_patterns=args.exclude,
        interrupt_after_files=args.interrupt_after))
    report = scanner.scan(args.root, run_id=args.resume_run)

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8")
    b = report["buckets"]
    print(f"run_id={report['run_id']} status={report['run_status']} "
          f"completeness={report['completeness_status']} "
          f"is_complete={report['is_complete']}")
    print(f"total={report['total']} indexed={b['indexed']} "
          f"failed={b['failed']} skipped={b['skipped']} "
          f"duplicate={b['duplicate']} pending={b['pending']} "
          f"source_missing={b['source_missing']} "
          f"identity_ok={report['identity_ok']}")
    print(f"file_accounting={report['file_accounting_complete']} "
          f"scan_scope={report['scan_scope_complete']} "
          f"dirs={report['directory_complete']}/{report['directory_total']} "
          f"errors={report['error_total']} {report['error_counts']} "
          f"duration_s={report['duration_s']}")
    doc = report.get("documents_reconciliation") or {}
    if doc:
        print(f"documents_total={doc['documents_total']} "
              f"already_ingested={doc['already_ingested_count']} "
              f"not_ingested={doc['not_ingested_count']} "
              f"source_missing_docs={doc['source_missing_count']} "
              f"path_mismatch={doc['path_content_mismatch_count']}")
    return 2 if report["interrupted"] else 0


if __name__ == "__main__":
    sys.exit(main())
