#!/usr/bin/env python3
"""Synthetic stress test for the inventory scanner (stage 3 M3-4).

Builds a temporary multi-level tree (default 2000 files, planted
duplicates), scans it against a SCRATCH database (refuses a DB whose
name does not end in _test), verifies reconciliation accuracy, prints
timings as JSON, and deletes the synthetic tree.

Usage (scratch DB env required):
  KNOWBASE_DB=postgresql://.../knowbase_m34_test \
      python scripts/inventory_stress.py --files 2000
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app.assets import AssetStore  # noqa: E402
from app.db.store import Store  # noqa: E402
from app.inventory_scan import InventoryScanner, ScanOptions  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", type=int, default=2000)
    ap.add_argument("--dup-every", type=int, default=20,
                    help="every Nth file duplicates file 0's content")
    args = ap.parse_args()

    store = Store()
    with store.connect() as c, c.cursor() as cur:
        cur.execute("SELECT current_database() AS db")
        db = cur.fetchone()["db"]
    if not db.endswith("_test"):
        print(f"REFUSING: database {db!r} is not a scratch _test DB")
        return 1
    with store.connect() as c, c.cursor() as cur:
        cur.execute(
            """TRUNCATE asset_state_events, manifest_items,
               inventory_errors, inventory_directory_status,
               asset_locations, assets, inventory_runs,
               content_identities, documents CASCADE""")

    tmp = tempfile.mkdtemp(prefix="kb_inv_stress_")
    root = os.path.join(tmp, "tree")
    planted_dups = 0
    t0 = time.time()
    try:
        for i in range(args.files):
            rel_dir = os.path.join(root, f"lvl1_{i % 10}",
                                   f"lvl2_{(i // 10) % 10}",
                                   f"lvl3_{(i // 100) % 5}")
            os.makedirs(rel_dir, exist_ok=True)
            if i > 0 and i % args.dup_every == 0:
                content = b"planted-duplicate-content" * 64
                planted_dups += 1
            elif i == 0:
                content = b"planted-duplicate-content" * 64
            else:
                content = (f"unique-{i}-".encode() * 32) + bytes([i % 251])
            with open(os.path.join(rel_dir, f"file_{i:05d}.docx"),
                      "wb") as fh:
                fh.write(content)
        build_s = time.time() - t0

        assets = AssetStore(store)
        t1 = time.time()
        report = InventoryScanner(assets, ScanOptions()).scan(root)
        scan_s = time.time() - t1

        # Interrupt/resume accuracy on the same tree, fresh run.
        first = InventoryScanner(
            assets, ScanOptions(interrupt_after_files=500)).scan(root)
        t2 = time.time()
        resumed = InventoryScanner(assets, ScanOptions()).scan(
            root, run_id=first["run_id"])
        resume_s = time.time() - t2

        result = {
            "files": args.files,
            "planted_duplicate_copies": planted_dups,
            "build_s": round(build_s, 3),
            "scan_s": round(scan_s, 3),
            "resume_scan_s": round(resume_s, 3),
            "total": report["total"],
            "buckets": report["buckets"],
            "identity_ok": report["identity_ok"],
            "is_complete": report["is_complete"],
            "directory_total": report["directory_total"],
            "error_total": report["error_total"],
            "resumed_total": resumed["total"],
            "resumed_is_complete": resumed["is_complete"],
            "resumed_skipped": resumed["counters"]["resumed_skipped"],
            "duplicate_count_matches_planted":
                report["buckets"]["duplicate"] == planted_dups,
        }
        print(json.dumps(result, indent=2))
        ok = (result["identity_ok"] and result["is_complete"]
              and result["total"] == args.files
              and result["duplicate_count_matches_planted"]
              and result["resumed_total"] == args.files
              and result["resumed_is_complete"])
        print("STRESS", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"synthetic tree deleted: {tmp}")


if __name__ == "__main__":
    sys.exit(main())
