#!/usr/bin/env python3
"""KnowBase M0 盘点工具自检：在固定工作区目录内构造样本，无 tempfile/chmod。"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from inventory import scan_roots, build_ext_map, write_csv, write_json, write_html

BASE = Path(__file__).resolve().parents[2] / ".tmptemp" / "selftest"
ARCHIVE = BASE / "archive"
OUT = BASE / "out"


def main() -> int:
    if BASE.exists():
        shutil.rmtree(BASE)
    ARCHIVE.mkdir(parents=True)
    (ARCHIVE / "a.pdf").write_bytes(b"%PDF-1.7\n" + b"hello" * 500)
    (ARCHIVE / "a_copy.pdf").write_bytes(b"%PDF-1.7\n" + b"hello" * 500)
    (ARCHIVE / "b.docx").write_bytes(b"PK\x03\x04" + b"fake docx" * 100)
    (ARCHIVE / "c.txt").write_text("hello world", encoding="utf-8")
    (ARCHIVE / "empty.pdf").write_bytes(b"")
    (ARCHIVE / "fake.pdf").write_bytes(b"not a real pdf" * 50)
    missing = str(BASE / "MISSING_ROOT")

    r = scan_roots([str(ARCHIVE), missing], build_ext_map(None))
    assert r.total_files == 6, r.total_files
    assert r.duplicate_groups == 1, r.duplicate_groups
    assert r.duplicate_files == 1, r.duplicate_files
    assert r.status_counts["empty"] == 1, r.status_counts
    assert r.signature_mismatch >= 1, r.signature_mismatch
    assert r.category_counts["pdf"] == 4, r.category_counts
    assert missing in r.error_roots, r.error_roots
    write_csv(r, OUT)
    write_json(r, OUT)
    write_html(r, OUT)
    assert (OUT / "inventory.csv").exists()
    assert (OUT / "inventory.html").exists()
    print("SELF-TEST OK: 6 files, 1 duplicate group, signature mismatch, missing-root guard, 3 reports")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
