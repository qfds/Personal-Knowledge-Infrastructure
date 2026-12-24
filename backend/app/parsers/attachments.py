"""Email attachment content parsing (recursive, failure-isolated).

Attachments whose extension is in the supported set are parsed with the
existing parse_document router via a temp file. Every attachment gets an
explicit parse_status record — nothing is silently skipped:
  parsed / unsupported / failed / skipped_too_large / skipped_depth /
  skipped_limit
Attachment units carry metadata.attachment_of so citations can distinguish
email body from attachment content. Sensitivity is document-level in
ingest, so attachment units inherit the parent email's level by
construction (recorded in metadata for audit).
"""
from __future__ import annotations
import hashlib
import re
import tempfile
from pathlib import Path

from ..canonical import ContentUnit, ParsedDocument

MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024      # per attachment
MAX_TOTAL_ATTACHMENT_BYTES = 100 * 1024 * 1024  # per email
MAX_ATTACHMENTS_PER_EMAIL = 50
MAX_EMAIL_NESTING_DEPTH = 3                   # eml/msg inside eml/msg
EMAIL_EXTENSIONS = {".eml", ".msg"}


def _safe_ext(filename: str) -> str:
    # Filename is a label only, never a path (traversal-proof by design).
    name = Path(str(filename or "")).name
    return Path(name).suffix.lower()


def parse_attachments(items: list[dict], *, parent_subject: str,
                      parent_message_id: str = "", depth: int = 0,
                      max_bytes: int = MAX_ATTACHMENT_BYTES) -> tuple[list[ContentUnit], list, list[dict]]:
    """items: [{filename, content_type, data(bytes|None)}]
    Returns (units, tables, attachment_records). Units have placeholder
    ordinals; caller renumbers sequentially."""
    from .router import SUPPORTED_EXTENSIONS, parse_document  # lazy: avoid cycle

    units: list[ContentUnit] = []
    tables: list = []
    records: list[dict] = []
    total_bytes = 0

    for idx, item in enumerate(items):
        filename = Path(str(item.get("filename") or "unnamed")).name
        data = item.get("data")
        size = len(data) if isinstance(data, (bytes, bytearray)) else item.get("size")
        ext = _safe_ext(filename)
        rec = {"index": idx, "filename": filename,
               "content_type": item.get("content_type") or "",
               "size": size, "extension": ext,
               "parse_status": "failed", "reason": None, "unit_count": 0}
        records.append(rec)

        if idx >= MAX_ATTACHMENTS_PER_EMAIL:
            rec.update(parse_status="skipped_limit",
                       reason=f"超过单封邮件附件数上限 {MAX_ATTACHMENTS_PER_EMAIL}")
            continue
        if ext not in SUPPORTED_EXTENSIONS:
            rec.update(parse_status="unsupported",
                       reason=f"格式 {ext or '(无扩展名)'} 不在支持范围内")
            continue
        if ext in EMAIL_EXTENSIONS and depth >= MAX_EMAIL_NESTING_DEPTH:
            rec.update(parse_status="skipped_depth",
                       reason=f"邮件嵌套超过 {MAX_EMAIL_NESTING_DEPTH} 层")
            continue
        if not isinstance(data, (bytes, bytearray)) or not data:
            rec.update(parse_status="failed", reason="附件数据为空或不可读")
            continue
        if len(data) > max_bytes:
            rec.update(parse_status="skipped_too_large",
                       reason=f"附件 {len(data)} 字节超过上限 {max_bytes}")
            continue
        total_bytes += len(data)
        if total_bytes > MAX_TOTAL_ATTACHMENT_BYTES:
            rec.update(parse_status="skipped_too_large",
                       reason="单封邮件附件总大小超过上限")
            continue

        try:
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
                tf.write(bytes(data))
                tmp_path = Path(tf.name)
            try:
                sub: ParsedDocument = parse_document(tmp_path, _depth=depth + 1)
            finally:
                tmp_path.unlink(missing_ok=True)
        except Exception as exc:  # failure isolation: mail survives
            rec.update(parse_status="failed", reason=f"{type(exc).__name__}: {exc}"[:300])
            continue

        att_meta = {
            "attachment_of": {
                "parent_subject": parent_subject,
                "parent_message_id": parent_message_id,
                "attachment_index": idx,
                "attachment_filename": filename,
                "depth": depth + 1,
            },
            "sensitivity_inherited": True,
            "attachment_sha256": hashlib.sha256(bytes(data)).hexdigest(),
        }
        for u in sub.units:
            meta = dict(u.metadata or {})
            meta.update(att_meta)
            units.append(ContentUnit(
                unit_type=u.unit_type, ordinal=0, title=u.title,
                text_content=u.text_content, page_no=u.page_no,
                slide_no=u.slide_no, sheet_name=u.sheet_name,
                section=f"附件:{filename}" + (f" / {u.section}" if u.section else ""),
                cell_range=u.cell_range, parent_ordinal=None, metadata=meta))
        for t in sub.tables:
            t.table_name = f"附件:{filename} / {t.table_name}"
            tables.append(t)
        rec.update(parse_status="parsed", unit_count=len(sub.units),
                   table_count=len(sub.tables),
                   sub_attachment_count=(sub.metadata or {}).get("attachment_count"))
    return units, tables, records


def attachment_stats(records: list[dict]) -> dict:
    stats = {"attachment_count": len(records),
             "attachment_parsed": 0, "attachment_unsupported": 0,
             "attachment_failed": 0, "attachment_skipped": 0,
             "attachment_units": 0}
    for r in records:
        st = r.get("parse_status")
        if st == "parsed":
            stats["attachment_parsed"] += 1
            stats["attachment_units"] += r.get("unit_count") or 0
        elif st == "unsupported":
            stats["attachment_unsupported"] += 1
        elif st == "failed":
            stats["attachment_failed"] += 1
        else:
            stats["attachment_skipped"] += 1
    return stats
