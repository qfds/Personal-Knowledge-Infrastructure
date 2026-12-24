"""Content-block identity + coverage (stage 2 M2-1). Pure functions."""
from __future__ import annotations
import hashlib
import json
import re

def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()

def content_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()

def structural_locator(unit: dict) -> dict:
    loc = {"ordinal": unit.get("ordinal")}
    for k in ("page_no", "slide_no", "sheet_name", "section", "cell_range"):
        if unit.get(k) is not None:
            loc[k] = unit[k]
    return loc

def block_id(document_version_id: str, locator: dict, chash: str) -> str:
    raw = json.dumps([str(document_version_id), locator, chash],
                     sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return "blk_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:40]

def make_block(document_version_id: str, unit: dict) -> dict:
    text = unit.get("text_content") or ""
    loc = structural_locator(unit)
    ch = content_hash(text)
    return {"block_id": block_id(document_version_id, loc, ch),
            "ordinal": unit.get("ordinal", 0),
            "block_type": unit.get("unit_type", "paragraph"),
            "structural_locator": loc, "content_hash": ch,
            "text_content": text, "char_count": len(text)}

def coverage(extension: str, units: list[dict], metadata: dict,
             truncations: list) -> dict:
    """Multi-dimension coverage; NULL = cannot compute, 'N/A' = not applicable."""
    chars = sum(len(u.get("text_content") or "") for u in units)
    ext = (extension or "").lower()
    out = {
        "parsed_chars": chars,
        "block_count": len(units),
        "text_coverage": None,          # denominator unknown for most formats
        "page_coverage": "N/A",
        "structure_coverage": None,
        "anomaly_count": len(truncations or []),
        "truncations": truncations or [],
    }
    if ext in (".txt", ".md"):
        denom = metadata.get("raw_chars")
        out["text_coverage"] = (chars / denom) if denom else None
    if ext in (".xls", ".xlsx", ".xlsm"):
        sheets = metadata.get("sheet_count") or len(metadata.get("sheets") or [])
        covered = len({u.get("sheet_name") for u in units if u.get("sheet_name")})
        out["structure_coverage"] = (covered / sheets) if sheets else None
        out["sheets_total"] = sheets
        out["sheets_with_content"] = covered
    if ext in (".msg", ".eml"):
        # Denominator: header(1) + body(1) + each supported attachment(1).
        # Unsupported attachments are registered, not counted in denominator;
        # failed/skipped supported attachments count as anomaly.
        att_total = metadata.get("attachment_count") or 0
        att_unsupported = metadata.get("attachment_unsupported") or 0
        att_parsed = metadata.get("attachment_parsed") or 0
        att_failed = (metadata.get("attachment_failed") or 0) + (metadata.get("attachment_skipped") or 0)
        denom = 2 + max(att_total - att_unsupported, 0)
        numer = 1 + (1 if metadata.get("has_body", True) else 0) + att_parsed
        out["structure_coverage"] = numer / denom if denom else None
        out["attachment_total"] = att_total
        out["attachment_parsed"] = att_parsed
        out["attachment_unsupported"] = att_unsupported
        out["attachment_failed_or_skipped"] = att_failed
        out["anomaly_count"] = out["anomaly_count"] + att_failed
        out["structure_note"] = "header+body+attachment-content; unsupported attachments registered only"
    if ext in (".doc", ".ppt"):
        # Denominator cannot be defined reliably for legacy binary formats:
        # text/structure coverage stay NULL (honest semantics, stage-2 spec).
        out["coverage_note"] = metadata.get("coverage_note")
    if ext == ".pdf":
        pages = metadata.get("page_count")
        covered = len({u.get("page_no") for u in units if u.get("page_no")})
        out["page_coverage"] = (covered / pages) if pages else None
        out["pages_total"] = pages
        out["pages_with_text"] = covered
    return out

ERROR_CATEGORIES = ["source_unavailable", "unsupported_format", "parse_error",
    "needs_ocr", "chunk_error", "embed_error", "index_error",
    "retrieval_error", "model_error", "security_blocked"]

def categorize_error(exc: Exception, stage: str = "") -> str:
    msg = str(exc).lower()
    if "不支持" in msg or "unsupported" in msg: return "unsupported_format"
    if "不可访问" in msg or "no such file" in msg: return "source_unavailable"
    if stage in ("embed",): return "embed_error"
    if stage in ("index", "verify"): return "index_error"
    if stage in ("chunk",): return "chunk_error"
    if stage in ("retrieve", "search"): return "retrieval_error"
    if stage in ("llm", "model", "generate"): return "model_error"
    return "parse_error"
