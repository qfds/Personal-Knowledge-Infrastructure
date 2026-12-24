"""Unified Parser Router: maps supported file extensions to dedicated parsers."""
from __future__ import annotations
from pathlib import Path

from ..canonical import ParsedDocument
from .docx_parser import parse_docx
from .pdf_parser import parse_pdf
from .excel_parser import parse_excel
from .ppt_parser import parse_pptx
from .email_parser import parse_eml
from .text_parser import parse_text_like
from .legacy_office_parser import parse_doc, parse_msg, parse_ppt, parse_xls

SUPPORTED_EXTENSIONS = {
    ".docx", ".doc",
    ".pdf",
    ".xlsx", ".xlsm", ".xls",
    ".pptx", ".ppt",
    ".eml", ".msg",
    ".txt", ".md", ".csv", ".json", ".html", ".htm", ".log", ".xml",
    ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif",
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif"}


def is_supported(ext: str) -> bool:
    return ext.lower() in SUPPORTED_EXTENSIONS


def parse_document(path: str | Path, *, parquet_dir: Path | None = None,
                   file_stem_id: str | None = None, _depth: int = 0) -> ParsedDocument:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".docx":
        return parse_docx(p)
    if ext == ".pdf":
        return parse_pdf(p)
    if ext in (".xlsx", ".xlsm"):
        return parse_excel(p, parquet_dir=parquet_dir, file_stem_id=file_stem_id)
    if ext == ".pptx":
        return parse_pptx(p)
    if ext == ".eml":
        return parse_eml(p, _depth=_depth)
    if ext == ".doc":
        return parse_doc(p)
    if ext == ".xls":
        return parse_xls(p)
    if ext == ".ppt":
        return parse_ppt(p)
    if ext == ".msg":
        return parse_msg(p, _depth=_depth)
    if ext in (".txt", ".md", ".csv", ".json", ".html", ".htm", ".log", ".xml"):
        return parse_text_like(p)
    if ext in IMAGE_EXTENSIONS:
        # v3 OCR: RapidOCR when available; on any failure fall back to the
        # placeholder WITH the reason recorded (needs_ocr stays explicit,
        # never silently empty-as-parsed).
        try:
            from .ocr_parser import parse_image_ocr
            return parse_image_ocr(p)
        except Exception as exc:  # noqa: BLE001 - recorded in metadata
            try:
                from PIL import Image
                with Image.open(p) as im:
                    w, h = im.size
                    fmt = im.format
            except Exception:
                w, h, fmt = None, None, None
            return ParsedDocument(
                file_name=p.name,
                extension=ext,
                title=p.stem,
                units=[],
                metadata={"parser": "image_placeholder",
                          "parser_version": "1.0",
                          "width": w, "height": h, "image_format": fmt,
                          "needs_ocr": True, "ocr_status": "router_fallback",
                          "ocr_reason": f"{type(exc).__name__}: {exc}"},
            )
    raise ValueError(f"暂不支持的文件格式: {ext}")
