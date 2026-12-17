"""PDF parser using pypdf: page-level parent units + paragraph sub-units."""
from __future__ import annotations
import re
from pathlib import Path

from pypdf import PdfReader

from ..canonical import ContentUnit, ParsedDocument


def _clean_page(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def parse_pdf(path: str | Path) -> ParsedDocument:
    path = Path(path)
    reader = PdfReader(str(path))
    meta = reader.metadata or {}
    title = str(meta.get("/Title") or "").strip() or path.stem

    result = ParsedDocument(
        file_name=path.name,
        extension=path.suffix.lower(),
        title=title,
        metadata={
            "parser": "pdf_parser",
            "parser_version": "1.0",
            "page_count": len(reader.pages),
            "author": str(meta.get("/Author") or "").strip() or None,
        },
    )

    ordinal = 0
    for idx, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:
            raw = ""
        cleaned = _clean_page(raw)
        if not cleaned:
            continue
        page_label = f"第 {idx} 页"
        page_ord = ordinal
        result.units.append(ContentUnit(
            unit_type="page",
            ordinal=ordinal,
            title=page_label,
            text_content=cleaned[:4000] if len(cleaned) <= 4000 else cleaned[:400] + "\n…",
            page_no=idx,
            section=page_label,
            metadata={"full_length": len(cleaned)},
        ))
        ordinal += 1

        # Split long page into semantic paragraphs / blocks for fine-grained recall
        if len(cleaned) > 600:
            blocks = [b.strip() for b in re.split(r"\n{2,}", cleaned) if b.strip()]
            if len(blocks) == 1:
                blocks = [cleaned[i:i + 700] for i in range(0, len(cleaned), 600)]
            for blk in blocks:
                result.units.append(ContentUnit(
                    unit_type="paragraph",
                    ordinal=ordinal,
                    text_content=blk,
                    page_no=idx,
                    section=page_label,
                    parent_ordinal=page_ord,
                ))
                ordinal += 1

    result.metadata["extracted_units"] = len(result.units)
    return result
