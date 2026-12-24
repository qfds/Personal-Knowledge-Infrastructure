"""DOCX parser: headings/paragraphs/textboxes -> ContentUnits, tables -> TabularObjects.

Uses python-docx. Preserves heading hierarchy as `section` and `parent_ordinal`.
Tables are stored both as full TabularObjects (for SQL/exact lookup) and in
row-group ContentUnits (so even rows beyond row 20 remain searchable by BM25/dense).
"""
from __future__ import annotations
import re
from pathlib import Path

from docx import Document

from ..canonical import ContentUnit, ParsedDocument, TabularObject

HEADING_RE = re.compile(r"^(第?[一二三四五六七八九十百]+[、.]|[0-9]+(?:\.[0-9]+)*[\s、.])")


def _col_letter(n: int) -> str:
    """1-based column index -> Excel column letters (1->A, 27->AA)."""
    out = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out.append(chr(65 + rem))
    return "".join(reversed(out)) or "A"


def _is_heading(text: str, style_name: str | None) -> bool:
    if style_name and "heading" in style_name.lower():
        return True
    return bool(HEADING_RE.match(text)) and len(text) <= 60


def _clean(s: str) -> str:
    return re.sub(r"[\u00a0\u3000]+", " ", s).strip()


def _dedup_row_cells(row) -> list[str]:
    """Extract row cell texts without repeating horizontally merged _tc elements."""
    vals: list[str] = []
    last_tc = None
    for cell in row.cells:
        if cell._tc is last_tc:
            vals.append("")
        else:
            vals.append(_clean(cell.text))
            last_tc = cell._tc
    return vals


def parse_docx(path: str | Path) -> ParsedDocument:
    path = Path(path)
    doc = Document(str(path))

    result = ParsedDocument(
        file_name=path.name,
        extension=path.suffix.lower(),
        title=path.stem,
        metadata={"parser": "docx_parser", "parser_version": "2.0"},
    )

    section_stack: list[str] = []
    heading_ordinals: list[int] = []
    ordinal = 0

    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    body = doc.element.body
    table_idx = 0

    def current_parent() -> int | None:
        return heading_ordinals[-1] if heading_ordinals else None

    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            para = Paragraph(child, doc)
            text = _clean(para.text)
            # Also collect text inside embedded textboxes (w:txbxContent)
            txbx_parts = []
            for p_el in child.findall(".//" + qn("w:txbxContent") + "//" + qn("w:p")):
                t_val = _clean("".join(t.text or "" for t in p_el.findall(".//" + qn("w:t"))))
                if t_val:
                    txbx_parts.append(t_val)
            if txbx_parts:
                tb_text = "\n".join(txbx_parts)
                text = f"{text}\n{tb_text}".strip() if text else tb_text

            if not text:
                continue
            style = para.style.name if para.style else None
            heading = _is_heading(text, style)
            if heading:
                m = re.match(r"Heading (\d+)", style or "", re.IGNORECASE)
                level = int(m.group(1)) if m else 1
                section_stack = section_stack[: max(0, level - 1)]
                heading_ordinals = heading_ordinals[: max(0, level - 1)]
                section_stack.append(text)
                section = " > ".join(section_stack)
                parent_ord = heading_ordinals[-1] if heading_ordinals else None
                result.units.append(ContentUnit(
                    unit_type="heading", ordinal=ordinal, title=text,
                    text_content=text, section=section,
                    parent_ordinal=parent_ord,
                    metadata={"level": level},
                ))
                heading_ordinals.append(ordinal)
            else:
                result.units.append(ContentUnit(
                    unit_type="paragraph", ordinal=ordinal,
                    text_content=text,
                    section=" > ".join(section_stack) if section_stack else None,
                    parent_ordinal=current_parent(),
                ))
            ordinal += 1
        elif child.tag == qn("w:tbl"):
            table = Table(child, doc)
            if not table.rows:
                continue
            header = _dedup_row_cells(table.rows[0])
            rows = [_dedup_row_cells(row) for row in table.rows[1:]]
            table_idx += 1
            col_end = _col_letter(max(1, len(header)))
            cell_range = f"A1:{col_end}{len(rows) + 1}"
            obj = TabularObject(
                table_name=f"表{table_idx}",
                columns=header,
                rows=rows,
                cell_range=cell_range,
                description="从 DOCX 抽取的结构化表格",
            )
            result.tables.append(obj)

            # Index table in 20-row slices so large tables remain fully searchable
            header_line = " | ".join(header)
            batch_size = 20
            if not rows:
                result.units.append(ContentUnit(
                    unit_type="table", ordinal=ordinal,
                    title=obj.table_name,
                    text_content=header_line,
                    section=" > ".join(section_stack) if section_stack else None,
                    cell_range=cell_range,
                    parent_ordinal=current_parent(),
                    metadata={"table_index": table_idx - 1, "row_count": 0},
                ))
                ordinal += 1
            else:
                for start in range(0, len(rows), batch_size):
                    chunk_rows = rows[start:start + batch_size]
                    slice_range = f"A{start + 2}:{col_end}{start + len(chunk_rows) + 1}" if start > 0 else cell_range
                    preview = header_line + "\n" + "\n".join(" | ".join(r) for r in chunk_rows)
                    meta = {"table_index": table_idx - 1, "row_count": len(rows), "row_offset": start}
                    result.units.append(ContentUnit(
                        unit_type="table", ordinal=ordinal,
                        title=obj.table_name,
                        text_content=preview,
                        section=" > ".join(section_stack) if section_stack else None,
                        cell_range=slice_range,
                        parent_ordinal=current_parent(),
                        metadata=meta,
                    ))
                    ordinal += 1

    # Embedded images (word/media/*): OCR each into ocr_text units so
    # image-only DOCX (e.g. scanned MAS docs) becomes searchable instead
    # of needs_ocr.  Failures recorded, never silently dropped.
    _ocr_embedded_images(result, path, ordinal)
    result.metadata["paragraph_count"] = len(result.units)
    result.metadata["table_count"] = len(result.tables)
    return result


_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif"}


def _ocr_embedded_images(result: ParsedDocument, path: Path,
                         ordinal: int) -> None:
    import logging
    import os
    import zipfile
    log = logging.getLogger("knowbase.docx_parser")
    if os.getenv("KNOWBASE_DOCX_OCR", "1").strip().lower() in (
            "0", "false", "no", "off"):
        return
    try:
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist()
                     if n.startswith("word/media/")
                     and Path(n).suffix.lower() in _IMAGE_SUFFIXES]
            blobs = [(n, zf.read(n)) for n in names]
    except Exception as exc:  # noqa: BLE001 - recorded
        result.metadata["embedded_image_error"] = f"{type(exc).__name__}: {exc}"
        return
    # Embedded Visio drawings carry real text in vsdx page XML -- extract
    # it directly (EMF previews are not OCR-able raster images).
    try:
        with zipfile.ZipFile(path) as zf:
            vsdx = [(n, zf.read(n)) for n in zf.namelist()
                    if n.startswith("word/embeddings/")
                    and n.lower().endswith(".vsdx")]
    except Exception:
        vsdx = []
    for name, data in vsdx:
        try:
            texts = _extract_vsdx_texts(data)
        except Exception as exc:  # noqa: BLE001 - recorded
            result.metadata.setdefault("embedded_vsdx_failed", {})[name] = str(exc)
            continue
        if texts:
            result.units.append(ContentUnit(
                unit_type="paragraph", ordinal=ordinal,
                title=f"内嵌 Visio 图文本（{Path(name).name}）",
                text_content="\n".join(texts),
                metadata={"source": "docx_embedded_vsdx",
                          "embedded_file": name,
                          "shape_text_count": len(texts)}))
            ordinal += 1
    if vsdx:
        result.metadata["embedded_vsdx_count"] = len(vsdx)
    if not blobs:
        return
    from .ocr_parser import ocr_image_bytes
    done, failed = 0, {}
    for name, data in blobs:
        outcome = ocr_image_bytes(data, Path(name).suffix)
        if outcome["text"]:
            result.units.append(ContentUnit(
                unit_type="ocr_text", ordinal=ordinal,
                title=f"内嵌图片 OCR（{Path(name).name}）",
                text_content=outcome["text"],
                metadata={"ocr_mean_confidence": outcome["mean_confidence"],
                          "ocr_line_count": outcome["line_count"],
                          "ocr_source": "docx_embedded_image",
                          "embedded_image": name,
                          "ocr_low_confidence": outcome["low_confidence"]}))
            ordinal += 1
            done += 1
        else:
            failed[name] = f"{outcome['ocr_status']}: {outcome['reason']}"
    result.metadata["embedded_image_count"] = len(blobs)
    result.metadata["embedded_image_ocr_done"] = done
    if failed:
        result.metadata["embedded_image_ocr_failed"] = failed
    if done == 0:
        result.metadata["needs_ocr"] = True
        log.warning("DOCX %s: %d embedded image(s), none OCRed",
                    path.name, len(blobs))


def _extract_vsdx_texts(data: bytes) -> list[str]:
    """Text shapes from an embedded Visio .vsdx (zip of page XML)."""
    import html as _html
    import io
    import zipfile
    texts: list[str] = []
    with zipfile.ZipFile(io.BytesIO(data)) as vz:
        for name in vz.namelist():
            if "/pages/page" in name and name.endswith(".xml"):
                xml = vz.read(name).decode("utf-8", errors="ignore")
                for raw in re.findall(r"<Text[^>]*>(.*?)</Text>", xml, re.S):
                    clean = _clean(_html.unescape(re.sub(r"<[^>]+>", " ", raw)))
                    if clean:
                        texts.append(clean)
    return texts
