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

    result.metadata["paragraph_count"] = len(result.units)
    result.metadata["table_count"] = len(result.tables)
    return result
