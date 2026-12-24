"""PPTX parser using python-pptx: slide parent units, text shapes, tables, speaker notes."""
from __future__ import annotations
from pathlib import Path

from pptx import Presentation

from ..canonical import ContentUnit, ParsedDocument, TabularObject


def _col_letter(n: int) -> str:
    out = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out.append(chr(65 + rem))
    return "".join(reversed(out)) or "A"


def parse_pptx(path: str | Path) -> ParsedDocument:
    path = Path(path)
    prs = Presentation(str(path))
    result = ParsedDocument(
        file_name=path.name,
        extension=path.suffix.lower(),
        title=path.stem,
        metadata={"parser": "ppt_parser", "parser_version": "1.0", "slide_count": len(prs.slides)},
    )

    ordinal = 0
    for s_idx, slide in enumerate(prs.slides, start=1):
        title_text = ""
        if slide.shapes.title and getattr(slide.shapes.title, "text", ""):
            title_text = slide.shapes.title.text.strip()
        slide_label = f"Slide {s_idx}" + (f": {title_text}" if title_text else "")

        body_parts: list[str] = []
        slide_tables: list[TabularObject] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                txt = "\n".join(p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip())
                if txt and txt != title_text:
                    body_parts.append(txt)
            if shape.has_table:
                tbl = shape.table
                rows_all = [[c.text.strip() for c in r.cells] for r in tbl.rows]
                if rows_all:
                    header = rows_all[0]
                    data_rows = rows_all[1:]
                    cell_range = f"A1:{_col_letter(max(1, len(header)))}{len(rows_all)}"
                    slide_tables.append(TabularObject(
                        table_name=f"Slide{s_idx}_表{len(slide_tables)+1}",
                        columns=header,
                        rows=data_rows,
                        cell_range=cell_range,
                        description=f"PPT 第 {s_idx} 页表格",
                    ))

        notes_text = ""
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes_text = slide.notes_slide.notes_text_frame.text.strip()

        combined = "\n".join(p for p in [title_text, *body_parts, (f"[演讲者备注]\n{notes_text}" if notes_text else "")] if p)
        if not combined and not slide_tables:
            continue

        slide_ord = ordinal
        result.units.append(ContentUnit(
            unit_type="slide",
            ordinal=ordinal,
            title=slide_label,
            text_content=combined or slide_label,
            slide_no=s_idx,
            section=slide_label,
        ))
        ordinal += 1

        for tbl in slide_tables:
            t_idx = len(result.tables)
            result.tables.append(tbl)
            preview = " | ".join(tbl.columns) + "\n" + "\n".join(" | ".join(r) for r in tbl.rows[:20])
            tbl_meta: dict = {"table_index": t_idx, "row_count": len(tbl.rows)}
            if len(tbl.rows) > 20:
                # Preview cap only: TabularObject.rows keeps every row, so
                # this is NOT data loss and does NOT mark the document
                # truncated/PARTIAL; it is recorded here so the preview
                # limit is explicit instead of silent.
                tbl_meta["preview_truncated"] = True
                tbl_meta["preview_rows_kept"] = 20
                tbl_meta["preview_rows_total"] = len(tbl.rows)
                tbl_meta["preview_first_dropped_index"] = 20
            result.units.append(ContentUnit(
                unit_type="table",
                ordinal=ordinal,
                title=tbl.table_name,
                text_content=preview,
                slide_no=s_idx,
                section=slide_label,
                cell_range=tbl.cell_range,
                parent_ordinal=slide_ord,
                metadata=tbl_meta,
            ))
            ordinal += 1

    result.metadata["table_count"] = len(result.tables)
    return result
