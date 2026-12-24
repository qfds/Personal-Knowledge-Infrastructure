"""Plain text, Markdown, HTML, CSV, JSON, XML, and Log parser."""
from __future__ import annotations
import csv
import io
import json
import re
from html.parser import HTMLParser
from pathlib import Path

from ..canonical import ContentUnit, ParsedDocument, TabularObject


class _HTMLText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self._skip = False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip = True

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self._skip = False
        if tag in ("p", "br", "div", "li", "h1", "h2", "h3", "h4", "tr"):
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def _read_text_smart(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _col_letter(n: int) -> str:
    out = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out.append(chr(65 + rem))
    return "".join(reversed(out)) or "A"


def parse_text_like(path: str | Path) -> ParsedDocument:
    path = Path(path)
    ext = path.suffix.lower()
    raw_text = _read_text_smart(path)

    result = ParsedDocument(
        file_name=path.name,
        extension=ext,
        title=path.stem,
        metadata={"parser": "text_parser", "parser_version": "1.0"},
    )

    if ext == ".csv":
        reader = csv.reader(io.StringIO(raw_text))
        rows = [r for r in reader if any(c.strip() for c in r)]
        if rows:
            header = rows[0]
            data_rows = rows[1:]
            cell_range = f"A1:{_col_letter(max(1, len(header)))}{len(rows)}"
            if len(data_rows) > 2000:
                # S1-14: TabularObject.rows keeps the first 2000 data rows.
                # Table ContentUnits below still cover all rows, so the
                # record lives on the document metadata (the carrier the
                # ingest path reads to mark the document PARTIAL).
                result.metadata["truncations"] = [{
                    "kind": "table_rows",
                    "location": path.stem,
                    "truncated": True,
                    "original_count": len(data_rows),
                    "kept_count": 2000,
                    "position": {"first_dropped_index": 2000, "first_dropped_data_row": 2001, "first_dropped_sheet_row": 2002},
                    "note": "TabularObject.rows keeps the first 2000 data rows; table ContentUnits still cover all rows",
                }]
                result.metadata["truncated"] = True
            result.tables.append(TabularObject(
                table_name=path.stem,
                columns=header,
                rows=data_rows[:2000],
                cell_range=cell_range,
                description="CSV 表格文件",
            ))
            header_line = " | ".join(header)
            for i in range(0, max(1, len(data_rows)), 25):
                chunk = data_rows[i:i + 25]
                txt = header_line + "\n" + "\n".join(" | ".join(r) for r in chunk)
                result.units.append(ContentUnit(
                    unit_type="table",
                    ordinal=len(result.units),
                    title=path.stem,
                    text_content=txt,
                    cell_range=cell_range,
                    metadata={"table_index": 0, "row_offset": i},
                ))
        return result

    if ext in (".html", ".htm"):
        parser = _HTMLText()
        parser.feed(raw_text)
        text = re.sub(r"\n{3,}", "\n\n", "".join(parser.parts)).strip()
    elif ext == ".json":
        try:
            obj = json.loads(raw_text)
            text = json.dumps(obj, ensure_ascii=False, indent=2)
        except Exception:
            text = raw_text
    else:
        text = raw_text

    if ext == ".md":
        section_stack: list[str] = []
        heading_ords: list[int] = []
        ordinal = 0
        buf: list[str] = []

        def flush_buf():
            nonlocal ordinal
            txt = "\n".join(buf).strip()
            buf.clear()
            if txt:
                result.units.append(ContentUnit(
                    unit_type="paragraph",
                    ordinal=ordinal,
                    text_content=txt,
                    section=" > ".join(section_stack) if section_stack else None,
                    parent_ordinal=heading_ords[-1] if heading_ords else None,
                ))
                ordinal += 1

        for ln in text.splitlines():
            m = re.match(r"^(#{1,6})\s+(.+)$", ln.strip())
            if m:
                flush_buf()
                lvl = len(m.group(1))
                htxt = m.group(2).strip()
                section_stack = section_stack[: max(0, lvl - 1)]
                heading_ords = heading_ords[: max(0, lvl - 1)]
                section_stack.append(htxt)
                parent_ord = heading_ords[-1] if heading_ords else None
                result.units.append(ContentUnit(
                    unit_type="heading",
                    ordinal=ordinal,
                    title=htxt,
                    text_content=htxt,
                    section=" > ".join(section_stack),
                    parent_ordinal=parent_ord,
                    metadata={"level": lvl},
                ))
                heading_ords.append(ordinal)
                ordinal += 1
            elif not ln.strip():
                flush_buf()
            else:
                buf.append(ln)
        flush_buf()
        return result

    blocks = [b.strip() for b in re.split(r"\n{2,}", text) if b.strip()]
    if len(blocks) <= 1 and len(text) > 1000:
        blocks = [text[i:i + 800] for i in range(0, len(text), 700)]
    for i, b in enumerate(blocks):
        result.units.append(ContentUnit(
            unit_type="paragraph",
            ordinal=i,
            text_content=b,
        ))
    return result
