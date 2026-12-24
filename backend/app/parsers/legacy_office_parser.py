"""Legacy Office parsers (.doc/.xls/.ppt) + Outlook .msg, pure-Python only.

Fidelity honesty (stage-2 coverage semantics):
- .xls via xlrd: structured (sheets/cells/dates). xlrd returns cached
  formula results, not formula text; that limitation is recorded.
- .msg via extract-msg: structured headers/body/attachment list.
- .doc via olefile + FIB/piece-table: body text paragraphs recovered,
  but styles/tables/headers/footers/footnotes are NOT reconstructed.
- .ppt via olefile + record walk: text atoms grouped by slide container
  when identifiable; layout/tables/charts are NOT reconstructed.
Encrypted or corrupt files raise ValueError with an explicit reason;
parsers never silently return empty success.
"""
from __future__ import annotations

import re
import struct
from pathlib import Path

from ..canonical import ContentUnit, ParsedDocument, TabularObject
from .attachments import attachment_stats, parse_attachments

PARSER_VERSION = "1.0"


def _col_letter(n: int) -> str:
    out = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out.append(chr(65 + rem))
    return "".join(reversed(out)) or "A"


def _record_truncation(result: ParsedDocument, record: dict) -> None:
    result.metadata.setdefault("truncations", []).append(record)
    result.metadata["truncated"] = True


# ---------------------------------------------------------------- .xls ----
def parse_xls(path: str | Path) -> ParsedDocument:
    import xlrd

    path = Path(path)
    try:
        wb = xlrd.open_workbook(str(path), on_demand=True)
    except Exception as exc:
        raise ValueError(f".xls 打开失败（损坏或加密）: {exc}") from exc

    result = ParsedDocument(
        file_name=path.name,
        extension=".xls",
        title=path.stem,
        metadata={
            "parser": "legacy_xls_parser",
            "parser_version": PARSER_VERSION,
            "sheets": wb.sheet_names(),
            "sheet_count": wb.nsheets,
            "formula_note": "xlrd 只提供公式缓存值，不提供公式文本",
            "empty_sheets": [],
        },
    )
    ordinal = 0
    nonempty = 0
    try:
        for s_idx in range(wb.nsheets):
            sh = wb.sheet_by_index(s_idx)
            sname = sh.name
            is_hidden = getattr(sh, "visibility", 0) != 0
            raw_rows: list[list[str]] = []
            date_cells = 0
            error_cells = 0
            for r in range(sh.nrows):
                vals: list[str] = []
                for c in range(sh.ncols):
                    cell = sh.cell(r, c)
                    if cell.ctype == xlrd.XL_CELL_DATE:
                        try:
                            dt = xlrd.xldate_as_datetime(cell.value, wb.datemode)
                            vals.append(dt.strftime("%Y-%m-%d")
                                        if dt.time().isoformat() == "00:00:00"
                                        else dt.strftime("%Y-%m-%d %H:%M:%S"))
                            date_cells += 1
                        except Exception:
                            vals.append(str(cell.value))
                    elif cell.ctype == xlrd.XL_CELL_ERROR:
                        vals.append(f"#ERR({cell.value})")
                        error_cells += 1
                    elif cell.ctype == xlrd.XL_CELL_BOOLEAN:
                        vals.append("TRUE" if cell.value else "FALSE")
                    elif cell.ctype == xlrd.XL_CELL_NUMBER:
                        v = cell.value
                        vals.append(str(int(v)) if float(v).is_integer() else repr(v))
                    else:
                        vals.append(str(cell.value).strip())
                if any(vals):
                    raw_rows.append(vals)
            if not raw_rows:
                result.metadata["empty_sheets"].append(sname)
                continue
            nonempty += 1
            max_cols = max(len(r) for r in raw_rows)
            norm_rows = [r + [""] * (max_cols - len(r)) for r in raw_rows]
            header, data_rows = norm_rows[0], norm_rows[1:]
            if len(data_rows) > 2000:
                _record_truncation(result, {
                    "kind": "table_rows", "location": sname, "truncated": True,
                    "original_count": len(data_rows), "kept_count": 2000,
                    "position": {"first_dropped_index": 2000},
                    "note": "TabularObject.rows keeps first 2000 data rows; units cover all rows",
                })
            col_end = _col_letter(max(1, max_cols))
            cell_range = f"A1:{col_end}{len(norm_rows)}"
            t_idx = len(result.tables)
            result.tables.append(TabularObject(
                table_name=sname, sheet_name=sname, cell_range=cell_range,
                columns=header, rows=data_rows[:2000],
                description=f"Excel 97-2003 工作表 {sname}" + ("（隐藏）" if is_hidden else ""),
            ))
            sheet_ord = ordinal
            header_line = " | ".join(header)
            result.units.append(ContentUnit(
                unit_type="sheet", ordinal=ordinal, title=sname,
                text_content=f"工作表: {sname} ({cell_range})\n列名: {header_line}",
                sheet_name=sname, section=sname, cell_range=cell_range,
                metadata={"hidden": is_hidden, "row_count": len(data_rows),
                          "date_cells": date_cells, "error_cells": error_cells},
            ))
            ordinal += 1
            for start in range(0, len(data_rows), 25):
                slice_rows = data_rows[start:start + 25]
                slice_range = f"A{start + 2}:{col_end}{start + len(slice_rows) + 1}"
                text = f"[{sname} {slice_range}]\n{header_line}\n" + "\n".join(
                    " | ".join(r) for r in slice_rows)
                result.units.append(ContentUnit(
                    unit_type="table", ordinal=ordinal, title=sname,
                    text_content=text, sheet_name=sname, section=sname,
                    cell_range=slice_range, parent_ordinal=sheet_ord,
                    metadata={"table_index": t_idx, "row_offset": start,
                              "row_count": len(data_rows)},
                ))
                ordinal += 1
            wb.unload_sheet(s_idx)
    finally:
        wb.release_resources()
    result.metadata["table_count"] = len(result.tables)
    result.metadata["nonempty_sheet_count"] = nonempty
    if not result.units:
        raise ValueError(".xls 无可解析内容（全部工作表为空）")
    return result


# ---------------------------------------------------------------- .msg ----
def _html_to_text(raw: str) -> str:
    from .email_parser import _html_to_text as conv
    return conv(raw)


def parse_msg(path: str | Path, _depth: int = 0) -> ParsedDocument:
    import extract_msg

    path = Path(path)
    try:
        msg = extract_msg.openMsg(str(path))
    except Exception as exc:
        raise ValueError(f".msg 打开失败（损坏或加密）: {exc}") from exc
    try:
        subject = (msg.subject or path.stem).strip()
        sender = (msg.sender or "").strip()
        recipients = (msg.to or "").strip()
        cc = (msg.cc or "").strip()
        date_val = msg.date
        date_str = date_val.isoformat() if hasattr(date_val, "isoformat") else str(date_val or "")
        message_id = (getattr(msg, "messageId", None) or "").strip()
        body_text = (msg.body or "").strip()
        if not body_text:
            html = getattr(msg, "htmlBody", None)
            if html:
                if isinstance(html, bytes):
                    html = html.decode("utf-8", "replace")
                body_text = _html_to_text(html)
        att_items = []
        for att in msg.attachments or []:
            name = getattr(att, "longFilename", None) or getattr(att, "shortFilename", None) or "unnamed"
            data = getattr(att, "data", None)
            att_items.append({
                "filename": name,
                "content_type": getattr(att, "mimetype", None) or "",
                "data": bytes(data) if isinstance(data, (bytes, bytearray)) else None,
            })
    finally:
        msg.close()

    att_units, att_tables, attachments = parse_attachments(
        att_items, parent_subject=subject, parent_message_id=message_id,
        depth=_depth)
    att_stats = attachment_stats(attachments)

    header_summary = f"主题: {subject}\n发件人: {sender}\n收件人: {recipients}"
    if cc:
        header_summary += f"\n抄送: {cc}"
    if date_str:
        header_summary += f"\n时间: {date_str}"
    if attachments:
        header_summary += f"\n附件: {', '.join(a['filename'] for a in attachments)}"

    result = ParsedDocument(
        file_name=path.name, extension=".msg", title=subject,
        emails=[{
            "message_id": message_id,
            "thread_key": message_id or subject,
            "sender": sender, "recipients": recipients, "cc": cc,
            "subject": subject, "sent_at": date_str,
            "in_reply_to": "", "attachments": attachments,
        }],
        metadata={
            "parser": "legacy_msg_parser", "parser_version": PARSER_VERSION,
            **att_stats,
            "has_body": bool(body_text),
            "coverage_note": "邮件头/正文/附件清单/附件内容四部分",
        },
    )
    result.units.append(ContentUnit(
        unit_type="email_header", ordinal=0, title=subject,
        text_content=header_summary, section=subject,
        metadata={"sender": sender, "sent_at": date_str},
    ))
    ordinal = 1
    if body_text:
        for p in [x.strip() for x in re.split(r"\n{2,}", body_text) if x.strip()]:
            result.units.append(ContentUnit(
                unit_type="email_body", ordinal=ordinal, text_content=p,
                section=subject, parent_ordinal=0,
            ))
            ordinal += 1
    for u in att_units:
        u.ordinal = ordinal
        u.parent_ordinal = 0
        result.units.append(u)
        ordinal += 1
    result.tables.extend(att_tables)
    return result


# ---------------------------------------------------------------- .doc ----
def _doc_piece_text(word_stream: bytes, table_stream: bytes) -> str | None:
    """MS-DOC piece table extraction. Returns None if structure unusable."""
    if len(word_stream) < 0x1AA:
        return None
    flags = struct.unpack_from("<H", word_stream, 0x0A)[0]
    f_encrypted = flags & 0x0100
    if f_encrypted:
        raise ValueError(".doc 已加密，无法解析")
    # FIB fcClx / lcbClx at offset 0x01A2 (FibRgFcLcb97)
    try:
        fc_clx, lcb_clx = struct.unpack_from("<II", word_stream, 0x01A2)
    except struct.error:
        return None
    if lcb_clx == 0 or fc_clx + lcb_clx > len(table_stream):
        return None
    clx = table_stream[fc_clx:fc_clx + lcb_clx]
    pos = 0
    pcdt = None
    while pos < len(clx):
        tag = clx[pos]
        if tag == 0x01:  # Prc
            if pos + 3 > len(clx):
                return None
            cb = struct.unpack_from("<H", clx, pos + 1)[0]
            pos += 3 + cb
        elif tag == 0x02:  # Pcdt
            if pos + 5 > len(clx):
                return None
            lcb = struct.unpack_from("<I", clx, pos + 1)[0]
            pcdt = clx[pos + 5:pos + 5 + lcb]
            break
        else:
            return None
    if pcdt is None or len(pcdt) < 4:
        return None
    n_pieces = (len(pcdt) - 4) // 12
    if n_pieces <= 0:
        return None
    cps = struct.unpack_from(f"<{n_pieces + 1}I", pcdt, 0)
    parts: list[str] = []
    pcd_base = (n_pieces + 1) * 4
    for i in range(n_pieces):
        char_count = cps[i + 1] - cps[i]
        if char_count <= 0:
            continue
        pcd = pcdt[pcd_base + i * 8:pcd_base + (i + 1) * 8]
        if len(pcd) < 8:
            return None
        fc = struct.unpack_from("<I", pcd, 2)[0]
        compressed = bool(fc & 0x40000000)
        fc &= 0x3FFFFFFF
        if compressed:
            raw = word_stream[fc // 2:fc // 2 + char_count]
            parts.append(raw.decode("cp1252", "replace"))
        else:
            raw = word_stream[fc:fc + char_count * 2]
            parts.append(raw.decode("utf-16-le", "replace"))
    text = "".join(parts)
    return text or None


def _clean_doc_text(text: str) -> str:
    text = text.replace("\r", "\n").replace("\x0b", "\n").replace("\x0c", "\n")
    text = re.sub(r"[\x00-\x08\x0e-\x1f]", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def parse_doc(path: str | Path) -> ParsedDocument:
    import olefile

    path = Path(path)
    if not olefile.isOleFile(str(path)):
        raise ValueError(".doc 不是有效的 OLE 复合文档（损坏或实为改名文件）")
    ole = olefile.OleFileIO(str(path))
    try:
        if not ole.exists("WordDocument"):
            raise ValueError(".doc 缺少 WordDocument 流（损坏或加密）")
        word_stream = ole.openstream("WordDocument").read()
        flags = struct.unpack_from("<H", word_stream, 0x0A)[0] if len(word_stream) >= 12 else 0
        table_name = "1Table" if (flags & 0x0200) else "0Table"
        text = None
        method = None
        if ole.exists(table_name):
            table_stream = ole.openstream(table_name).read()
            text = _doc_piece_text(word_stream, table_stream)
            if text:
                method = "piece_table"
        if not text:
            # Fallback: printable-run scan of the WordDocument stream.
            raw = word_stream.decode("utf-16-le", "replace")
            runs = re.findall(r"[\u0020-\u007e\u00a0-\uffff]{8,}", raw)
            text = "\n".join(r.strip() for r in runs if r.strip())
            method = "stream_scan_fallback"
    finally:
        ole.close()
    text = _clean_doc_text(text or "")
    if not text:
        raise ValueError(".doc 未提取到正文文本（可能加密、损坏或纯图片文档）")
    result = ParsedDocument(
        file_name=path.name, extension=".doc", title=path.stem,
        metadata={
            "parser": "legacy_doc_parser", "parser_version": PARSER_VERSION,
            "extraction_method": method,
            "fidelity": "low",
            "limitations": "仅正文文本段落；样式/表格结构/页眉页脚/脚注/图片未重建",
            "coverage_note": "覆盖率分母无法可靠定义，标 NULL",
        },
    )
    ordinal = 0
    for p in [x.strip() for x in re.split(r"\n{2,}|\n", text) if x.strip()]:
        result.units.append(ContentUnit(
            unit_type="paragraph", ordinal=ordinal, text_content=p,
            section=path.stem,
            metadata={"extraction_method": method},
        ))
        ordinal += 1
    if not result.units:
        raise ValueError(".doc 未提取到正文文本")
    return result


# ---------------------------------------------------------------- .ppt ----
_RT_SLIDE_CONTAINER = 1006
_RT_TEXT_CHARS_ATOM = 4000
_RT_TEXT_BYTES_ATOM = 4001


def _ppt_walk(data: bytes, start: int, end: int, slide_no: int | None,
              out: list[tuple[int | None, str]], depth: int = 0) -> None:
    pos = start
    while pos + 8 <= end and depth < 32:
        ver_inst, rec_type, rec_len = struct.unpack_from("<HHI", data, pos)
        rec_ver = ver_inst & 0x000F
        body_start = pos + 8
        body_end = min(body_start + rec_len, end)
        if rec_type == _RT_TEXT_CHARS_ATOM:
            txt = data[body_start:body_end].decode("utf-16-le", "replace")
            if txt.strip():
                out.append((slide_no, txt))
        elif rec_type == _RT_TEXT_BYTES_ATOM:
            txt = data[body_start:body_end].decode("cp1252", "replace")
            if txt.strip():
                out.append((slide_no, txt))
        elif rec_ver == 0x0F:  # container record
            child_slide = slide_no
            if rec_type == _RT_SLIDE_CONTAINER:
                out.append((None, "\x00SLIDE\x00"))
            _ppt_walk(data, body_start, body_end, child_slide, out, depth + 1)
        pos = body_start + rec_len
        if rec_len == 0 and rec_ver != 0x0F:
            break


def parse_ppt(path: str | Path) -> ParsedDocument:
    import olefile

    path = Path(path)
    if not olefile.isOleFile(str(path)):
        raise ValueError(".ppt 不是有效的 OLE 复合文档（损坏或实为改名文件）")
    ole = olefile.OleFileIO(str(path))
    try:
        if not ole.exists("PowerPoint Document"):
            raise ValueError(".ppt 缺少 PowerPoint Document 流（损坏或加密）")
        data = ole.openstream("PowerPoint Document").read()
    finally:
        ole.close()
    raw: list[tuple[int | None, str]] = []
    _ppt_walk(data, 0, len(data), None, raw)
    # Group by slide markers; text before first marker goes to slide 1 bucket 0.
    slides: list[list[str]] = [[]]
    for _, txt in raw:
        if txt == "\x00SLIDE\x00":
            slides.append([])
        else:
            cleaned = _clean_doc_text(txt)
            if cleaned:
                slides[-1].append(cleaned)
    slides = [s for s in slides if s]
    if not slides:
        raise ValueError(".ppt 未提取到文本（可能加密、损坏或纯图片演示）")
    result = ParsedDocument(
        file_name=path.name, extension=".ppt", title=path.stem,
        metadata={
            "parser": "legacy_ppt_parser", "parser_version": PARSER_VERSION,
            "extraction_method": "record_walk_text_atoms",
            "fidelity": "low",
            "slide_count": len(slides),
            "limitations": "仅文本框文字按幻灯片容器粗分；版式/表格/图表/备注未重建",
            "coverage_note": "覆盖率分母无法可靠定义，标 NULL",
        },
    )
    ordinal = 0
    for s_idx, parts in enumerate(slides, start=1):
        title_text = parts[0].split("\n")[0][:80] if parts else ""
        result.units.append(ContentUnit(
            unit_type="slide", ordinal=ordinal, title=title_text,
            text_content=f"Slide {s_idx}" + (f": {title_text}" if title_text else ""),
            slide_no=s_idx, section=f"Slide {s_idx}",
        ))
        slide_ord = ordinal
        ordinal += 1
        for p in parts:
            result.units.append(ContentUnit(
                unit_type="slide_text", ordinal=ordinal, text_content=p,
                slide_no=s_idx, section=f"Slide {s_idx}",
                parent_ordinal=slide_ord,
            ))
            ordinal += 1
    return result
