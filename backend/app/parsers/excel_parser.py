"""Excel parser (.xlsx / .xlsm) using openpyxl: formulas + cached values + Parquet export."""
from __future__ import annotations
from pathlib import Path

from openpyxl import load_workbook

from ..canonical import ContentUnit, ParsedDocument, TabularObject


def _col_letter(n: int) -> str:
    out = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out.append(chr(65 + rem))
    return "".join(reversed(out)) or "A"


def _fmt(v) -> str:
    if v is None:
        return ""
    return str(v).strip()


def _record_truncation(result: ParsedDocument, record: dict) -> None:
    """S1-14: record a silent truncation on the parser result.

    Records live on ``result.metadata["truncations"]`` (one dict per site)
    and ``result.metadata["truncated"]`` is set True. TabularObject has no
    metadata field, so the document-level list is the carrier the ingest
    path reads to mark the document PARTIAL (see parent contract).
    """
    result.metadata.setdefault("truncations", []).append(record)
    result.metadata["truncated"] = True


def parse_excel(path: str | Path, parquet_dir: Path | None = None, file_stem_id: str | None = None) -> ParsedDocument:
    path = Path(path)
    wb_val = load_workbook(filename=str(path), data_only=True, read_only=True)
    wb_fml = load_workbook(filename=str(path), data_only=False, read_only=True)

    result = ParsedDocument(
        file_name=path.name,
        extension=path.suffix.lower(),
        title=path.stem,
        metadata={"parser": "excel_parser", "parser_version": "1.0", "sheets": wb_val.sheetnames},
    )

    ordinal = 0
    try:
        for sname in wb_val.sheetnames:
            ws_v = wb_val[sname]
            ws_f = wb_fml[sname]
            is_hidden = getattr(ws_v, "sheet_state", "visible") != "visible"

            raw_rows: list[list[str]] = []
            formulas: list[dict] = []
            sheet_rows_truncated = False
            for r_idx, (row_v, row_f) in enumerate(zip(ws_v.iter_rows(values_only=True), ws_f.iter_rows(values_only=True)), start=1):
                if r_idx > 5000:
                    # S1-14: the sheet has more than 5000 rows; row 5001+
                    # was never read. The exact total is unknown (counting
                    # it would defeat the read cap), so original_count is
                    # None and more_rows_exist is True.
                    sheet_rows_truncated = True
                    break
                vals = [_fmt(c) for c in row_v]
                if any(vals):
                    raw_rows.append(vals)
                for c_idx, fv in enumerate(row_f, start=1):
                    if isinstance(fv, str) and fv.startswith("="):
                        formulas.append({
                            "cell": f"{_col_letter(c_idx)}{r_idx}",
                            "formula": fv,
                            "cached": _fmt(row_v[c_idx - 1]) if c_idx - 1 < len(row_v) else "",
                        })
            if sheet_rows_truncated:
                sheet_trunc_record = {
                    "kind": "sheet_rows",
                    "location": sname,
                    "truncated": True,
                    "original_count": None,
                    "kept_count": 5000,
                    "more_rows_exist": True,
                    "position": {"scanned_rows": 5000, "first_unread_row": 5001},
                    "note": "sheet read stopped at the 5000-row scan cap; exact total unknown",
                }
                _record_truncation(result, sheet_trunc_record)
            else:
                sheet_trunc_record = None

            if not raw_rows:
                continue

            max_cols = max(len(r) for r in raw_rows)
            norm_rows = [r + [""] * (max_cols - len(r)) for r in raw_rows]
            header = norm_rows[0]
            data_rows = norm_rows[1:]
            if len(data_rows) > 2000:
                _record_truncation(result, {
                    "kind": "table_rows",
                    "location": sname,
                    "truncated": True,
                    "original_count": len(data_rows),
                    "kept_count": 2000,
                    "position": {"first_dropped_index": 2000, "first_dropped_data_row": 2001, "first_dropped_sheet_row": 2002},
                    "note": "TabularObject.rows keeps the first 2000 data rows; table ContentUnits and the parquet export still cover all rows",
                })
            if len(formulas) > 500:
                _record_truncation(result, {
                    "kind": "formulas",
                    "location": sname,
                    "truncated": True,
                    "original_count": len(formulas),
                    "kept_count": 500,
                    "position": {"first_dropped_index": 500},
                })
            col_end = _col_letter(max(1, max_cols))
            cell_range = f"A1:{col_end}{len(norm_rows)}"

            parquet_uri = None
            if parquet_dir is not None and data_rows:
                try:
                    import pandas as pd
                    parquet_dir.mkdir(parents=True, exist_ok=True)
                    safe_sheet = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in sname)
                    pq_name = f"{file_stem_id or path.stem}_{safe_sheet}.parquet"
                    pq_path = parquet_dir / pq_name
                    cols = [h if h else f"col_{i+1}" for i, h in enumerate(header)]
                    # deduplicate column names for parquet
                    seen_cols: dict[str, int] = {}
                    uniq_cols = []
                    for c in cols:
                        cnt = seen_cols.get(c, 0)
                        seen_cols[c] = cnt + 1
                        uniq_cols.append(c if cnt == 0 else f"{c}_{cnt+1}")
                    df = pd.DataFrame(data_rows, columns=uniq_cols)
                    df.to_parquet(pq_path, index=False)
                    parquet_uri = str(pq_path)
                except Exception:
                    parquet_uri = None

            t_idx = len(result.tables)
            tbl = TabularObject(
                table_name=sname,
                sheet_name=sname,
                cell_range=cell_range,
                columns=header,
                rows=data_rows[:2000],
                formulas=formulas[:500],
                data_artifact_uri=parquet_uri,
                description=f"Excel 工作表 {sname}" + ("（隐藏）" if is_hidden else ""),
            )
            result.tables.append(tbl)

            sheet_ord = ordinal
            header_line = " | ".join(header)
            result.units.append(ContentUnit(
                unit_type="sheet",
                ordinal=ordinal,
                title=sname,
                text_content=f"工作表: {sname} ({cell_range})\n列名: {header_line}",
                sheet_name=sname,
                section=sname,
                cell_range=cell_range,
                metadata={"hidden": is_hidden, "row_count": len(data_rows), "formula_count": len(formulas), **({"truncation": sheet_trunc_record} if sheet_trunc_record is not None else {})},
            ))
            ordinal += 1

            batch_size = 25
            for start in range(0, len(data_rows), batch_size):
                slice_rows = data_rows[start:start + batch_size]
                slice_range = f"A{start + 2}:{col_end}{start + len(slice_rows) + 1}"
                text = f"[{sname} {slice_range}]\n{header_line}\n" + "\n".join(" | ".join(r) for r in slice_rows)
                result.units.append(ContentUnit(
                    unit_type="table",
                    ordinal=ordinal,
                    title=sname,
                    text_content=text,
                    sheet_name=sname,
                    section=sname,
                    cell_range=slice_range,
                    parent_ordinal=sheet_ord,
                    metadata={"table_index": t_idx, "row_offset": start, "row_count": len(data_rows)},
                ))
                ordinal += 1
    finally:
        wb_val.close()
        wb_fml.close()

    result.metadata["table_count"] = len(result.tables)
    return result
