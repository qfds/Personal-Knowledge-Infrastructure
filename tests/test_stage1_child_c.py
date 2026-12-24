"""Stage 1 child-C VM tests (S1-09/S1-11/S1-14).

Stdlib only. openpyxl / pypdf / python-pptx are NOT installed in the VM, so
they are stubbed in sys.modules before the parsers are imported. The CSV
path of text_parser and the config loader need no stubs.

Run:  python3 tests/test_stage1_child_c.py        (from the copy root)
"""
import csv
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path

COPY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COPY_ROOT))

# ---------------------------------------------------------------- stubs
# -- openpyxl stub ------------------------------------------------------
class _FakeWS:
    def __init__(self, rows, sheet_state="visible"):
        self._rows = rows
        self.sheet_state = sheet_state

    def iter_rows(self, values_only=True):
        yield from self._rows


class _FakeWB:
    def __init__(self, sheets):
        self._sheets = sheets
        self.sheetnames = list(sheets)

    def __getitem__(self, name):
        return self._sheets[name]

    def close(self):
        pass


_FAKE_WB = {"val": None, "fml": None}


def _fake_load_workbook(filename=None, data_only=True, read_only=True):
    return _FAKE_WB["val"] if data_only else _FAKE_WB["fml"]


_openpyxl = types.ModuleType("openpyxl")
_openpyxl.load_workbook = _fake_load_workbook
sys.modules["openpyxl"] = _openpyxl


# -- pypdf stub ---------------------------------------------------------
class _FakePage:
    def __init__(self, text):
        self._text = text

    def extract_text(self):
        return self._text


class _FakeReader:
    def __init__(self, pages, metadata=None):
        self.pages = pages
        self.metadata = metadata or {}


_FAKE_PDF_READER = None


class _FakePdfReader:
    def __new__(cls, *args, **kwargs):
        return _FAKE_PDF_READER


_pypdf = types.ModuleType("pypdf")
_pypdf.PdfReader = _FakePdfReader
sys.modules["pypdf"] = _pypdf


# -- python-pptx stub ---------------------------------------------------
class _FakeCell:
    def __init__(self, text):
        self.text = text


class _FakeRow:
    def __init__(self, texts):
        self.cells = [_FakeCell(t) for t in texts]


class _FakeTable:
    def __init__(self, rows):
        self.rows = [_FakeRow(r) for r in rows]


class _FakePara:
    def __init__(self, text):
        self.text = text


class _FakeTextFrame:
    def __init__(self, texts):
        self.paragraphs = [_FakePara(t) for t in texts]


class _FakeShape:
    def __init__(self, table=None, text=None):
        self.has_table = table is not None
        self.table = table
        self.has_text_frame = text is not None
        self.text_frame = _FakeTextFrame(text or [])


class _FakeShapes(list):
    def __init__(self, shapes, title=None):
        super().__init__(shapes)
        self.title = title


class _FakeSlide:
    def __init__(self, shapes):
        self.shapes = shapes
        self.has_notes_slide = False
        self.notes_slide = None


class _FakePrs:
    def __init__(self, slides):
        self.slides = slides


_FAKE_PRS = None


class _FakePresentation:
    def __new__(cls, *args, **kwargs):
        return _FAKE_PRS


_pptx = types.ModuleType("pptx")
_pptx.Presentation = _FakePresentation
sys.modules["pptx"] = _pptx

# ---------------------------------------------------------------- imports
from backend.app.config import (  # noqa: E402
    _coerce_config,
    get_security_config,
    load_config,
)
from backend.app.parsers.excel_parser import parse_excel  # noqa: E402
from backend.app.parsers.pdf_parser import parse_pdf  # noqa: E402
from backend.app.parsers.ppt_parser import parse_pptx  # noqa: E402
from backend.app.parsers.text_parser import parse_text_like  # noqa: E402


def _truncs(result, kind=None):
    recs = result.metadata.get("truncations", [])
    return [r for r in recs if kind is None or r["kind"] == kind]


class TestExcelTruncation(unittest.TestCase):
    def _set_wb(self, val_rows, fml_rows=None):
        _FAKE_WB["val"] = _FakeWB({"Sheet1": _FakeWS(val_rows)})
        _FAKE_WB["fml"] = _FakeWB({"Sheet1": _FakeWS(fml_rows if fml_rows is not None else val_rows)})

    def test_table_rows_over_2000(self):
        rows = [("h1", "h2")] + [(f"r{i}", f"v{i}") for i in range(1, 2501)]
        self._set_wb(rows)
        res = parse_excel(Path("book.xlsx"))
        self.assertTrue(res.metadata.get("truncated"))
        rec = _truncs(res, "table_rows")
        self.assertEqual(len(rec), 1)
        self.assertEqual(rec[0]["original_count"], 2500)
        self.assertEqual(rec[0]["kept_count"], 2000)
        self.assertEqual(rec[0]["position"]["first_dropped_index"], 2000)
        self.assertEqual(rec[0]["position"]["first_dropped_data_row"], 2001)
        self.assertEqual(rec[0]["position"]["first_dropped_sheet_row"], 2002)
        self.assertEqual(len(res.tables[0].rows), 2000)
        # Table ContentUnits still cover ALL rows (2500 / 25 = 100 units).
        self.assertEqual(len([u for u in res.units if u.unit_type == "table"]), 100)
        self.assertEqual(_truncs(res, "sheet_rows"), [])
        # Record survives the canonical JSON the ingest path writes.
        self.assertEqual(res.to_canonical()["metadata"]["truncations"], res.metadata["truncations"])

    def test_sheet_scan_cap_over_5000(self):
        rows = [("h1", "h2")] + [(f"r{i}", f"v{i}") for i in range(1, 5101)]
        self._set_wb(rows)
        res = parse_excel(Path("big.xlsx"))
        rec = _truncs(res, "sheet_rows")
        self.assertEqual(len(rec), 1)
        self.assertIsNone(rec[0]["original_count"])
        self.assertEqual(rec[0]["kept_count"], 5000)
        self.assertTrue(rec[0]["more_rows_exist"])
        self.assertEqual(rec[0]["position"], {"scanned_rows": 5000, "first_unread_row": 5001})
        # Only the first 5000 iterated rows were read: 4999 data rows.
        trec = _truncs(res, "table_rows")
        self.assertEqual(len(trec), 1)
        self.assertEqual(trec[0]["original_count"], 4999)
        # Sheet unit metadata surfaces the scan-cap record.
        sheet_unit = [u for u in res.units if u.unit_type == "sheet"][0]
        self.assertEqual(sheet_unit.metadata["truncation"]["kind"], "sheet_rows")

    def test_sheet_exactly_5000_rows_no_truncation(self):
        rows = [("h1", "h2")] + [(f"r{i}", f"v{i}") for i in range(1, 5000)]
        self._set_wb(rows)
        res = parse_excel(Path("edge.xlsx"))
        self.assertEqual(_truncs(res, "sheet_rows"), [])

    def test_formulas_over_500(self):
        val = [("h1", "h2")] + [(f"r{i}", f"v{i}") for i in range(1, 601)]
        fml = [("h1", "h2")] + [(f"=SUM(A{i}:B{i})", f"v{i}") for i in range(1, 601)]
        self._set_wb(val, fml)
        res = parse_excel(Path("f.xlsx"))
        rec = _truncs(res, "formulas")
        self.assertEqual(len(rec), 1)
        self.assertEqual(rec[0]["original_count"], 600)
        self.assertEqual(rec[0]["kept_count"], 500)
        self.assertEqual(rec[0]["position"]["first_dropped_index"], 500)
        self.assertEqual(len(res.tables[0].formulas), 500)


class TestCsvTruncation(unittest.TestCase):
    def test_csv_over_2000_rows(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "data.csv"
            with open(p, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["h1", "h2"])
                for i in range(1, 2101):
                    w.writerow([f"r{i}", f"v{i}"])
            res = parse_text_like(p)
        self.assertTrue(res.metadata.get("truncated"))
        rec = _truncs(res, "table_rows")
        self.assertEqual(len(rec), 1)
        self.assertEqual(rec[0]["original_count"], 2100)
        self.assertEqual(rec[0]["kept_count"], 2000)
        self.assertEqual(rec[0]["position"]["first_dropped_data_row"], 2001)
        self.assertEqual(rec[0]["position"]["first_dropped_sheet_row"], 2002)
        self.assertEqual(len(res.tables[0].rows), 2000)
        self.assertEqual(len([u for u in res.units if u.unit_type == "table"]), 84)  # 2100/25


class TestPdfTruncation(unittest.TestCase):
    def _set_pdf(self, text):
        global _FAKE_PDF_READER
        _FAKE_PDF_READER = _FakeReader([_FakePage(text)])

    def test_page_over_4000_chars(self):
        text = "x" * 5000
        self._set_pdf(text)
        res = parse_pdf(Path("doc.pdf"))
        self.assertTrue(res.metadata.get("truncated"))
        rec = _truncs(res, "page_text")
        self.assertEqual(len(rec), 1)
        self.assertEqual(rec[0]["original_count"], 5000)
        self.assertEqual(rec[0]["kept_count"], 400)
        self.assertEqual(rec[0]["position"]["char_offset"], 400)
        self.assertEqual(rec[0]["position"]["dropped_chars"], 4600)
        page_unit = [u for u in res.units if u.unit_type == "page"][0]
        self.assertEqual(page_unit.text_content, "x" * 400 + "\n…")
        self.assertTrue(page_unit.metadata["truncated"])
        self.assertEqual(page_unit.metadata["full_length"], 5000)
        # Child paragraph units retain the full page text.
        paras = [u for u in res.units if u.unit_type == "paragraph"]
        self.assertTrue(any(text[650:1250] in u.text_content for u in paras))

    def test_page_exactly_4000_chars_no_truncation(self):
        self._set_pdf("y" * 4000)
        res = parse_pdf(Path("doc.pdf"))
        self.assertNotIn("truncated", res.metadata)
        self.assertEqual([u for u in res.units if u.unit_type == "page"][0].text_content, "y" * 4000)

    def test_page_4001_chars_truncated(self):
        self._set_pdf("z" * 4001)
        res = parse_pdf(Path("doc.pdf"))
        rec = _truncs(res, "page_text")
        self.assertEqual(len(rec), 1)
        self.assertEqual(rec[0]["original_count"], 4001)
        self.assertEqual(rec[0]["position"]["dropped_chars"], 3601)


class TestPptPreviewCap(unittest.TestCase):
    def test_preview_cap_is_not_data_loss(self):
        global _FAKE_PRS
        rows = [["h1", "h2"]] + [[f"r{i}", f"v{i}"] for i in range(1, 26)]
        tbl = _FakeTable(rows)
        _FAKE_PRS = _FakePrs([_FakeSlide(_FakeShapes([_FakeShape(table=tbl)]))])
        res = parse_pptx(Path("deck.pptx"))
        self.assertEqual(len(res.tables[0].rows), 25)  # full data kept
        self.assertNotIn("truncated", res.metadata)  # NOT a PARTIAL trigger
        unit = [u for u in res.units if u.unit_type == "table"][0]
        self.assertTrue(unit.metadata["preview_truncated"])
        self.assertEqual(unit.metadata["preview_rows_kept"], 20)
        self.assertEqual(unit.metadata["preview_rows_total"], 25)
        self.assertEqual(unit.metadata["preview_first_dropped_index"], 20)
        # Preview text itself shows only the first 20 data rows.
        self.assertIn("r20", unit.text_content)
        self.assertNotIn("r21", unit.text_content)


class TestConfigDefaults(unittest.TestCase):
    def test_models_yaml_values(self):
        cfg = load_config(COPY_ROOT / "backend" / "config" / "models.yaml")
        self.assertEqual(cfg["llm"]["max_tokens"], 2048)
        self.assertEqual(cfg["llm"]["timeout_seconds"], 180)
        self.assertTrue(cfg["security"]["redact_pii"])
        self.assertEqual(cfg["embedding"]["model_name"], "BAAI/bge-m3")
        self.assertEqual(cfg["embedding"]["dimension"], 1024)
        self.assertEqual(cfg["reranker"]["model_name"], "BAAI/bge-reranker-v2-m3")
        self.assertTrue(cfg["reranker"]["enabled"])
        self.assertEqual(cfg["security"]["cloud_allowed_levels"], ["L1", "L2"])
        sec = get_security_config(cfg)
        self.assertTrue(sec["redact_pii"])
        # No real keys in the template.
        for prov in cfg["llm"]["providers"].values():
            self.assertEqual(prov.get("api_key", ""), "")

    def test_redact_pii_defaults_true_when_absent(self):
        self.assertTrue(_coerce_config({})["security"]["redact_pii"])
        self.assertTrue(get_security_config({})["redact_pii"])

    def test_explicit_false_still_wins(self):
        # The "模型与安全" page switch saves an explicit value; it must keep working.
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "models.yaml"
            p.write_text("security:\n  redact_pii: false\n", encoding="utf-8")
            self.assertFalse(load_config(p)["security"]["redact_pii"])
            self.assertFalse(get_security_config(load_config(p))["redact_pii"])

    def test_explicit_true_loads(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "models.yaml"
            p.write_text("security:\n  redact_pii: true\n", encoding="utf-8")
            self.assertTrue(load_config(p)["security"]["redact_pii"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
