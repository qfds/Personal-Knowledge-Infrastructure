"""Unit & API smoke tests for KnowBase V1.1 improvements."""
from __future__ import annotations
import io
import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.parsers.router import parse_document
from app.retrieval.text_utils import query_tsquery
from app.llm import apply_security_gate, mask_providers, redact_text

TMP = Path(__file__).resolve().parents[2] / ".tmptemp" / "unit_tests"


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if TMP.exists():
            shutil.rmtree(TMP)
        TMP.mkdir(parents=True)

    @classmethod
    def tearDownClass(cls):
        if TMP.exists():
            shutil.rmtree(TMP, ignore_errors=True)

    def test_tsquery_sanitization(self):
        q = query_tsquery("client's C:\\path (V1.0) & test:foo|bar!")
        self.assertNotIn("'", q.replace("''", "").replace("' '", "").strip("'").replace("' | '", ""))
        # Every token inside single quotes must not contain raw ' or \ or :
        for tok in q.split(" | "):
            inner = tok.strip("'")
            self.assertFalse(any(ch in inner for ch in ("'", "\\", ":", "&", "|", "(", ")")))

    def test_security_gate_and_redaction(self):
        hits = [
            {"id": "1", "text": "公开资料内容", "payload": {"sensitivity": "L1"}},
            {"id": "2", "text": "联系人张三 13812345678 邮箱 a@b.com", "payload": {"sensitivity": "L2"}},
            {"id": "3", "text": "机密合同报价", "payload": {"sensitivity": "L3"}},
        ]
        cloud_cfg = {"key": "deepseek", "base_url": "https://api.deepseek.com/v1"}
        kept, audit = apply_security_gate(hits, cloud_cfg, security_mode="standard")
        self.assertEqual([x["id"] for x in kept], ["1", "2"])
        self.assertEqual(audit["blocked_count"], 1)

        kept_strict, audit_strict = apply_security_gate(hits, cloud_cfg, security_mode="strict_local")
        self.assertEqual(kept_strict, [])
        self.assertTrue(audit_strict["blocked_all"])

        local_cfg = {"key": "custom", "base_url": "http://127.0.0.1:11434/v1"}
        kept_local, _ = apply_security_gate(hits, local_cfg, security_mode="standard")
        self.assertEqual(len(kept_local), 3)

        redacted, cnt = redact_text("电话 13900001111 密钥 sk-1234567890abcdef")
        self.assertEqual(cnt, 2)
        self.assertIn("[手机已脱敏]", redacted)
        self.assertIn("[密钥已脱敏]", redacted)

    def test_mask_providers(self):
        m = mask_providers({"deepseek": {"name": "DS", "api_key": "sk-1234567890abcdef"}})
        self.assertNotIn("api_key", m["deepseek"])
        self.assertTrue(m["deepseek"]["has_api_key"])
        self.assertEqual(m["deepseek"]["api_key_masked"], "sk-1****cdef")

    def test_multi_format_parsers(self):
        # Markdown
        md_p = TMP / "sample.md"
        md_p.write_text("# 标题一\n\n第一段正文。\n\n## 子标题\n\n第二段正文。", encoding="utf-8")
        md_doc = parse_document(md_p)
        self.assertGreaterEqual(len(md_doc.units), 4)
        self.assertEqual(md_doc.units[1].parent_ordinal, 0)

        # CSV
        csv_p = TMP / "sample.csv"
        csv_p.write_text("客户,到期日,数量\nAcme,2025-05-01,12\n", encoding="utf-8")
        csv_doc = parse_document(csv_p)
        self.assertEqual(len(csv_doc.tables), 1)
        self.assertEqual(csv_doc.tables[0].columns, ["客户", "到期日", "数量"])

        # EML
        eml_p = TMP / "sample.eml"
        eml_p.write_text(
            "From: alice@example.com\nTo: bob@example.com\nSubject: Re: 项目进度\nMessage-ID: <m1@ex>\n\n测试邮件正文段落。",
            encoding="utf-8",
        )
        eml_doc = parse_document(eml_p)
        self.assertEqual(eml_doc.title, "Re: 项目进度")
        self.assertEqual(len(eml_doc.emails), 1)
        self.assertGreaterEqual(len(eml_doc.units), 2)

        # XLSX
        import openpyxl
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Budget"
        ws.append(["项目", "预算"])
        ws.append(["PKI", "=100+200"])
        xlsx_p = TMP / "sample.xlsx"
        wb.save(xlsx_p)
        xlsx_doc = parse_document(xlsx_p)
        self.assertEqual(len(xlsx_doc.tables), 1)
        self.assertEqual(xlsx_doc.tables[0].formulas[0]["formula"], "=100+200")

        # PPTX
        from pptx import Presentation
        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = "项目汇报"
        slide.placeholders[1].text = "完成 V1 核心能力"
        slide.notes_slide.notes_text_frame.text = "内部备注内容"
        pptx_p = TMP / "sample.pptx"
        prs.save(pptx_p)
        pptx_doc = parse_document(pptx_p)
        self.assertEqual(len(pptx_doc.units), 1)
        self.assertIn("内部备注内容", pptx_doc.units[0].text_content)


if __name__ == "__main__":
    unittest.main(verbosity=2)
