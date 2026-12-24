"""Stage5 M5-1 fact grading tests. Plain asserts (dell has no pytest):
python tests/test_stage5_m51.py
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.fea import assess_answer_facts, fact_distribution, parse_fact_block  # noqa: E402
from app.llm import MockLLM, PROMPT_VERSION, SYSTEM_PROMPT  # noqa: E402

EV = [{"id": "u1", "text": "备份周期为每日增量、每周全量。保留30天。",
       "payload": {"document_id": "d1", "version_id": "v1"},
       "block_id": "blk_1",
       "source_hash": hashlib.sha256("原文".encode()).hexdigest()},
      {"id": "u2", "text": "恢复演练每季度一次。",
       "payload": {"document_id": "d2", "version_id": "v2"},
       "block_id": "blk_2"}]

ANS = """正文 [证据1]。

事实分级清单：
- [DIRECT] 备份为每日增量 [证据1] 引文：「备份周期为每日增量」
- [DERIVED] 保留约4.3周 [证据1] 推导：30天/7天每=4.3周 引文：「保留30天」
- [INFERENCE] 演练频率可能不足 [证据2] 依据：每季度一次且无月度演练记录 引文：「恢复演练每季度一次」
- [UNCONFIRMED] 异地副本位置 缺失证据：无异地副本说明
"""


def main():
    r = assess_answer_facts(ANS, EV)
    assert r["parse_errors"] == [], r
    assert [f["validation_status"] for f in r["facts"]] == ["VALID"] * 4, r
    ref = r["facts"][0]["evidence_refs"][0]
    assert ref["block_id"] == "blk_1" and ref["document_version"] == "v1"
    assert ref["document_id"] == "d1" and ref["source_hash"]
    assert EV[0]["text"][ref["char_start"]:ref["char_end"]] == "备份周期为每日增量"
    span = ref["quote_spans"][0]
    assert span["hash"] == hashlib.sha256(span["text"].encode()).hexdigest()
    assert r["quote_substring_check"] == {"checked": 3, "passed": 3, "rate": 1.0}
    d = r["distribution"]
    assert d["by_type"] == {"DIRECT": 1, "DERIVED": 1, "INFERENCE": 1,
                            "UNCONFIRMED": 1}
    assert d["direct_derived_share"] == 0.5
    assert d["observation_line_provisional"]["status"] == "provisional_not_a_gate"

    # Non-compliant facts are INVALID, never downgraded to another grade.
    bad = ANS + "- [DIRECT] 编造 [证据1] 引文：「不存在的原文」\n" \
                "- [DERIVED] 无推导 [证据1] 引文：「保留30天」\n" \
                "- [INFERENCE] 无依据 [证据1] 引文：「保留30天」\n" \
                "- [UNCONFIRMED] 没说缺什么\n" \
                "- [DIRECT] 越界引用 [证据9] 引文：「保留30天」\n" \
                "- [DIRECT] 无引文 [证据1]\n"
    r2 = assess_answer_facts(bad, EV)
    inv = [f for f in r2["facts"] if f["validation_status"] == "INVALID"]
    assert len(inv) == 6, r2["facts"]
    assert [f["fact_type"] for f in inv] == [
        "DIRECT", "DERIVED", "INFERENCE", "UNCONFIRMED", "DIRECT", "DIRECT"]
    errs = [e for f in inv for e in f["validation_errors"]]
    for want in ("quote_not_substring_of_cited_evidence",
                 "derived_missing_derivation", "inference_missing_basis",
                 "unconfirmed_missing_missing_evidence",
                 "citation_out_of_range:[证据9]", "missing_quote"):
        assert want in errs, (want, errs)
    assert r2["invalid_facts"] == [f["fact_id"] for f in inv]

    # Format drift: no bullet / numbered / bold markers still parse.
    drift = ("事实分级清单：\n"
             "[DIRECT] 甲 [证据1] 引文：「备份周期为每日增量」\n"
             "2. [DIRECT] 乙 [证据1] 引文：「保留30天」\n"
             "- **[UNCONFIRMED]** 丙 缺失证据：无说明\n")
    rd = assess_answer_facts(drift, EV)
    assert rd["parse_errors"] == [] and len(rd["facts"]) == 3, rd
    assert all(f["validation_status"] == "VALID" for f in rd["facts"]), rd

    # Missing block / missing block_id are explicit, not silent.
    assert parse_fact_block("只有正文")[1] == ["missing_fact_block"]
    no_block = [dict(EV[0], block_id="")]
    r3 = assess_answer_facts(ANS, no_block + EV[1:])
    assert "missing_block_id" in r3["facts"][0]["validation_errors"]
    assert r3["facts"][0]["validation_status"] == "INVALID"

    # Quote must match the CITED evidence, not just any evidence.
    cross = "事实分级清单：\n- [DIRECT] 串引 [证据2] 引文：「保留30天」\n"
    r4 = assess_answer_facts(cross, EV)
    assert r4["facts"][0]["validation_status"] == "INVALID"

    # Prompt contract + mock output parse/validate.
    assert PROMPT_VERSION == "m5-4c-honest-partial-v1"  # honest-partial caliber 2026-12-23
    for token in ("事实分级清单", "[DIRECT]", "[DERIVED]", "[INFERENCE]",
                  "[UNCONFIRMED]", "逐字复制", "不得用推断填充"):
        assert token in SYSTEM_PROMPT, token
    mock = MockLLM()
    ans = mock.chat("q", [{"id": "u1", "text": "第一行原文内容\n第二行"}])
    rm = assess_answer_facts(ans, [dict(EV[0], text="第一行原文内容\n第二行")])
    assert rm["facts"][0]["validation_status"] == "VALID", rm
    ans0 = mock.chat("q", [])
    assert assess_answer_facts(ans0, [])["facts"][0]["fact_type"] == "UNCONFIRMED"

    # Frontend renders badges + INVALID from fact_assessment; migration pair.
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    for token in ("fact-badge", "fact-invalid", "d.fact_assessment",
                  "factSummaryHTML"):
        assert token in html, token
    mig = ROOT / "backend" / "db" / "migrations"
    assert "fact_assessment" in (mig / "008_fact_assessment.sql").read_text()
    assert "DROP COLUMN" in (mig / "008_fact_assessment_rollback.sql").read_text()

    # Distribution keeps UNCONFIRMED and INFERENCE separate.
    dd = fact_distribution(r["facts"])
    assert dd["by_type"]["UNCONFIRMED"] == 1 and dd["by_type"]["INFERENCE"] == 1
    print("test_stage5_m51 OK")


if __name__ == "__main__":
    main()
