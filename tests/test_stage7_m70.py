"""Stage 7 M7-0 synthetic tests (plain asserts, dell has no pytest).
Run: python tests/test_stage7_m70.py  (from repo root)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from m7_evidence_organize import (boundary_flags, conflict_candidates,
                                  evidence_map, layered_facts, split_aspects)


def test_split():
    assert len(split_aspects("密码要求是什么？有测试记录证明吗？")) == 2
    assert len(split_aspects("激活服务器一共有多少台？")) == 1
    assert split_aspects("") == []


def test_trigger_missing_side():
    ev = [{"doc_id": "d1", "file": "a.docx",
           "text": "OEM激活日志自动抓取工具通过定时任务收取日志并上传。"}]
    em = evidence_map(
        "OEM 激活日志自动抓取工具的工作原理是什么？"
        "旧版测试方案用什么场景验证自动收取日志工具正常？", ev)
    assert em["missing_side_trigger"] is True, em
    assert "测试方案" in (em["supplementary_query"] or "")


def test_no_trigger_bilateral_covered():
    ev = [{"doc_id": "d1", "file": "a.docx",
           "text": "首次登录须修改默认密码，新密码最少六位含特殊字符数字大小写字母，安全问题一旦设置不可修改。"},
          {"doc_id": "d2", "file": "b.pdf",
           "text": "测试记录与测试用例：找回密码安全问题找回通过，常规登录修改密码通过，首次登录修改密码通过，设置密码保护问题通过。"}]
    em = evidence_map("首次登录的密码与安全问题要求是什么？这些要求有测试记录证明验证过吗？", ev)
    assert em["missing_side_trigger"] is False, em


def test_single_aspect_never_triggers():
    em = evidence_map("量子计算机的退相干时间是多少？",
                      [{"doc_id": "d1", "file": "x", "text": "无关文本"}])
    assert em["missing_side_trigger"] is False


def test_conflict_candidate():
    ev = [{"doc_id": "d1", "file": "a", "text": "部署激活服务器共计36台。"},
          {"doc_id": "d2", "file": "b", "text": "部署激活服务器共计28台。"},
          {"doc_id": "d3", "file": "c", "text": "部署激活服务器共计36台。"}]
    conf = conflict_candidates(ev)
    assert len(conf) == 1 and conf[0]["values"] == ["28", "36"], conf
    same = conflict_candidates(ev[:1] + [ev[2]])
    assert same == []


def test_layered_invalid_stays_invalid():
    fa = {"facts": [
        {"fact_id": "F1", "fact_type": "DIRECT", "fact_text": "x",
         "validation_status": "VALID"},
        {"fact_id": "F2", "fact_type": "DIRECT", "fact_text": "y",
         "validation_status": "INVALID",
         "validation_errors": ["quote_not_substring_of_cited_evidence"]},
        {"fact_id": "F3", "fact_type": "UNCONFIRMED", "fact_text": "z",
         "validation_status": "VALID", "uncertainty": "缺交付记录"}]}
    out = layered_facts(fa)
    assert out["counts"]["DIRECT"] == 1 and out["invalid_count"] == 1
    assert out["counts"]["UNCONFIRMED"] == 1


def test_boundary_flags():
    layered = layered_facts({"facts": [
        {"fact_id": "F1", "fact_type": "DIRECT", "fact_text": "x",
         "validation_status": "VALID"}]})
    flags = boundary_flags({"expected_abstention": True,
                            "detected_abstention": False,
                            "core_fact_coverage": 0}, layered)
    assert "should_abstain_but_valid_direct_present" in flags


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("ALL PASS")
