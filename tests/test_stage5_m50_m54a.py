"""Stage5 M5-0 + M5-4a synthetic tests. Run: python -m pytest tests/test_stage5_m50_m54a.py
or plain: python tests/test_stage5_m50_m54a.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.llm import redact_text          # noqa: E402
from app import fea                       # noqa: E402

# (text, secret_substring_that_must_not_survive)
POSITIVE = [
    ("联系人电话13800000000请回电", "13800000000"),
    ("电话：138 0013 8000。", "138 0013 8000"),
    ("手机138-0013-8000", "138-0013-8000"),
    ("国际号码+8613900000000联系", "13900000000"),
    ("身份证号110101199001011234已登记", "110101199001011234"),
    ("证件11010119900101123X核验", "11010119900101123X"),
    ("邮箱zhang.san@example.com发送", "zhang.san@example.com"),
    ("密钥sk-abcdefghijklmnop1234勿外传", "sk-abcdefghijklmnop1234"),
    ("token nvapi-abcdefghijklmnop", "nvapi-abcdefghijklmnop"),
    ("Authorization Bearer abcdefghijklmnop.qrs", "abcdefghijklmnop"),
    ("api_key=supersecretvalue123 配置", "supersecretvalue123"),
    ("座机010-12345678转接", "010-12345678"),
    ("卡号6222 0202 0202 0202 020 付款", "6222"),
    ("账户6222020202020202020到账", "6222020202020202020"),
]
NEGATIVE = [  # must survive untouched (false-positive check)
    "2026年12月22日召开会议，预算1200万元",
    "Recall@10为0.3241，目标0.45，共81题",
    "版本号v2，文档122份，向量4201个",
    "工单号20261222001已处理",          # 11 digits not starting 1[3-9]
    "金额123456789元",                  # 9 digits
    "第3章第15节，页码123-456",
]


def test_redact_positive():
    hits = 0
    for text, secret in POSITIVE:
        out, n = redact_text(text)
        ok = secret not in out and n >= 1
        hits += ok
        assert ok, f"leaked: {text!r} -> {out!r}"
    assert hits / len(POSITIVE) >= 0.95


def test_redact_negative():
    for text in NEGATIVE:
        out, n = redact_text(text)
        assert out == text and n == 0, f"false positive: {text!r} -> {out!r}"


def test_redact_terms():
    out, n = redact_text("某某客户项目进展顺利", extra_terms=["某某客户"])
    assert "某某客户" not in out and n == 1


def test_prescreen():
    label, sig = fea.prescreen_pair("预算为1200万元", "项目预算为1200万元，已批复")
    assert label == "SUPPORT_CANDIDATE" and not sig["missing_numbers"]
    label, sig = fea.prescreen_pair("预算为1500万元", "项目预算为1200万元")
    assert label == "UNSUPPORTED_CANDIDATE" and sig["missing_numbers"] == ["1500"]
    # storage location does not prove no-cross-border-transfer: prescreen
    # must not call this support (negation mismatch keeps it partial at best)
    label, sig = fea.prescreen_pair("数据不向境外传输", "数据存储在境内机房")
    assert label != "SUPPORT_CANDIDATE"


def test_metrics_and_sampling():
    items = []
    for i in range(40):
        a = fea.Assessment(fact_id=f"f{i}", evidence_id=f"e{i}",
                           prescreen_label="SUPPORT_CANDIDATE" if i < 20 else "PARTIAL_CANDIDATE",
                           human_label="ENTAILS" if i < 18 else "PARTIAL")
        items.append(a)
    rep = fea.calibration_report(items)
    assert rep["prescreen_precision"] == {"num": 18, "den": 20, "rate": 0.9}
    assert rep["prescreen_recall"]["rate"] == 1.0
    assert rep["human_support_rate"]["rate"] == 0.45
    sample = fea.stratified_sample(items, 10)
    assert len(sample) == 10
    assert fea.boss_spotcheck_size(40) == 10
    assert fea.boss_spotcheck_size(200) == 20
    assert fea.boss_spotcheck_size(5) == 5
    agree = fea.agreement_report([("ENTAILS", "ENTAILS"), ("PARTIAL", "IRRELEVANT"),
                                  ("ENTAILS", "ENTAILS"), ("CONTRADICTS", "CONTRADICTS")])
    assert agree["agreement"]["rate"] == 0.75 and agree["kappa"] is not None


def test_fact_validation():
    assert fea.Fact("f1", "剩余资金300万", "DERIVED").validate()
    assert not fea.Fact("f1", "剩余资金300万", "DERIVED",
                        derivation="1200-900=300万元").validate()



# ---- M5-4a acceptance additions (2026-12-22) ----
def test_redact_expanded():
    pos = [("电话138.0013.8000联系", "138.0013.8000"),
           ("手机１３８００１３８０００联系", "１３８００１３８０００"),
           ("座机01012345678转接", "01012345678"),
           ("密码：MySecretPass123请保管", "MySecretPass123"),
           ("密钥: abcdefghijklmnop1234 请保管", "abcdefghijklmnop1234")]
    for text, secret in pos:
        out, n = redact_text(text)
        assert secret not in out and n >= 1, f"leaked {text!r} -> {out!r}"


def test_redact_landline_6digit_and_fullwidth():
    # M5-4b residual classes (owner decision 2026-12-23: fix both).
    pos = [("座机0755-123456请拨打", "0755-123456"),
           ("电话0311-123456联系", "0311-123456"),
           ("座机0755123456转接", "0755123456"),
           ("座机０１０１２３４５６７８转接", "０１０１２３４５６７８"),
           ("电话０７５５－１２３４５６联系", "０７５５－１２３４５６"),
           ("座机010-12345678", "010-12345678")]
    for text, secret in pos:
        out, n = redact_text(text)
        assert secret not in out and n >= 1, f"leaked {text!r} -> {out!r}"
    # False-positive guards: dates, amounts, short codes, version-ish and
    # long order numbers must survive.
    neg = ["日期2026-12-23", "金额123456.78元", "编号123456",
           "版本v2.0.123456", "订单号2026122300123456",
           "比例0.123456", "年份2026年12月", "区号010"]
    for text in neg:
        out, n = redact_text(text)
        assert out == text and n == 0, f"false positive {text!r} -> {out!r}"


def test_gate_l1_and_locator_and_terms_getter():
    from app.llm import apply_security_gate, build_prompt
    from app.config import get_security_config
    sec = get_security_config({"security": {"redact_terms": ["某某客户"]}})
    assert sec["redact_terms"] == ["某某客户"]
    items = [{"id": "l1", "text": "电话13900000000",
              "payload": {"sensitivity": "L1", "file_name": "某某客户-13900000000.txt",
                          "section": "联系人13800000000"}}]
    import app.llm as llm_mod
    orig = llm_mod.get_security_config
    llm_mod.get_security_config = lambda cfg=None: {
        "cloud_allowed_levels": ["L1", "L2"], "redact_pii": True,
        "redact_terms": ["某某客户"]}
    try:
        safe, audit = apply_security_gate(
            items, {"key": "c", "base_url": "https://cloud.example.invalid/v1"})
        prompt = build_prompt("问题", safe)
        for secret in ("13900000000", "13800000000", "某某客户"):
            assert secret not in prompt, secret
        q = llm_mod.redact_question_for_cloud(
            "某某客户电话13800000000", {"key": "c", "base_url": "https://x.invalid/v1"})
        assert "13800000000" not in q and "某某客户" not in q
        q_local = llm_mod.redact_question_for_cloud(
            "电话13800000000", {"key": "c", "base_url": "http://127.0.0.1:9/v1"})
        assert q_local == "电话13800000000"
    finally:
        llm_mod.get_security_config = orig


def test_trace_sanitize_pii():
    from app.db.store import _sanitize_trace
    clean = _sanitize_trace({
        "kind": "chat", "question": "电话13800000000",
        "evidence_snapshot": [{"file_name": "a-13800000000.txt",
                               "text_snapshot": "邮箱zhang.san@example.com 密钥sk-abcdefghijklmnop1234"}]})
    import json as _json
    blob = _json.dumps(clean, ensure_ascii=False)
    for secret in ("13800000000", "zhang.san@example.com", "sk-abcdefghijklmnop1234"):
        assert secret not in blob, secret


def test_fea_contract_complete():
    run = fea.Run("Q1", "r1", model="m", prompt_version="p1",
                  retrieval_params={"final_context": 10}, trace_id="t1",
                  run_version="abc123")
    assert run.to_dict()["retrieval_params"]["final_context"] == 10
    assert not fea.Decision("PARTIAL", reason="部分证据").validate()
    assert fea.Decision("MAYBE").validate()
    ev = fea.EvidenceRef("e1", document_id="d1", document_version="v1",
                         block_id="b1", source_hash="h", char_start=0,
                         char_end=4, quote_spans=[{"start": 0, "end": 4}])
    assert not ev.validate()
    assert fea.EvidenceRef("e2", char_start=5, char_end=1).validate()
    fact = fea.Fact("f1", "事实", "DIRECT", evidence_refs=["e1", "e2"])
    assert fact.evidence_refs == ["e1", "e2"]
    a = fea.Assessment("f1", "e1", human_label="ENTAILS",
                       annotation_status="ANNOTATED")
    a.set_candidate("PARTIAL")
    assert a.human_label == "ENTAILS" and a.candidate_label == "PARTIAL"
    assert not a.validate()
    assert fea.Assessment("f1", "e1", human_label="ENTAILS").validate()
    assert fea.strip_citation_markers("预算1200万[证据3]") == "预算1200万"
    rep = fea.calibration_report([a])
    assert "prescreen_precision" in list(rep["per_stratum"].values())[0]
    a2 = fea.Assessment("f", "e", prescreen_label="PARTIAL_CANDIDATE",
                        prescreen_signals={"negation_mismatch": True},
                        cross_document=True)
    assert fea.stratum_of(a2) == "partial_candidate+negation_or_qualifier+cross_document"


if __name__ == "__main__":
    test_redact_positive(); test_redact_negative(); test_redact_terms()
    test_prescreen(); test_metrics_and_sampling(); test_fact_validation()
    test_redact_expanded(); test_redact_landline_6digit_and_fullwidth()
    test_gate_l1_and_locator_and_terms_getter()
    test_trace_sanitize_pii(); test_fea_contract_complete()
    print(f"ALL PASS redact_hit={len(POSITIVE)}/{len(POSITIVE)} "
          f"false_positive=0/{len(NEGATIVE)}")
