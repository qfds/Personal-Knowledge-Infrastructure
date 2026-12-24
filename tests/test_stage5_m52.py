"""M5-2 three-state abstention calibration tests (synthetic, no API)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.abstention import (  # noqa: E402
    CALIBRATED_RERANKER_MODEL, CALIBRATION_ACTIVE, MEAN3_ABSTAIN_MAX,
    abstention_answer,
    compute_signals, joint_gate_evaluate,
    joint_gate_evaluate_owner_20261223, parse_declared_decision,
    reconcile_decision, signal_gate)

def execution(scores):
    return {"layers": [{"layer_name": "rerank",
                        "candidates": [{"score": s} for s in scores]}]}

def test_signals_from_pool():
    hits = [{"id": "1", "text": "预算 100 万元", "rerank_score": 0.9,
             "payload": {"document_id": "d1"}}]
    sig = compute_signals("预算是多少", hits, execution([0.9, 0.8, 0.7, 0.1]), hits)
    assert sig["score_source"] == "pool_rerank"
    assert sig["rerank_top1"] == 0.9 and abs(sig["rerank_mean3"] - 0.8) < 1e-9
    assert sig["query_coverage_ecr_proxy"] is not None
    assert sig["distinct_docs_final"] == 1

def test_gate_floor_and_c2_clause():
    low = {"rerank_mean3": MEAN3_ABSTAIN_MAX - 0.01}
    g = signal_gate(low, CALIBRATED_RERANKER_MODEL)
    # rolled back: floor recorded but never forces abstention
    assert not CALIBRATION_ACTIVE and not g["forced_abstain"]
    assert not g["calibration_active"] and "rolled back" in g["reason"]
    high = {"rerank_mean3": 0.9}
    assert not signal_gate(high, CALIBRATED_RERANKER_MODEL)["forced_abstain"]
    # C2: reranker change disables gate + flags recalibration (12.1)
    g2 = signal_gate(low, "some/other-reranker")
    assert not g2["forced_abstain"] and g2["recalibration_required"]

def test_parse_and_reconcile():
    assert parse_declared_decision("【决策：部分回答】\nx") == "PARTIAL"
    assert parse_declared_decision("no decision") is None
    fa = {"facts": [{"fact_type": "DIRECT", "validation_status": "VALID"},
                    {"fact_type": "UNCONFIRMED", "validation_status": "VALID"}]}
    gate = signal_gate({"rerank_mean3": 0.9}, CALIBRATED_RERANKER_MODEL)
    d = reconcile_decision("【决策：部分回答】\n可确认部分。尚待补充材料确认：其余。",
                           {"rerank_mean3": 0.9}, gate, fa)
    assert d["decision"] == "PARTIAL" and d["consistency_flags"] == []
    # partial without valid direct / with abstention marker is flagged
    d2 = reconcile_decision("【决策：部分回答】\n知识库中没有足够材料。",
                            {}, gate, {"facts": []})
    assert "partial_without_valid_direct_or_derived" in d2["consistency_flags"]
    assert "answer_or_partial_with_abstention_marker" in d2["consistency_flags"]
    # gate override wins over declared
    gate_low = {"forced_abstain": True, "reason": "synthetic"}
    d3 = reconcile_decision(abstention_answer(), {"rerank_mean3": 0.01},
                            gate_low, fa, llm_called=False)
    assert d3["decision"] == "ABSTAIN" and d3["source"] == "signal_gate"

def test_abstention_template():
    a = abstention_answer()
    assert a.startswith("【决策：不足拒答】")
    assert "没有足够" in a and "[UNCONFIRMED]" in a

def test_joint_gates():
    before = {"false_abstention": 30, "wrong_answer": 16,
              "should_abstain_correct": 25, "core_fact_coverage": 0.259}
    ok = dict(before, false_abstention=28)
    assert joint_gate_evaluate(before, ok)["all_pass"]
    for key, val in [("false_abstention", 30), ("wrong_answer", 17),
                     ("should_abstain_correct", 24),
                     ("core_fact_coverage", 0.25)]:
        bad = dict(ok); bad[key] = val
        assert not joint_gate_evaluate(before, bad)["all_pass"], key


def test_owner_gate_20261223():
    # Owner-approved 2026-12-23 absolute gate; original gate above
    # (test_joint_gates) is preserved and still fails these numbers.
    cand = {"false_abstention": 8, "wrong_answer": 17,
            "should_abstain_correct": 24, "core_fact_coverage": 0.2407}
    assert joint_gate_evaluate_owner_20261223(cand)["all_pass"]
    for key, val in [("false_abstention", 30), ("wrong_answer", 18),
                     ("should_abstain_correct", 23),
                     ("core_fact_coverage", 0.2406)]:
        bad = dict(cand); bad[key] = val
        assert not joint_gate_evaluate_owner_20261223(bad)["all_pass"], key


def test_honest_partial_caliber():
    from app.abstention import reconcile_decision
    gate = {"forced_abstain": False, "reason": "off"}
    facts = {"facts": [
        {"fact_type": "DIRECT", "validation_status": "VALID"},
        {"fact_type": "UNCONFIRMED", "validation_status": "VALID"}]}
    ans = ("【决策：部分回答】\n已确认部分 [证据1]。\n"
           "尚待补充材料确认：其余限定。\n事实分级清单：\n"
           "- [DIRECT] x [证据1] 引文：「y」\n"
           "- [UNCONFIRMED] z 缺失证据：w")
    d = reconcile_decision(ans, {}, gate, facts)
    assert d["decision"] == "PARTIAL" and d["honest_partial"] is True, d
    # partial without unconfirmed listing is NOT honest partial
    ans2 = "【决策：部分回答】\n只有确认部分 [证据1]。"
    d2 = reconcile_decision(ans2, {}, gate, facts)
    assert d2["honest_partial"] is False, d2
    # no declaration but explicit honest-partial structure -> PARTIAL
    ans3 = ("已确认部分 [证据1]。\n尚待补充材料确认：其余。")
    d3 = reconcile_decision(ans3, {}, gate, facts)
    assert d3["decision"] == "PARTIAL" and d3["honest_partial"] is True, d3
    # topical material with no valid direct support stays non-honest
    d4 = reconcile_decision(ans, {}, gate, {"facts": [
        {"fact_type": "UNCONFIRMED", "validation_status": "VALID"}]})
    assert d4["honest_partial"] is False, d4


def test_prompt_and_wiring():
    llm = (ROOT / "backend/app/llm.py").read_text(encoding="utf-8")
    assert "m5-4c-honest-partial-v1" in llm
    for phrase in ("事实分级清单", "知识库中没有足够材料",
                   "标 DERIVED", "尚待补充材料确认",
                   "不得把主题相关", "不得冒充完整回答",
                   "【决策：部分回答】"):
        assert phrase in llm, phrase
    main = (ROOT / "backend/app/main.py").read_text(encoding="utf-8")
    assert "signal_gate" in main and '"decision": decision' in main
    fe = (ROOT / "frontend/index.html").read_text(encoding="utf-8")
    assert "fa.decision" in fe and "信号门禁" in fe

if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
    print("all m5-2 tests passed")
