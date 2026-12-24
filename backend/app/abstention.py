"""Stage 5 M5-2: three-state abstention calibration (design sec.6 + sec.12).

Decision states: ANSWER (evidence sufficient) / PARTIAL (answer the
confirmable part, state the missing part explicitly) / ABSTAIN
(insufficient or unresolvable conflict).

Signal discipline (design sec.0.3/6): ECR proxy, rerank score gaps and
core-fact coverability estimates are candidate signals only. They were
validated offline against proxy labels (Gold expected_abstention and
required-evidence-in-Final; no human evidence-sufficiency labels exist
yet, so no signal is claimed to measure sufficiency itself):
- rerank mean-of-top3 AUC 0.824 vs should-abstain, top1 0.814;
  top1-top2 gap AUC 0.452 (useless, recorded, not used for gating);
- query-bigram coverage of Final evidence (ECR proxy) AUC 0.737 vs
  should-abstain and 0.866 vs required-evidence completeness;
- wrong answers mostly had HIGH rerank scores, so no score threshold
  fixes them; only an extreme-low floor is gated deterministically.

C2 RECALIBRATION CLAUSE (design sec.12.1, enforced in code): if the
reranker model changes (M5-3C2 swap or fine-tune), the calibrated
threshold below MUST NOT be reused. signal_gate() auto-disables the
deterministic gate and flags recalibration_required until M5-2
thresholds are re-measured and the four joint gates re-passed
(false abstentions down, wrong answers not up, should-abstain correct
not down, core-fact coverage not down) on the 81-question paired Chat.
"""
from __future__ import annotations

import re

DECISIONS = ("ANSWER", "PARTIAL", "ABSTAIN")
DECISION_LABELS = {"ANSWER": "充分回答", "PARTIAL": "部分回答",
                   "ABSTAIN": "不足拒答"}
_LABEL_TO_DECISION = {v: k for k, v in DECISION_LABELS.items()}

THRESHOLD_VERSION = "m5-2-v1-rolled-back"
# ROLLED BACK 2026-12-22: three-state prompt v1/v2 + signal floor
# failed the four joint gates on 81-question paired Chat at
# Final10/15/20 (wrong 16->29/30/32, core 0.259->0.250/0.250/
# 0.222; false abstentions 30->10/9/9, should-abstain held).
# Production reverted to M5-1 prompt; signals + FEA Decision
# record stay for M5-3/C2 recalibration. Re-enable only after
# recalibration re-passes all four joint gates.
CALIBRATION_ACTIVE = False
# Thresholds are calibrated ONLY for this reranker (see C2 clause above).
CALIBRATED_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RECALIBRATION_REQUIRED_ON_RERANKER_CHANGE = True
# Extreme-low floor: pool rerank mean-of-top3 below this means no
# candidate evidence is semantically close. Offline on M5-1 traces:
# 16/81 below 0.05, 11 should-abstain, 5 should-answer already
# abstaining, 0 answered-correctly affected; forcing abstention there
# changed should-abstain 25->26 with false-abstention/wrong/core
# unchanged. Provisional value, first-round calibration (design 12.2).
MEAN3_ABSTAIN_MAX = 0.05

_DECLARED_RE = re.compile(r"【决策[：:]\s*(充分回答|部分回答|不足拒答)\s*】")
# Same marker family as eval/metrics.py ABSTENTION_MARKERS (frozen
# metric definition); duplicated here so backend never imports eval/.
ABSTENTION_MARKERS = ("没有足够", "知识库中没有", "未找到", "没有找到",
                      "没有相关", "无法回答", "无法确定", "材料不足",
                      "证据不足", "不存在相关", "未提及", "没有提及")


def _norm(text: str) -> str:
    return re.sub(r"[\s，。；：、,.!?！？:;\"'“”‘’()（）\[\]【】]",
                  "", str(text or "")).lower()


def _bigrams(text: str) -> set:
    t = _norm(text)
    return {t[i:i + 2] for i in range(len(t) - 1)} if len(t) >= 2 else set()


def compute_signals(question: str, hits: list, execution: dict | None = None,
                    safe_hits: list | None = None) -> dict:
    """Gold-free candidate signals. Pool rerank scores come from the
    retrieval execution layers when available (diversify may drop top
    pool items from Final); otherwise Final hit scores are used and
    the source is recorded."""
    pool_scores = []
    for layer in (execution or {}).get("layers") or []:
        if layer.get("layer_name") == "rerank":
            pool_scores = sorted(
                (float(c.get("score") or 0.0)
                 for c in layer.get("candidates") or []), reverse=True)
            break
    score_source = "pool_rerank" if pool_scores else "final_hits"
    if not pool_scores:
        pool_scores = sorted(
            (float(h.get("rerank_score", h.get("rrf", 0)) or 0)
             for h in hits or []), reverse=True)
    visible = safe_hits if safe_hits is not None else (hits or [])
    ev_text = " ".join((h.get("text") or "")[:600] for h in visible)
    qb, eb = _bigrams(question), _bigrams(ev_text)
    docs = {(h.get("payload") or {}).get("document_id") for h in visible}
    docs.discard(None)
    def mean(xs):
        return round(sum(xs) / len(xs), 4) if xs else None
    return {
        "score_source": score_source,
        "rerank_top1": round(pool_scores[0], 4) if pool_scores else None,
        "rerank_gap12": (round(pool_scores[0] - pool_scores[1], 4)
                         if len(pool_scores) > 1 else None),
        "rerank_mean3": mean(pool_scores[:3]),
        "rerank_mean10": mean(pool_scores[:10]),
        "rerank_n_gt_05_top10": sum(1 for s in pool_scores[:10] if s > 0.5),
        # ECR proxy: share of question bigrams covered by Final evidence.
        "query_coverage_ecr_proxy": (round(len(qb & eb) / len(qb), 4)
                                     if qb else None),
        "distinct_docs_final": len(docs),
        "final_count": len(visible),
    }


def signal_gate(signals: dict, reranker_model: str | None) -> dict:
    """Deterministic extreme-low floor. Disabled (with explicit flag)
    when the reranker is not the calibrated one: C2 clause."""
    recal = bool(reranker_model) and reranker_model != CALIBRATED_RERANKER_MODEL
    mean3 = (signals or {}).get("rerank_mean3")
    forced = (CALIBRATION_ACTIVE and not recal and mean3 is not None
              and mean3 < MEAN3_ABSTAIN_MAX)
    return {
        "forced_abstain": forced,
        "threshold_version": THRESHOLD_VERSION,
        "mean3_abstain_max": MEAN3_ABSTAIN_MAX,
        "reranker_model": reranker_model,
        "calibrated_reranker_model": CALIBRATED_RERANKER_MODEL,
        "recalibration_required": recal,
        "calibration_active": CALIBRATION_ACTIVE,
        "reason": ("calibration rolled back after joint-gate ""failure; signals recorded only, no forced abstention" if not CALIBRATION_ACTIVE else
                   "reranker changed since calibration; ""deterministic "
                   "gate disabled until M5-2 recalibration + joint "
                   "gates re-pass (design 12.1)" if recal else
                   f"rerank_mean3={mean3} < {MEAN3_ABSTAIN_MAX}: no "
                   "candidate evidence is semantically close" if forced
                   else "signal floor not triggered"),
    }


def parse_declared_decision(answer: str) -> str | None:
    m = _DECLARED_RE.search(answer or "")
    return _LABEL_TO_DECISION[m.group(1)] if m else None


def reconcile_decision(answer: str, signals: dict, gate: dict,
                       fact_assessment: dict | None,
                       llm_called: bool = True,
                       override: dict | None = None) -> dict:
    """Final three-state decision record (FEA Decision, design sec.2).
    The model's declared state is kept verbatim; inconsistencies with
    the fact grading / abstention markers are flagged, never silently
    rewritten. Only the deterministic signal floor overrides."""
    declared = parse_declared_decision(answer)
    facts = (fact_assessment or {}).get("facts") or []
    valid_direct = sum(1 for f in facts
                       if f.get("fact_type") in ("DIRECT", "DERIVED")
                       and f.get("validation_status") == "VALID")
    unconfirmed = sum(1 for f in facts if f.get("fact_type") == "UNCONFIRMED")
    marker = any(m in (answer or "") for m in ABSTENTION_MARKERS)
    flags = []
    if declared is None:
        flags.append("no_declared_decision")
    if declared == "PARTIAL" and unconfirmed == 0:
        flags.append("partial_without_unconfirmed_fact")
    if declared == "PARTIAL" and valid_direct == 0:
        flags.append("partial_without_valid_direct_or_derived")
    if declared == "ANSWER" and unconfirmed > 0:
        flags.append("answer_with_unconfirmed_fact")
    if declared in ("ANSWER", "PARTIAL") and marker:
        flags.append("answer_or_partial_with_abstention_marker")
    if declared == "ABSTAIN" and not marker:
        flags.append("abstain_without_marker_phrase")
    if override:
        # e.g. evidence exists but no local model may read it: that is
        # NOT evidence insufficiency and must not be recorded as such.
        final = override.get("decision", "ABSTAIN")
        source = override.get("source", "override")
    elif gate.get("forced_abstain"):
        final, source = "ABSTAIN", "signal_gate"
    elif declared:
        final, source = declared, "model_declared"
    elif ("尚待补充材料确认" in (answer or "")
          and valid_direct >= 1 and unconfirmed >= 1):
        final, source = "PARTIAL", "marker_fallback"
    elif marker:
        final, source = "ABSTAIN", "marker_fallback"
    else:
        final, source = "ANSWER", "marker_fallback"
    return {
        "schema": "fea-m5-2-decision-v1",
        "decision": final,
        "decision_label": (override or {}).get("label")
                          or DECISION_LABELS.get(final, final),
        "declared_decision": declared,
        "source": source,
        "llm_called": llm_called,
        "signals": signals,
        "gate": gate,
        "valid_direct_or_derived": valid_direct,
        "unconfirmed_facts": unconfirmed,
        "abstention_marker_present": marker,
        # Honest-partial caliber (owner decision 2026-12-23): a PARTIAL
        # that answers only evidence-confirmed parts and explicitly lists
        # the unconfirmed remainder is not an ungrounded wrong answer.
        "honest_partial": bool(
            final == "PARTIAL" and valid_direct >= 1 and unconfirmed >= 1
            and "尚待补充材料确认" in (answer or "")),
        "consistency_flags": flags,
        "reason": (override or {}).get("reason") if override else
                  gate.get("reason") if source == "signal_gate" else
                  f"model declared {declared}" if declared else
                  "no declared decision; marker fallback",
    }


def abstention_answer() -> str:
    """Signal-gate abstention. The question is deliberately NOT
    restated: restating it can contain core-fact phrases and inflate
    coverage metrics for an answer that confirms nothing."""
    return ("【决策：不足拒答】\n"
            "知识库中没有足够材料确认所问事项：检索到的候选证据与问题"
            "的语义相关性极低，没有可确认的关键部分，故不拼凑主题相关"
            "内容作答。尚待补充材料确认：与所问事项直接对应的原文条文、"
            "数值或结论。\n\n"
            "事实分级清单：\n"
            "- [UNCONFIRMED] 所问事项 缺失证据：无语义相关的候选证据片段")


def no_local_model_answer(evidence_count: int, top_score=None,
                          model_name: str = "",
                          strict_local: bool = True) -> str:
    """Evidence was retrieved but no model may read it.

    Distinct from evidence insufficiency: strict-local mode forbids
    sending fragments to the configured cloud model and no local
    generation model is configured (or, in standard mode, every hit
    is above the cloud-allowed sensitivity levels).  Saying
    "evidence insufficient" here would be false -- the top hit can
    score 0.99 -- so the answer names the real blocker.
    """
    score_txt = (f"（最高相关性 {float(top_score):.4f}）"
                 if top_score is not None else "")
    if strict_local:
        cause = ("当前已开启「仅本地」模式，禁止把知识库片段发送到云端模型；"
                 f"当前配置的模型「{model_name or '未命名'}」是云端模型，"
                 "本机未配置本地生成模型，因此没有调用模型生成回答。")
    else:
        cause = ("检索到的证据全部高于允许发送云端的敏感度等级，"
                 f"不能发送给当前云端模型「{model_name or '未命名'}」；"
                 "本机也未配置本地生成模型，因此没有调用模型生成回答。")
    return ("【决策：无本地模型】\n"
            f"已检索到 {evidence_count} 条证据{score_txt}，证据本身并不缺失。"
            f"{cause}这不是证据不足。\n\n"
            "处理办法：切回「可发云端」后重新提问；在设置页配置本地模型；"
            "或用快速检索直接查看原文片段（证据链中已列出）。\n\n"
            "事实分级清单：\n"
            "- [UNCONFIRMED] 所问事项 缺失的是本地生成模型，不是证据")


def joint_gate_evaluate(before: dict, after: dict) -> dict:
    """ORIGINAL four joint gates (design sec.6), preserved unchanged:
    all must hold vs the paired baseline (false abstentions down,
    wrong answers not up, should-abstain correct not down, core-fact
    coverage not down). Keys: false_abstention, wrong_answer,
    should_abstain_correct, core_fact_coverage (counts / mean).
    The honest-PARTIAL candidate (2301ba1) FAILED this original gate
    vs M5-1 (false abstention 30->8 pass; wrong new-caliber 16->17,
    should-abstain 25->24, core 0.2593->0.2407 fail) and was reverted
    in b8aabf7. That record stands; see the owner-approved gate below."""
    gates = {
        "false_abstention_down": after["false_abstention"] < before["false_abstention"],
        "wrong_answer_not_up": after["wrong_answer"] <= before["wrong_answer"],
        "should_abstain_not_down": (after["should_abstain_correct"]
                                    >= before["should_abstain_correct"]),
        "core_fact_not_down": (after["core_fact_coverage"]
                               >= before["core_fact_coverage"] - 1e-9),
    }
    return {"gates": gates, "all_pass": all(gates.values()),
            "before": before, "after": after}


# OWNER GATE CHANGE 2026-12-23 (explicit owner decision, not an AI
# relaxation): the owner accepted the trade-off "false abstentions
# 30->8 in exchange for wrong answers +1" and approved adopting the
# honest-PARTIAL caliber in production under a NEW joint gate with
# absolute thresholds (81-question paired Chat, wrong answers on the
# new honest-partial caliber):
#   false_abstention < 30, wrong_answer <= 17,
#   should_abstain_correct >= 24, core_fact_coverage >= 0.2407.
# The original gate above and its FAILED result are retained as-is
# and must still be reported alongside; this gate does not rewrite
# that history. Any future change needs a new explicit owner decision.
OWNER_GATE_20261223 = {
    "approved_by": "owner",
    "approved_date": "2026-12-23",
    "false_abstention_lt": 30,
    "wrong_answer_new_caliber_lte": 17,
    "should_abstain_correct_gte": 24,
    "core_fact_coverage_gte": 0.2407,
}


def joint_gate_evaluate_owner_20261223(after: dict) -> dict:
    """Owner-approved 2026-12-23 joint gate (absolute thresholds).
    `after["wrong_answer"]` must be the new honest-partial caliber."""
    g = OWNER_GATE_20261223
    gates = {
        "false_abstention_lt_30":
            after["false_abstention"] < g["false_abstention_lt"],
        "wrong_answer_lte_17":
            after["wrong_answer"] <= g["wrong_answer_new_caliber_lte"],
        "should_abstain_gte_24":
            after["should_abstain_correct"] >= g["should_abstain_correct_gte"],
        "core_fact_gte_0_2407":
            after["core_fact_coverage"] >= g["core_fact_coverage_gte"] - 1e-9,
    }
    return {"gates": gates, "all_pass": all(gates.values()),
            "thresholds": g, "after": after}
