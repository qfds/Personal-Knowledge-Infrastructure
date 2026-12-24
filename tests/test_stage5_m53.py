"""Synthetic tests for M5-3C1/A pure helpers (no DB/model)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from m53_discrimination import (assign_split, pairwise_accuracy, ranks_desc,
    expand_alias, expand_abbr, expand_time_version, expand_qualifier,
    subquestions, candidate_queue, c1_metrics)

def test_split_deterministic_stratified():
    items = [{"question_id": f"Q{i:04d}", "category": "retrieval"} for i in range(9)]
    a, b = assign_split(items), assign_split(items)
    assert a == b
    assert list(a.values()).count("train_reserve") == 3
    assert list(a.values()).count("eval") == 6

def test_pairwise_and_ranks():
    assert pairwise_accuracy([0.9, 0.1], [0.5, 0.5]) == 0.5
    assert pairwise_accuracy([0.9], [0.9]) == 0.5
    assert pairwise_accuracy([], [0.1]) is None
    assert ranks_desc([0.1, 0.9, 0.5]) == [3, 1, 2]

def test_expansions_query_only():
    assert "外发" in expand_alias("数据传输是否合规")
    assert expand_alias("天气如何") is None
    assert "原始设备制造商" in expand_abbr("OEM 激活流程")
    assert expand_abbr("激活流程") is None
    assert expand_time_version("2024年预算") is not None
    assert expand_time_version("预算多少") is None
    assert expand_qualifier("是否必须授权") is not None
    assert expand_qualifier("授权流程") is None
    assert subquestions("预算金额和实际支出分别是多少") is not None
    assert subquestions("预算是多少") is None

def test_candidate_queue_is_not_truth():
    assert candidate_queue({"core_phrase_overlap_high": True}) == "candidate_partial_or_acceptable"
    assert candidate_queue({"same_doc_as_gold": True, "negation_present": True}) == "candidate_conflict"
    assert candidate_queue({}) == "candidate_high_rel_unsupported"

def test_c1_metrics_synthetic():
    rec = {"question_id": "QX", "items": [
        {"kind": "gold_required", "split": "eval", "category": "retrieval",
         "document_id": "d1", "score_primary": 0.9},
        {"kind": "gold_required", "split": "eval", "category": "retrieval",
         "document_id": "d2", "score_primary": 0.4},
        {"kind": "nongold_high_rel", "split": "eval", "category": "retrieval",
         "document_id": "d3", "score_primary": 0.5}]}
    m = c1_metrics([rec])["all"]
    assert m["pairwise_micro"] == 0.5
    assert m["best_gold_top1"] == 1.0
    assert m["cross_doc_questions"] == 1
    assert m["second_doc_recall_top3"] == 1.0
