"""Synthetic tests for M5-3C2 pure helpers (no DB/model/network)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from m53c2_llm_rerank import (shuffle_order, build_messages, parse_scores,
                              gate_decision, pearson)

def test_shuffle_deterministic_permutation():
    a, b = shuffle_order("Q0001", 11), shuffle_order("Q0001", 11)
    assert a == b and sorted(a) == list(range(11))
    assert shuffle_order("Q0002", 11) != a  # position must not leak label

def test_prompt_has_no_label_leak():
    msgs = build_messages("问题?", ["片段甲", "片段乙"])
    blob = msgs[0]["content"] + msgs[1]["content"]
    assert "Gold" not in blob and "gold" not in blob
    assert "【片段1】" in blob and "【片段2】" in blob

def test_parse_scores_strict():
    assert parse_scores('{"scores":[{"i":2,"s":20},{"i":1,"s":85}]}', 2) == [85.0, 20.0]
    assert parse_scores("[85, 20]", 2) == [85.0, 20.0]
    assert parse_scores('前言 {"scores":[{"i":1,"s":0},{"i":2,"s":100}]} 后记', 2) == [0.0, 100.0]
    assert parse_scores('{"scores":[{"i":1,"s":85}]}', 2) is None          # missing
    assert parse_scores('{"scores":[{"i":1,"s":85},{"i":1,"s":20}]}', 2) is None  # dup
    assert parse_scores('{"scores":[{"i":1,"s":101},{"i":2,"s":20}]}', 2) is None  # range
    assert parse_scores('{"scores":[{"i":1,"s":"高"},{"i":2,"s":20}]}', 2) is None
    assert parse_scores("", 2) is None
    assert parse_scores("无法判断", 2) is None

def test_gate_fail_closed():
    assert gate_decision(["L1", "L2"]) == (True, "OK")
    assert gate_decision(["L2", "L3"]) == (False, "L3_PRESENT")
    assert gate_decision(["L2", None]) == (False, "SENSITIVITY_UNKNOWN")
    assert gate_decision(["L2", ""]) == (False, "SENSITIVITY_UNKNOWN")
    assert gate_decision([]) == (True, "OK")

def test_pearson():
    assert abs(pearson([1, 2, 3], [2, 4, 6]) - 1.0) < 1e-9
    assert pearson([1, 1, 1], [1, 2, 3]) is None
