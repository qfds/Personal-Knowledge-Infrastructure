"""Synthetic unit tests for the stage-6 association pilot (no corpus)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from stage6_association_pilot import (  # noqa: E402
    best_block_pair, build_edges, extract_anchors, metrics, normalize,
    rank_of_target)


def test_cjk_trigrams_and_latin_tokens():
    a = extract_anchors("数据存储在境内服务器 Kubernetes v1.2 部署")
    assert "数据存" in a and "存储在" in a
    assert "kubernetes" in a


def test_phone_like_digits_never_anchor():
    a = extract_anchors("联系电话 13800000000 邮箱 test@example.com")
    assert "13800000000" not in a
    assert not any("@" in x for x in a)


def test_fullwidth_normalization():
    assert normalize("Ｋ８Ｓ") == "k8s"
    assert "k8s" in extract_anchors("Ｋ８Ｓ集群")  # digit token kept at len 3


def test_df_filter_and_edge_score():
    docs = {
        "a": {"x1y", "common", "only_a"},
        "b": {"x1y", "common"},
        "c": {"common"},
        "d": {"common"},
        "e": {"common"},
        "f": {"common"},
        "g": {"common"},
        "h": {"common"},
    }
    edges, idf, rare = build_edges(docs)
    assert "common" not in rare  # df=8 > cap 6
    assert "only_a" not in rare  # df=1
    assert [(e["doc_a"], e["doc_b"]) for e in edges] == [("a", "b")]
    assert edges[0]["shared_anchor_count"] == 1


def test_best_block_pair_provenance():
    docs = {"a": {"锚词甲", "锚词乙"}, "b": {"锚词甲", "锚词乙"},
            "c": set(), "d": set()}
    edges, idf, _ = build_edges(docs)
    blocks_a = [{"block_id": "a1", "anchors": {"锚词甲"}},
                {"block_id": "a2", "anchors": {"锚词甲", "锚词乙"}}]
    blocks_b = [{"block_id": "b1", "anchors": {"锚词乙"}},
                {"block_id": "b2", "anchors": {"锚词甲", "锚词乙"}}]
    ba, bb, both = best_block_pair(edges[0]["_anchors"], blocks_a, blocks_b, idf)
    assert (ba, bb) == ("a2", "b2")
    assert set(both) == {"锚词甲", "锚词乙"}


def test_rank_and_metrics():
    assert rank_of_target({"x": 2.0, "y": 1.0}, "y", 10) == 2
    assert rank_of_target({"x": 2.0}, "missing", 10) == 10
    m = metrics([1, 5, 10, 10], 121)
    assert m["recall@10"]["hit"] == 4
    assert m["recall@1"]["hit"] == 1
    assert m["random_baseline"]["recall@10"] == round(10 / 120, 4)
