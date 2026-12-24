"""M6-0.5 synthetic tests: template filter + anchor excerpt."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.associations import anchor_excerpt, build_candidates, extract_anchors


def blk(i, t):
    return {"block_id": i, "text": t, "anchors": extract_anchors(t)}


TPL = "公司文件编号管理办法规定各部门应当严格执行保密制度要求"


def test_template_only_anchors_create_no_edge():
    docs = {
        "d1": [blk("b1", TPL), blk("b2", "零境外数据传输是本项目的硬性约束条件之一")],
        "d2": [blk("b3", TPL), blk("b4", "数据传输约束在境外场景下需要特别审批流程")],
        "d3": [blk("b5", TPL), blk("b6", "食堂菜单本周更新增加清真窗口供应")],
        "d4": [blk("b7", "天气预报明日多云转晴适合户外活动安排")],
    }
    edges, _idf, stats = build_candidates(docs)
    pairs = {(e["doc_a"], e["doc_b"]) for v in edges.values() for e in v}
    assert ("d1", "d3") not in pairs and ("d2", "d3") not in pairs
    assert ("d1", "d2") in pairs
    assert stats["template_blocks"] == 3


def test_excerpt_is_anchor_centered_not_head_truncated():
    text = "前" * 500 + "零境外数据传输" + "后" * 500
    ex = anchor_excerpt(text, ["零境外"])
    assert "零境外数据传输" in ex and len(ex) < 300


if __name__ == "__main__":
    test_template_only_anchors_create_no_edge()
    test_excerpt_is_anchor_centered_not_head_truncated()
    print("OK")
