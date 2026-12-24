"""KnowBase 检索回归评测集（对应设计文档 10.3 的人工标注问题集）。

Each case: question + gold substring(s) + expected source document(s).
Reports gold recall in top-K and cross-document coverage.

Run (inside WSL so localhost DB/Qdrant resolve):
    python knowbase/tests/eval_retrieval.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.retrieval.hybrid import Retriever  # noqa: E402

CASES = [
    ("神州网信的数据是否出境？", ["零境外数据传输"], ["Windows 10"]),
    ("Windows 10 神州网信政府版支持哪些国产处理器？", ["兆芯", "海光"], ["Windows 10"]),
    ("VDI密码卡清除需要收集什么？", ["二维码"], ["VDI密码卡"]),
    ("哪些客户的VDI授权在2025年到期？", ["2025/4/28", "2025/9/3"], ["VDI密码卡"]),
    ("激活服务器一共有多少台？", ["36台"], ["激活服务器"]),
    ("激活服务器撤场从什么时候开始？", ["2026年6月11日"], ["激活服务器"]),
    ("神州网信产品生命周期终止日期是什么？", ["2027年2月16日"], ["VDI密码卡"]),
    # 跨文档问题：正确答案必须同时来自两份材料
    ("数据不出境的说明和激活服务器撤场计划分别来自哪份材料？", ["零境外数据传输", "撤场"], ["Windows 10", "激活服务器"]),
]

K = 10


def main() -> int:
    r = Retriever()
    total_gold = 0
    total_multi = 0
    multi_cases = 0
    for q, golds, expected_docs in CASES:
        t0 = time.time()
        hits = r.search(q)
        dt = time.time() - t0
        joined = "\n".join((h.get("text") or "") for h in hits[:K])
        docs = list(dict.fromkeys((h.get("payload") or {}).get("file_name", "") for h in hits[:K]))
        found = [g for g in golds if g in joined]
        doc_ok = sum(1 for e in expected_docs if any(e in d for d in docs))
        total_gold += len(found)
        if len(expected_docs) > 1:
            multi_cases += 1
            if doc_ok == len(expected_docs):
                total_multi += 1
        print("=" * 70)
        print(f"Q: {q}  ({dt:.1f}s, {len(hits)} hits)")
        print("gold found:", found, "/", golds)
        print("docs in top%d:" % K, [d[:30] for d in docs])
        print("expected docs covered:", doc_ok, "/", len(expected_docs))
    print("=" * 70)
    print("TOTAL gold matched:", total_gold, "/", sum(len(g) for _, g, _ in CASES))
    print("TOTAL multi-doc cases fully covered:", total_multi, "/", multi_cases)
    ok = total_gold == sum(len(g) for _, g, _ in CASES) and total_multi == multi_cases
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
