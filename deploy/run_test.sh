#!/bin/sh
# End-to-end retrieval + chat test via WSL Python interop.
PY=python3
cd $KB_PARENT
export PYTHONIOENCODING=utf-8
"$PY" -c "
import sys, json
sys.path.insert(0,'knowbase/backend')
from app.retrieval.hybrid import Retriever
r = Retriever()
for q in [
    '神州网信数据中心的激活服务器部署在哪里，是否有数据出境风险？',
    '哪些客户的 VDI 授权在 2025 年到期？',
    'VDI密码卡清除需要收集什么二维码？'
]:
    print('='*50)
    print('Q:', q)
    hits = r.search(q)
    for i,h in enumerate(hits[:5],1):
        p=h.get('payload',{})
        loc=p.get('file_name','')+' '+str(p.get('cell_range') or p.get('section') or '')
        print(f'[{i}] {h[\"id\"]} | {loc} | score={h.get(\"rerank_score\", h.get(\"rrf\",0)):.4f}')
        print('   ', (h.get('text') or '')[:180].replace(chr(10),' '))
"
