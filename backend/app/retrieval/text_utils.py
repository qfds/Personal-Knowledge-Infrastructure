"""Chinese-friendly text normalization for BM25 with PostgreSQL 'simple' tokenizer."""
from __future__ import annotations
import re

CJK = re.compile(r"[\u4e00-\u9fff]+")
WORD_RE = re.compile(r"[A-Za-z0-9_./\-]+")
TSQUERY_UNSAFE = re.compile(r"['\\:&|!()<>@*\s\x00-\x1f]+")


def _bigrams(run: str) -> list[str]:
    if len(run) == 1:
        return [run]
    return [run[i:i + 2] for i in range(len(run) - 1)]


def build_search_text(text: str) -> str:
    """Build a space-separated bag of tokens + CJK bigrams for BM25."""
    text = (text or "").lower()
    parts: list[str] = []
    try:
        import jieba
        for tok in jieba.cut(text):
            tok = tok.strip()
            if tok:
                parts.append(tok)
    except ImportError:
        parts.extend(m.group() for m in WORD_RE.finditer(text))
    for m in CJK.finditer(text):
        parts.extend(_bigrams(m.group()))
    for m in WORD_RE.finditer(text):
        parts.append(m.group())
    seen = set()
    out = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return " ".join(out)


def query_terms(query: str) -> str:
    return build_search_text(query)


NOISE = set("的了是在和与及或者什么哪呢吗啊吧把被从对为以之其这那有也就都而？?、，,。.！!；;：:（）()「」\"' ")


def query_tsquery(query: str, limit: int = 40) -> str:
    """Build a syntax-safe OR tsquery from meaningful 2-char bigrams and word tokens."""
    terms = query_terms(query)
    parts = []
    for t in dict.fromkeys(terms.split()):
        if t in NOISE:
            continue
        clean = TSQUERY_UNSAFE.sub("", t).strip()
        if not clean:
            continue
        if len(clean) < 2 and clean in NOISE:
            continue
        parts.append("'" + clean + "'")
        if len(parts) >= limit:
            break
    return " | ".join(parts)
