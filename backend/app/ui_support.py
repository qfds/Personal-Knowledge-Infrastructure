"""UI remaining-work support: structured error codes + deterministic
key-sentence highlight spans. Pure functions, no I/O, no inference:
highlight = sentence(s) with the strongest literal overlap with the
question (and answer when available); no overlap -> no highlight."""
from __future__ import annotations
import re

ERROR_CODES = {
    400: "bad_request", 401: "unauthorized", 403: "forbidden",
    404: "not_found", 409: "conflict", 422: "validation_error",
    429: "rate_limited", 500: "server_error", 502: "upstream_error",
    503: "service_unavailable", 504: "upstream_timeout",
}

def error_code_for_status(status: int) -> str:
    if status in ERROR_CODES:
        return ERROR_CODES[status]
    return "server_error" if status >= 500 else "bad_request"

def error_payload(status: int, detail) -> dict:
    msg = detail if isinstance(detail, str) else str(detail)
    return {"detail": msg, "message": msg,
            "code": error_code_for_status(status), "status": status}

_CJK = re.compile(r"[一-鿿]")
_LATIN = re.compile(r"[a-z0-9]{3,}")
_SENT = re.compile(r"[^。！？；;\n]+[。！？；;]?")

def _terms(text: str) -> set:
    t = (text or "").lower()
    terms = set(_LATIN.findall(t))
    cjk = "".join(_CJK.findall(t))
    terms |= {cjk[i:i+2] for i in range(len(cjk) - 1)}
    return terms

def key_sentence_spans(question: str, text: str, answer: str = "",
                       max_spans: int = 2) -> list[dict]:
    """Spans (start/end into text) of sentences literally overlapping the
    question/answer terms. Deterministic; empty when no real overlap."""
    if not text:
        return []
    q_terms = _terms(question)
    a_terms = _terms(answer)
    if not q_terms and not a_terms:
        return []
    scored = []
    for m in _SENT.finditer(text):
        sent = m.group(0)
        if len(sent.strip()) < 4:
            continue
        s_terms = _terms(sent)
        score = 2 * len(q_terms & s_terms) + len(a_terms & s_terms)
        if score >= 4:  # >=2 question bigrams, or equivalent literal overlap
            scored.append((score, m.start(), m.end()))
    scored.sort(key=lambda x: (-x[0], x[1]))
    picked = sorted(scored[:max_spans], key=lambda x: x[1])
    return [{"start": s, "end": e} for _, s, e in picked]
