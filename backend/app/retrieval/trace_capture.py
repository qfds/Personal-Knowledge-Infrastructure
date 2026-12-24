"""M4-0 T1: retrieval layer trace capture (pure helpers, no I/O).

Capture-only: nothing here influences retrieval behaviour. Candidates store
unit_id / raw-precision score / rank only -- never text. A layer is COMPLETE
only when every returned candidate was captured; exceeding the capture limit
yields PARTIAL + CAPTURE_LIMIT_EXCEEDED instead of silent truncation.

Also home of the secret denylist (spec supplement): allowlist first
(legitimate token-count fields), denylist substring match (case-insensitive)
as the safety net. A hit drops the value; only the field name and a
REDACTED count are recorded -- never the value or a hash of it.
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone

CAPTURE_LIMIT_DEFAULT = 5000
LAYER_ORDER = ("dense", "bm25", "rrf", "pool", "rerank", "diversify_final")


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def doc_key_hash(doc_key: str) -> str:
    """Hash of the diversify document key (path); the path itself is not stored."""
    return hashlib.sha256(str(doc_key).encode("utf-8")).hexdigest()


def candidates_hash(candidates: list[dict]) -> str:
    """Digest of the captured candidate set *and* its order, raw score precision."""
    lines = [
        f"{c.get('rank')}|{c.get('unit_id')}|{c.get('score')!r}"
        for c in candidates
    ]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def id_set_hash(unit_ids: list) -> str:
    return hashlib.sha256(
        "\n".join(str(u) for u in unit_ids).encode("utf-8")).hexdigest()


def build_layer(*, layer_name: str, layer_seq: int,
                configured_top_k, actual_top_k,
                candidates: list[dict], upstream_layer=None,
                input_unit_ids: list | None = None,
                detail: dict | None = None,
                executed_at: str | None = None,
                capture_limit: int = CAPTURE_LIMIT_DEFAULT) -> dict:
    """Assemble one layer snapshot dict (persisted by Store.save_trace).

    `candidates` must already carry rank (1-based, layer order), unit_id and
    raw score; extra diagnostic fields are kept as-is.
    """
    returned = len(candidates)
    detail = dict(detail or {})
    detail["returned_set_hash"] = id_set_hash(
        [c.get("unit_id") for c in candidates])
    status = "COMPLETE"
    capture_error = None
    captured = candidates
    if capture_limit is not None and returned > capture_limit:
        captured = candidates[:capture_limit]
        status = "PARTIAL"
        capture_error = (
            f"CAPTURE_LIMIT_EXCEEDED: returned={returned} "
            f"limit={capture_limit}")
    return {
        "layer_name": layer_name,
        "layer_seq": layer_seq,
        "configured_top_k": configured_top_k,
        "actual_top_k": actual_top_k,
        "returned_count": returned,
        "captured_count": len(captured),
        "snapshot_status": status,
        "snapshot_hash": candidates_hash(captured),
        "capture_error": capture_error,
        "upstream_layer": upstream_layer,
        "input_set_hash": (id_set_hash(input_unit_ids)
                           if input_unit_ids is not None else None),
        "executed_at": executed_at or utcnow_iso(),
        "candidates": captured,
        "detail": detail,
    }


def failed_layer(*, layer_name: str, layer_seq: int, error: BaseException,
                 configured_top_k=None, actual_top_k=None,
                 upstream_layer=None) -> dict:
    return {
        "layer_name": layer_name,
        "layer_seq": layer_seq,
        "configured_top_k": configured_top_k,
        "actual_top_k": actual_top_k,
        "returned_count": 0,
        "captured_count": 0,
        "snapshot_status": "FAILED",
        "snapshot_hash": None,
        "capture_error": f"{type(error).__name__}: {error}",
        "upstream_layer": upstream_layer,
        "input_set_hash": None,
        "executed_at": utcnow_iso(),
        "candidates": [],
        "detail": {},
    }


def execution_status(layers: list[dict]) -> str:
    if layers and all(l.get("snapshot_status") == "COMPLETE" for l in layers):
        return "COMPLETE"
    if layers and all(l.get("snapshot_status") == "FAILED" for l in layers):
        return "FAILED"
    return "PARTIAL"


def analyze_eliminated(ranked: list[dict], selected_ids: list,
                       *, limit: int, max_per_doc: int) -> list[dict]:
    """Classify every non-selected rerank-pool candidate.

    `ranked` is the rerank-sorted pool: dicts with unit_id, rel (raw rerank
    score), rerank_rank, doc_key_hash. Reasons, in precedence order:
      quota_excluded        its document filled max_per_doc_final slots
      penalty_suppressed    raw rel beats at least one selected candidate,
                            but the diversify penalty pushed its value below
                            the last selected value
      final_full_truncation slots ran out without quota/penalty decisive
      outscored             naturally below the selected set
    All underlying flags are recorded so the classification can be re-derived.
    """
    selected_set = set(selected_ids)
    selected = [r for r in ranked if r["unit_id"] in selected_set]
    doc_count: dict[str, int] = {}
    for r in selected:
        doc_count[r["doc_key_hash"]] = doc_count.get(r["doc_key_hash"], 0) + 1
    selected_rels = [float(r["rel"]) for r in selected]
    min_selected_rel = min(selected_rels) if selected_rels else None
    slots_full = len(selected_ids) >= limit
    out = []
    for r in ranked:
        if r["unit_id"] in selected_set:
            continue
        rel = float(r["rel"])
        dc = doc_count.get(r["doc_key_hash"], 0)
        penalty_at_end = dc * 0.04 * (1 + abs(rel))
        val_at_end = rel - penalty_at_end
        quota_blocked = dc >= max_per_doc
        penalty_decisive = bool(
            dc > 0 and min_selected_rel is not None
            and rel > min_selected_rel and val_at_end <= min_selected_rel)
        if quota_blocked:
            reason = "quota_excluded"
        elif penalty_decisive:
            reason = "penalty_suppressed"
        elif slots_full:
            reason = "final_full_truncation"
        else:
            reason = "outscored"
        out.append({
            "unit_id": r["unit_id"],
            "rerank_rank": r["rerank_rank"],
            "rel": rel,
            "doc_key_hash": r["doc_key_hash"],
            "doc_count_at_end": dc,
            "penalty_at_end": penalty_at_end,
            "val_at_end": val_at_end,
            "quota_blocked_at_end": quota_blocked,
            "slots_full": slots_full,
            "participated_until_slots_full": not quota_blocked,
            "penalty_decisive": penalty_decisive,
            "reason": reason,
        })
    return out


# ---- Secret denylist (spec supplement) ----
SECRET_ALLOWLIST_KEYS = frozenset({
    "max_tokens", "prompt_tokens", "completion_tokens", "total_tokens",
    "token_param", "estimated_prompt_tokens", "token_estimate_method",
    "usage", "usage_rounds", "prompt_tokens_details",
    "completion_tokens_details", "cached_tokens",
    "reasoning_tokens",
})
SECRET_DENY_SUBSTRINGS = (
    "authorization", "api_key", "apikey", "api-key", "access_token",
    "refresh_token", "auth_token", "relay_token", "token", "secret",
    "password", "passwd", "cookie", "session", "credential",
    "private_key", "privatekey", "certificate", "environ", "bearer",
    "headers",
)
_SECRET_VALUE_PATTERNS = (
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]{8,}", re.I),
    re.compile(r"(?:sk|nvapi|ghp|gho|xox[baprs])[-_][A-Za-z0-9_\-]{8,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"(api[_-]?key|access_token|refresh_token|secret|password)"
               r"\s*[:=]\s*\S+", re.I),
    re.compile(r"(密码|密钥|口令|令牌)\s*[:：=]\s*\S+"),
)
REDACTED = "[REDACTED]"


def _is_secret_key(key) -> bool:
    k = str(key).lower()
    if k in SECRET_ALLOWLIST_KEYS:
        return False
    return any(sub in k for sub in SECRET_DENY_SUBSTRINGS)


def scrub_secret_values(text):
    """Scrub secret-shaped values inside a string. Returns (text, count)."""
    if not isinstance(text, str):
        return text, 0
    count = 0
    out = text
    for pat in _SECRET_VALUE_PATTERNS:
        out, n = pat.subn(REDACTED, out)
        count += n
    return out, count


def redact_sensitive(obj, _summary=None):
    """Recursively drop secret-named fields and scrub secret-shaped values.

    Returns (clean_obj, {"redacted_count": n, "redacted_fields": [names]}).
    """
    if _summary is None:
        _summary = {"redacted_count": 0, "redacted_fields": []}
    if isinstance(obj, dict):
        clean = {}
        for k, v in obj.items():
            if _is_secret_key(k):
                _summary["redacted_count"] += 1
                _summary["redacted_fields"].append(str(k))
                clean[k] = REDACTED
            else:
                clean[k] = redact_sensitive(v, _summary)[0]
        return clean, _summary
    if isinstance(obj, (list, tuple)):
        return [redact_sensitive(v, _summary)[0] for v in obj], _summary
    if isinstance(obj, str):
        scrubbed, n = scrub_secret_values(obj)
        if n:
            _summary["redacted_count"] += n
            _summary["redacted_fields"].append("<value-pattern>")
        return scrubbed, _summary
    return obj, _summary
