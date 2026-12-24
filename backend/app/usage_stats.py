"""AI model token usage aggregation for the overview page.

Source of truth: chat_send_verifications rows written by the M4-0 T2
instrumentation. Each row's detail.llm.usage_rounds holds the provider
usage dict for EVERY round (truncation retries included), so summing
rounds counts what was actually consumed; the top-level usage column
holds only the final round and is used as fallback for rows without
rounds. Values may be the string "[REDACTED]" in rows written before
the secret-denylist allowlist covered *_tokens detail fields; those
count as unknown, never as zero-known.

Coverage is reported honestly: usage recording started with T2, so
chat traces older than that have no usage and are excluded.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

# Asia/Shanghai is UTC+8 year-round (no DST since 1991).
_SHANGHAI = timezone(timedelta(hours=8))


def _num(value):
    """Return int value or None when unknown/redacted/non-numeric."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return None


def _round_usage(usage: dict) -> dict:
    prompt = _num(usage.get("prompt_tokens"))
    completion = _num(usage.get("completion_tokens"))
    total = _num(usage.get("total_tokens"))
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    comp_details = usage.get("completion_tokens_details") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    reasoning = _num(comp_details.get("reasoning_tokens")) \
        if isinstance(comp_details, dict) else None
    cached = _num(prompt_details.get("cached_tokens")) \
        if isinstance(prompt_details, dict) else None
    return {"prompt": prompt, "completion": completion, "total": total,
            "reasoning": reasoning, "cached": cached}


def _empty_bucket() -> dict:
    return {"calls": 0, "rounds": 0, "prompt_tokens": 0,
            "completion_tokens": 0, "total_tokens": 0,
            "reasoning_tokens": 0, "reasoning_known_rounds": 0,
            "cached_tokens": 0, "cached_known_rounds": 0}


def _add(bucket: dict, ru: dict) -> None:
    bucket["rounds"] += 1
    bucket["prompt_tokens"] += ru["prompt"] or 0
    bucket["completion_tokens"] += ru["completion"] or 0
    bucket["total_tokens"] += ru["total"] or 0
    if ru["reasoning"] is not None:
        bucket["reasoning_tokens"] += ru["reasoning"]
        bucket["reasoning_known_rounds"] += 1
    if ru["cached"] is not None:
        bucket["cached_tokens"] += ru["cached"]
        bucket["cached_known_rounds"] += 1


def aggregate(rows, chat_traces_total, now=None):
    """rows: iterable of dicts with created_at (datetime), model
    (provider display name), usage (dict|None), detail (dict|None)."""
    now = now or datetime.now(_SHANGHAI)
    today = now.date()
    week_start = today - timedelta(days=today.weekday())  # Monday
    month_start = today.replace(day=1)
    daily_start = today - timedelta(days=29)

    total = _empty_bucket()
    periods = {"today": _empty_bucket(), "week": _empty_bucket(),
               "month": _empty_bucket()}
    by_model = {}
    daily = {}
    since = None
    recorded_calls = 0
    calls_without_usage = 0

    for row in rows:
        created = row.get("created_at")
        if created is None:
            continue
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        local_day = created.astimezone(_SHANGHAI).date()
        if since is None or created < since:
            since = created
        detail = row.get("detail") or {}
        llm_v = detail.get("llm") or {} if isinstance(detail, dict) else {}
        rounds = llm_v.get("usage_rounds") or []
        usages = [r.get("usage") for r in rounds
                  if isinstance(r, dict) and isinstance(r.get("usage"), dict)]
        if not usages and isinstance(row.get("usage"), dict):
            usages = [row["usage"]]
        if not usages:
            calls_without_usage += 1
            continue
        recorded_calls += 1
        final_req = llm_v.get("final_request") or {}
        model_id = final_req.get("model") or row.get("model") or "未知模型"
        provider = row.get("model") or "未知"
        key = (provider, model_id)
        model_bucket = by_model.setdefault(
            key, {**_empty_bucket(), "provider": provider, "model": model_id})
        day_bucket = daily.setdefault(
            local_day, {**_empty_bucket(), "date": local_day.isoformat()})
        for bucket in (total, model_bucket, day_bucket):
            bucket["calls"] += 1
        if local_day == today:
            periods["today"]["calls"] += 1
        if local_day >= week_start:
            periods["week"]["calls"] += 1
        if local_day >= month_start:
            periods["month"]["calls"] += 1
        for usage in usages:
            ru = _round_usage(usage)
            _add(total, ru)
            _add(model_bucket, ru)
            _add(day_bucket, ru)
            if local_day == today:
                _add(periods["today"], ru)
            if local_day >= week_start:
                _add(periods["week"], ru)
            if local_day >= month_start:
                _add(periods["month"], ru)

    daily_list = []
    for offset in range(30):
        day = daily_start + timedelta(days=offset)
        daily_list.append(daily.get(
            day, {**_empty_bucket(), "date": day.isoformat()}))

    return {
        "total": total,
        "today": periods["today"],
        "week": periods["week"],
        "month": periods["month"],
        "by_model": sorted(by_model.values(),
                           key=lambda b: -b["total_tokens"]),
        "daily": daily_list,
        "coverage": {
            "recorded_calls": recorded_calls,
            "calls_without_usage": calls_without_usage,
            "chat_traces_total": chat_traces_total,
            "since": since.astimezone(_SHANGHAI).isoformat() if since else None,
            "timezone": "Asia/Shanghai",
        },
    }


def usage_stats(store) -> dict:
    with store.connect() as c, c.cursor() as cur:
        cur.execute(
            "SELECT created_at, model, usage, detail "
            "FROM chat_send_verifications ORDER BY created_at")
        rows = cur.fetchall()
        cur.execute(
            "SELECT count(*) AS n FROM query_traces "
            "WHERE kind IN ('chat', 'chat_stream')")
        chat_total = cur.fetchone()["n"]
    return aggregate(rows, chat_total)
