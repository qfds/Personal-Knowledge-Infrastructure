"""KnowBase v3 adaptive-algorithm evolution layer (spec v3, §12 overrides).

Scope implemented here (backend only, production chain untouched):

* Recipe registry with dual state (lifecycle x runtime, §12.4).  The current
  production chain is registered as FROZEN_BASELINE + AVAILABLE; registering
  it changes no retrieval parameter (Final10/passage600/pool60/max_per_doc=4
  stay whatever the live config says -- the snapshot records actuals).
* Per-answer recipe snapshots + execution logs, multi-dimensional feedback
  kept separate (NO weighted total score, §12.2).
* Deterministic failure diagnosis over stored query_traces + feedback.
  Every finding is a hypothesis with named signals, never a fact (§5).
* Candidate generation: config variants of the baseline plus a complete
  plugin package on disk (manifest/config/code/README/requirements.lock/
  tests).  Generated code is statically validated (AST allowlist) but is
  NOT executed by default: a lightweight subprocess is not a security
  boundary (§12.1), so execution of generated code stays off unless both
  the execution switch and an explicit isolation-verified flag are set.
* Replay/Shadow paired comparison over stored traces: candidate config is
  simulated on the stored candidate pool; conclusions are tiered (§1.2,
  §12.3) and never claim correctness improvement without independent
  evidence.
* Rule-based selector with multi-dimensional constraints, bounded
  exploration (canary), manual override and a rollback pointer (§12.3).
* Evolution Knowledge Base seeded with M5-M7 negative results (§12.6);
  candidate generation consults it and flags repeats of denied routes.
* Lightweight runtime: reviewed *builtin* plugins only, executed in a
  subprocess with JSON IPC, timeout, output-schema validation and a
  minimal environment (no inherited secrets).  This is crash isolation,
  not a sandbox, and is labelled as such.

All DB access goes through the existing Store connection pool.  Tables are
created idempotently (CREATE TABLE IF NOT EXISTS); the same DDL ships as
backend/db/migrations/009_evolution.sql (+ rollback).
"""
from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import re
import re
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("knowbase.evolution")

PLUGIN_API_VERSION = "1"
BASELINE_RECIPE_ID = "baseline-hybrid"
BASELINE_VERSION = "1.0.0"

LIFECYCLES = ("EXPERIMENTAL", "STABLE", "FROZEN_BASELINE", "RETIRED")
RUNTIME_STATES = ("AVAILABLE", "DISABLED", "FAILED")

# §0.3 failure taxonomy (diagnosis hypotheses, not facts).
FAILURE_CATEGORIES = (
    "SOURCE_MISSING", "PARSE_LOSS", "INDEX_STALE", "RETRIEVAL_MISS",
    "RERANK_MISS", "ENTITY_LINK_ERROR", "CONTEXT_ASSEMBLY",
    "GENERATION_ERROR", "CITATION_ERROR", "PLUGIN_ERROR", "UNKNOWN",
)
# Categories where an algorithm candidate is even a plausible response;
# source/parse/index problems must be reported as root cause instead (§5).
ALGORITHM_CATEGORIES = frozenset({
    "RETRIEVAL_MISS", "RERANK_MISS", "ENTITY_LINK_ERROR",
    "CONTEXT_ASSEMBLY", "GENERATION_ERROR", "CITATION_ERROR",
})

QUESTION_TYPES = (
    "general_fact", "exact_identifier", "cross_document", "history_version",
    "timeline", "conflict", "evidence_insufficient",
)

# §1.2 conclusion tiers; reports must not claim above what was measured.
CONCLUSION_TIERS = {
    1: "code_runnable", 2: "contract_compatible", 3: "behavior_changed",
    4: "automatic_metric_improvement_observed",
    5: "user_experience_improvement_signal",
    6: "reproducible_test_improvement",
    7: "production_improvement_sustained",
    8: "independently_supported_correctness_improvement",
}

# Production parameters as decided (stage 4/5 closure).  The baseline recipe
# records the *actual* config values when provided; these are the defaults
# the live Retriever falls back to, mirrored here for snapshots only.
PRODUCTION_DEFAULTS = {
    "final_context": 10,          # Final10
    "passage_truncate_chars": 600,
    "rerank_top_n": 60,           # pool60
    "max_per_doc_final": 4,
    "dense_top_k": 50,
    "bm25_top_k": 100,
    "rrf_k": 60,
    "pool_per_doc": 20,
}

# Safe bounds for generated config variants.  Anything outside is rejected,
# not clamped silently.
VARIANT_BOUNDS = {
    "final_context": (5, 15),
    "passage_truncate_chars": (300, 900),
    "rerank_top_n": (30, 90),
    "max_per_doc_final": (1, 8),
    "dense_top_k": (20, 100),
    "bm25_top_k": (40, 200),
    "rrf_k": (10, 120),
    "pool_per_doc": (5, 40),
}

# Manual parameter configuration (owner direction 2026-12-24): ONLY
# parameters that take effect at query time on the existing index are
# exposed.  Anything requiring re-embedding / re-indexing (embedding
# model, chunking, vector dimension) is deliberately absent and must
# never be added here -- re-vectorizing the corpus is too costly and
# pointless for tuning.  Every spec carries requires_reembedding=False
# and the UI states this explicitly.
PARAM_SPECS = [
    {"key": "final_context", "name": "最终证据条数", "unit": "条",
     "desc": "重排后最终交给模型回答的证据片段数。调大：证据更全、跨文档问题更完整，但回答更慢、噪声更多；调小：更快更聚焦，可能漏掉关键证据。"},
    {"key": "max_per_doc_final", "name": "单文档证据上限", "unit": "条",
     "desc": "最终证据中同一篇文档最多占几条。调小：证据来源更分散，适合跨文档对比；调大：单篇长文档可提供更多细节。"},
    {"key": "rerank_top_n", "name": "重排候选池", "unit": "条",
     "desc": "进入重排模型精排的候选片段数。调大：好证据更不容易被提前淘汰，但重排耗时近似线性增加；调小：明显更快，可能漏检。"},
    {"key": "passage_truncate_chars", "name": "重排片段长度", "unit": "字",
     "desc": "每条候选片段送入重排模型时截取的字数（只影响重排打分，不改原文、不重新向量化）。调大：判断依据更完整、更慢；调小：更快，长片段后半段的关键信息可能被截掉。"},
    {"key": "dense_top_k", "name": "向量召回数", "unit": "条",
     "desc": "语义向量检索初选的候选数（实际取 4 倍再过滤）。调大：语义相关但用词不同的内容更不容易漏；调小：更快，召回面变窄。"},
    {"key": "bm25_top_k", "name": "关键词召回数", "unit": "条",
     "desc": "关键词（BM25）检索初选的候选数。调大：含编号、型号、专有名词的问题更不容易漏；调小：更快，精确词命中面变窄。"},
    {"key": "rrf_k", "name": "融合平滑系数", "unit": "",
     "desc": "向量与关键词两路排名融合（RRF）的平滑系数。调小：更看重各路的头部排名；调大：两路排名差异被抹平，更看重是否同时被两路召回。"},
    {"key": "pool_per_doc", "name": "候选池单文档上限", "unit": "条",
     "desc": "进入重排池前同一篇文档最多占几条。调小：防止一篇长文档挤满候选池；调大：长文档的更多片段有机会进入重排。"},
]
for _spec in PARAM_SPECS:
    _spec["min"], _spec["max"] = VARIANT_BOUNDS[_spec["key"]]
    _spec["default"] = PRODUCTION_DEFAULTS[_spec["key"]]
    _spec["requires_reembedding"] = False


def param_specs(base_config: dict | None = None) -> dict:
    """Specs + current baseline values for the manual config form."""
    base = dict(PRODUCTION_DEFAULTS)
    for k, v in (base_config or {}).items():
        if k in base and isinstance(v, (int, float)):
            base[k] = int(v)
    specs = []
    for spec in PARAM_SPECS:
        item = dict(spec)
        item["baseline"] = base[spec["key"]]
        specs.append(item)
    return {"params": specs, "baseline_config": base,
            "requires_reembedding": False,
            "note": "以下参数全部在查询时生效，不需要重新向量化、不重建索引；"
                    "向量模型与切分方式不在此开放。"}


def next_recipe_name(store, prefix: str) -> str:
    ensure_evolution_tables(store)
    with store.connect() as c, c.cursor() as cur:
        cur.execute("SELECT name FROM recipes WHERE name LIKE %s", (prefix + " V%",))
        rows = cur.fetchall()
    top = 0
    for r in rows:
        m = re.fullmatch(re.escape(prefix) + r" V(\d+)", str(r["name"]))
        if m: top = max(top, int(m.group(1)))
    return f"{prefix} V{top + 1}"


def _reject_duplicate_candidate(store, name, full):
    for r in list_recipes(store):
        if r.get("name") == name:
            raise ValueError(f"已有同名方案「{name}」，请换个名称")
        if r.get("lifecycle") == "EXPERIMENTAL" and \
                (r.get("config") or {}) == full:
            raise ValueError(
                f"已有相同参数的候选「{r.get('name')}」，不用重复生成")


def create_manual_candidate(store, *, name: str | None = None, params: dict,
                            base_config: dict | None = None) -> dict:
    """Save a user-configured parameter set as a candidate recipe.

    Only query-time parameters (PARAM_SPECS) are accepted; unknown keys
    (e.g. embedding model / chunking) are rejected explicitly, never
    silently dropped.  The candidate is not enabled automatically:
    replay first, then activate.
    """
    name = str(name or "").strip() or next_recipe_name(store, "用户")
    if len(name) > 60:
        raise ValueError("方案名称不能超过 60 个字")
    if not isinstance(params, dict) or not params:
        raise ValueError("参数不能为空")
    unknown = [k for k in params if k not in VARIANT_BOUNDS]
    if unknown:
        raise ValueError(
            "不支持的参数（只允许不需重新向量化的查询时参数）: "
            + ", ".join(sorted(unknown)))
    base = dict(PRODUCTION_DEFAULTS)
    for k, v in (base_config or {}).items():
        if k in base and isinstance(v, (int, float)):
            base[k] = int(v)
    full = dict(base)
    for k, v in params.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"参数 {k} 必须是数字")
        lo, hi = VARIANT_BOUNDS[k]
        if not lo <= int(v) <= hi:
            raise ValueError(f"参数 {k}={v} 超出安全范围 [{lo},{hi}]")
        full[k] = int(v)
    variant = {k: v for k, v in full.items() if v != base[k]}
    if not variant:
        raise ValueError("参数与当前基线完全相同，没有可保存的变化")
    _reject_duplicate_candidate(store, name, full)
    out = generate_candidate(
        store, variant=variant, base_config=base,
        diagnosis={"origin": "user_config", "name": name},
        display_name=name, origin="user_config", idempotency_salt="user:" + name)
    out["manual"] = True
    out["name"] = name
    out["requires_reembedding"] = False
    out["config"] = full
    return out



def create_ai_candidate(store, *, display_prefix, params, reason="",
                        generator_model=None, base_config=None):
    if not isinstance(params, dict) or not params:
        raise ValueError("模型未返回有效参数")
    unknown = [k for k in params if k not in VARIANT_BOUNDS]
    if unknown:
        raise ValueError("模型返回了不支持的参数（只允许不需重新向量化的查询时参数）: " + ", ".join(sorted(unknown)))
    base = dict(PRODUCTION_DEFAULTS)
    for k, v in (base_config or {}).items():
        if k in base and isinstance(v, (int, float)): base[k] = int(v)
    full = dict(base)
    for k, v in params.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"参数 {k} 必须是数字")
        lo, hi = VARIANT_BOUNDS[k]
        if not lo <= int(v) <= hi:
            raise ValueError(f"参数 {k}={v} 超出安全范围 [{lo},{hi}]")
        full[k] = int(v)
    variant = {k: v for k, v in full.items() if v != base[k]}
    if not variant:
        raise ValueError("模型建议与当前基线完全相同，没有可保存的变化")
    name = next_recipe_name(store, display_prefix)
    _reject_duplicate_candidate(store, name, full)
    out = generate_candidate(store, variant=variant, base_config=base,
        diagnosis={"origin": "ai_model_config", "name": name,
                   "reason": str(reason or "")[:2000],
                   "generator_model": generator_model},
        display_name=name, origin="ai_model_config",
        generator_model=generator_model, idempotency_salt="ai:" + name)
    out.update({"ai": True, "name": name, "reason": str(reason or ""),
                "requires_reembedding": False, "config": full})
    return out


def active_recipe(store) -> dict | None:
    """The recipe currently in effect (is_default), or None."""
    ensure_evolution_tables(store)
    with store.connect() as c, c.cursor() as cur:
        cur.execute("SELECT * FROM recipes WHERE is_default LIMIT 1")
        row = cur.fetchone()
    return _clean_row(row) if row else None


LIBRARY_ROOT = Path(__file__).resolve().parents[2] / "recipe_library"


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


def generated_code_execution_enabled() -> bool:
    """§12.1: default OFF.  A subprocess + static checks is not reliable
    isolation on this host, so generated code is generated/validated/
    packaged but not executed until a real OS boundary is verified."""
    return _env_flag("KNOWBASE_EVOLUTION_GENERATED_CODE_EXECUTION")


def isolation_verified() -> bool:
    return _env_flag("KNOWBASE_EVOLUTION_ISOLATION_VERIFIED")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)


def _clean_row(row):
    if row is None:
        return None
    out = {}
    for k, v in dict(row).items():
        out[k] = v.isoformat() if isinstance(v, datetime) else v
    return out


# --------------------------------------------------------------------------
# DDL (kept identical to backend/db/migrations/009_evolution.sql)
# --------------------------------------------------------------------------
EVOLUTION_DDL = """
CREATE TABLE IF NOT EXISTS recipes (
  recipe_id TEXT NOT NULL,
  version TEXT NOT NULL,
  name TEXT NOT NULL,
  lifecycle TEXT NOT NULL DEFAULT 'EXPERIMENTAL',
  runtime_status TEXT NOT NULL DEFAULT 'AVAILABLE',
  origin TEXT NOT NULL DEFAULT 'builtin',
  parent_recipe_id TEXT,
  parent_version TEXT,
  question_types JSONB NOT NULL DEFAULT '["*"]'::jsonb,
  components JSONB NOT NULL DEFAULT '[]'::jsonb,
  config JSONB NOT NULL DEFAULT '{}'::jsonb,
  manifest JSONB NOT NULL DEFAULT '{}'::jsonb,
  package_path TEXT,
  package_sha256 TEXT,
  validator_result JSONB,
  is_default BOOLEAN NOT NULL DEFAULT FALSE,
  previous_default_recipe_id TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  PRIMARY KEY (recipe_id, version)
);
CREATE TABLE IF NOT EXISTS recipe_feedback (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  trace_id UUID NOT NULL UNIQUE,
  chat_id UUID,
  recipe_id TEXT,
  recipe_version TEXT,
  question_type TEXT,
  index_version TEXT,
  answer_model TEXT,
  satisfaction INT,
  factual TEXT,
  evidence TEXT,
  reason TEXT,
  comment TEXT,
  binding_source TEXT NOT NULL DEFAULT 'execution_log',
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_recipe_feedback_recipe
  ON recipe_feedback(recipe_id, recipe_version, question_type, created_at DESC);
CREATE TABLE IF NOT EXISTS recipe_execution_logs (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  trace_id UUID,
  request_id TEXT,
  kind TEXT,
  recipe_id TEXT NOT NULL,
  recipe_version TEXT NOT NULL,
  question_type TEXT,
  index_version TEXT,
  answer_model TEXT,
  selection_mode TEXT NOT NULL DEFAULT 'default',
  status TEXT,
  duration_ms INT,
  evidence_count INT,
  fallback_used BOOLEAN NOT NULL DEFAULT FALSE,
  snapshot JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_recipe_exec_recipe
  ON recipe_execution_logs(recipe_id, recipe_version, question_type, created_at DESC);
CREATE INDEX IF NOT EXISTS ix_recipe_exec_trace
  ON recipe_execution_logs(trace_id);
CREATE TABLE IF NOT EXISTS recipe_generation_tasks (
  task_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  idempotency_key TEXT NOT NULL UNIQUE,
  status TEXT NOT NULL DEFAULT 'pending',
  source_recipe_id TEXT,
  source_version TEXT,
  candidate_recipe_id TEXT,
  candidate_version TEXT,
  diagnosis JSONB,
  variant JSONB,
  generator_model TEXT,
  prompt_version TEXT,
  validator_result JSONB,
  package_path TEXT,
  package_sha256 TEXT,
  error TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_recipe_gen_status
  ON recipe_generation_tasks(status, created_at DESC);
CREATE TABLE IF NOT EXISTS recipe_evaluations (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  recipe_id TEXT NOT NULL,
  recipe_version TEXT NOT NULL,
  baseline_recipe_id TEXT,
  baseline_version TEXT,
  kind TEXT NOT NULL,
  conclusion_tier INT NOT NULL DEFAULT 3,
  sample_size INT NOT NULL DEFAULT 0,
  report JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_recipe_eval_recipe
  ON recipe_evaluations(recipe_id, recipe_version, created_at DESC);
CREATE TABLE IF NOT EXISTS evolution_knowledge (
  slug TEXT PRIMARY KEY,
  entry_type TEXT NOT NULL DEFAULT 'experiment',
  title TEXT NOT NULL,
  hypothesis TEXT,
  method TEXT,
  changed TEXT,
  environment TEXT,
  observed_result TEXT,
  improvements JSONB NOT NULL DEFAULT '[]'::jsonb,
  degradations JSONB NOT NULL DEFAULT '[]'::jsonb,
  failure_causes JSONB NOT NULL DEFAULT '[]'::jsonb,
  applicability TEXT,
  credibility TEXT,
  detail JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

_ensured_for: set[int] = set()
_ensure_lock = threading.Lock()


def ensure_evolution_tables(store, *, force: bool = False) -> None:
    """Idempotent table creation + baseline registration + KB seed.

    Runs once per Store instance per process (DDL itself is IF NOT EXISTS,
    so a forced re-run is harmless).  Failures propagate to the caller --
    evolution endpoints surface them as 503, the trace path logs them.
    """
    key = id(store)
    with _ensure_lock:
        if key in _ensured_for and not force:
            return
        with store.connect() as c, c.cursor() as cur:
            cur.execute(EVOLUTION_DDL)
        register_baseline(store)
        seed_evolution_knowledge(store)
        _ensured_for.add(key)


# --------------------------------------------------------------------------
# Baseline recipe + snapshots
# --------------------------------------------------------------------------
def baseline_recipe(retrieval_cfg: dict | None = None) -> dict:
    """The live production chain expressed as a recipe (§12.4).

    Config values come from the actual retrieval config when supplied;
    missing keys fall back to the Retriever's own defaults.  Registering
    this recipe does not change any of them.
    """
    cfg = dict(PRODUCTION_DEFAULTS)
    for k, v in (retrieval_cfg or {}).items():
        if k in cfg and isinstance(v, (int, float)):
            cfg[k] = int(v)
    return {
        "recipe_id": BASELINE_RECIPE_ID,
        "version": BASELINE_VERSION,
        "name": "生产基线（混合检索+重排）",
        "lifecycle": "FROZEN_BASELINE",
        "runtime_status": "AVAILABLE",
        "origin": "builtin",
        "parent_recipe_id": None,
        "parent_version": None,
        "question_types": ["*"],
        "components": [
            {"type": "retrieval", "plugin_id": "builtin-hybrid-retrieval",
             "version": BASELINE_VERSION},
            {"type": "reranking", "plugin_id": "builtin-cross-encoder-rerank",
             "version": BASELINE_VERSION},
            {"type": "evidence_selector",
             "plugin_id": "builtin-diversify-final",
             "version": BASELINE_VERSION},
            {"type": "answer_strategy",
             "plugin_id": "builtin-fact-graded-answer",
             "version": BASELINE_VERSION},
        ],
        "config": cfg,
        "manifest": {
            "plugin_api_version": PLUGIN_API_VERSION,
            "note": "FROZEN_BASELINE: 停止主动研发，不代表高质量或已证明正确"
                    "（§12.4）；保留作比较基准与回滚目标。",
            "production_params_unchanged": True,
        },
    }


def register_baseline(store, retrieval_cfg: dict | None = None) -> dict:
    recipe = baseline_recipe(retrieval_cfg)
    with store.connect() as c, c.cursor() as cur:
        cur.execute(
            """INSERT INTO recipes (recipe_id, version, name, lifecycle,
                 runtime_status, origin, question_types, components, config,
                 manifest, is_default)
               VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s::jsonb,%s::jsonb,
                       NOT EXISTS (SELECT 1 FROM recipes WHERE is_default))
               ON CONFLICT (recipe_id, version) DO NOTHING""",
            (recipe["recipe_id"], recipe["version"], recipe["name"],
             recipe["lifecycle"], recipe["runtime_status"], recipe["origin"],
             json.dumps(recipe["question_types"]),
             json.dumps(recipe["components"], ensure_ascii=False),
             json.dumps(recipe["config"]),
             json.dumps(recipe["manifest"], ensure_ascii=False)))
    return recipe


_IDENT_RE = re.compile(
    r"([A-Za-z]{1,6}[-_]?\d{2,}|\d{4,}[-/]\d{1,4}|编号|型号|单号|合同号)")


def classify_question_type(question: str, plan: dict | None = None) -> str:
    """Coarse deterministic question typing (§4.1); extensible, not a model."""
    q = question or ""
    task = (plan or {}).get("task_type")
    if any(k in q for k in ("冲突", "矛盾", "不一致", "哪个为准")):
        return "conflict"
    if any(k in q for k in ("时间线", "先后", "历程", "什么时候开始",
                            "什么时候结束")):
        return "timeline"
    if any(k in q for k in ("旧版", "历史版本", "以前的版本", "上一版",
                            "变更记录")):
        return "history_version"
    if task == "cross_project_reasoning" or any(
            k in q for k in ("跨文档", "分别", "对比", "汇总各")):
        return "cross_document"
    if _IDENT_RE.search(q):
        return "exact_identifier"
    return "general_fact"


def recipe_snapshot(recipe: dict, *, index_version=None, answer_model=None,
                    prompt_version=None, question_type=None,
                    selection_mode="default") -> dict:
    """Immutable per-answer snapshot (§4.1/§12.7 benchmark snapshot)."""
    snap = {
        "recipe_id": recipe.get("recipe_id"),
        "recipe_version": recipe.get("version"),
        "lifecycle": recipe.get("lifecycle"),
        "runtime_status": recipe.get("runtime_status"),
        "components": recipe.get("components") or [],
        "config": recipe.get("config") or {},
        "index_version": index_version,
        "answer_model": answer_model,
        "prompt_version": prompt_version,
        "question_type": question_type,
        "selection_mode": selection_mode,
        "plugin_api_version": PLUGIN_API_VERSION,
        "snapshot_at": _now_iso(),
    }
    snap["snapshot_sha256"] = _sha256_text(_canonical_json(
        {k: v for k, v in snap.items() if k != "snapshot_at"}))
    return snap


def record_execution(store, *, trace_id, snapshot: dict, kind=None,
                     request_id=None, status=None, duration_ms=None,
                     evidence_count=None, fallback_used=False) -> str:
    ensure_evolution_tables(store)
    with store.connect() as c, c.cursor() as cur:
        cur.execute(
            """INSERT INTO recipe_execution_logs
                 (trace_id, request_id, kind, recipe_id, recipe_version,
                  question_type, index_version, answer_model, selection_mode,
                  status, duration_ms, evidence_count, fallback_used, snapshot)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb)
               RETURNING id::text""",
            (trace_id, request_id, kind, snapshot.get("recipe_id"),
             snapshot.get("recipe_version"), snapshot.get("question_type"),
             snapshot.get("index_version"), snapshot.get("answer_model"),
             snapshot.get("selection_mode") or "default", status,
             duration_ms, evidence_count, bool(fallback_used),
             json.dumps(snapshot, ensure_ascii=False, default=str)))
        return cur.fetchone()["id"]


# --------------------------------------------------------------------------
# Multi-dimensional feedback (§4.3 as amended by §12.2: no weighted total)
# --------------------------------------------------------------------------
FACTUAL_VALUES = ("accurate", "partially_accurate", "has_errors", "unknown")
EVIDENCE_VALUES = ("complete", "missing_important", "unsupported", "unknown")
REASON_VALUES = ("none", "not_found", "ranking", "reasoning", "other")


def validate_feedback(payload: dict) -> dict:
    """Normalize one feedback submission; raises ValueError on bad input.

    Unknown / not-rated dimensions stay None and are excluded from
    denominators later -- never counted as zero or negative (§12.2).
    """
    if not isinstance(payload, dict):
        raise ValueError("feedback payload must be an object")
    out = {}
    sat = payload.get("satisfaction")
    if sat is not None:
        if isinstance(sat, bool) or not isinstance(sat, int) \
                or not 1 <= sat <= 5:
            raise ValueError("satisfaction must be an integer 1-5 or null")
    out["satisfaction"] = sat
    for field, allowed in (("factual", FACTUAL_VALUES),
                           ("evidence", EVIDENCE_VALUES),
                           ("reason", REASON_VALUES)):
        v = payload.get(field)
        if v is not None and v not in allowed:
            raise ValueError(f"{field} must be one of {allowed} or null")
        out[field] = v
    comment = payload.get("comment")
    out["comment"] = str(comment)[:2000] if comment else None
    if all(out[k] is None for k in
           ("satisfaction", "factual", "evidence", "reason")):
        raise ValueError("feedback must rate at least one dimension")
    return out


def feedback_stats(rows: list[dict]) -> dict:
    """Per-dimension statistics.  Deliberately NO combined/weighted score:
    satisfaction cannot offset factual or evidence degradation (§12.2).
    Satisfaction is ordinal; its mean is an experience indicator only.
    """
    rows = list(rows or [])
    sat = [r["satisfaction"] for r in rows
           if isinstance(r.get("satisfaction"), int)]
    stats = {
        "sample_size": len(rows),
        "satisfaction": {
            "n": len(sat),
            "distribution": {str(i): sat.count(i) for i in range(1, 6)},
            "mean_ordinal_indicator":
                round(sum(sat) / len(sat), 3) if sat else None,
            "note": "有序等级均值，仅作体验指标，非精确质量测量",
        },
    }
    for field, allowed, negative in (
            ("factual", FACTUAL_VALUES, ("has_errors",)),
            ("evidence", EVIDENCE_VALUES,
             ("missing_important", "unsupported"))):
        vals = [r.get(field) for r in rows if r.get(field) in allowed]
        judged = [v for v in vals if v != "unknown"]
        neg = sum(1 for v in judged if v in negative)
        stats[field] = {
            "n": len(vals),
            "n_judged": len(judged),
            "n_unknown": len(vals) - len(judged),
            "distribution": {v: vals.count(v) for v in allowed},
            "negative_count": neg,
            "negative_rate": round(neg / len(judged), 4) if judged else None,
        }
    reasons = [r.get("reason") for r in rows if r.get("reason")]
    stats["reason"] = {"n": len(reasons),
                       "distribution": {v: reasons.count(v)
                                        for v in REASON_VALUES}}
    by_type: dict[str, list[dict]] = {}
    for r in rows:
        by_type.setdefault(r.get("question_type") or "unknown", []).append(r)
    stats["by_question_type"] = {
        qt: {"sample_size": len(rs),
             "satisfaction_n": sum(1 for r in rs
                                   if isinstance(r.get("satisfaction"), int)),
             "factual_negative": sum(1 for r in rs
                                     if r.get("factual") == "has_errors"),
             "evidence_negative": sum(
                 1 for r in rs if r.get("evidence") in
                 ("missing_important", "unsupported"))}
        for qt, rs in sorted(by_type.items())}
    stats["weighted_total_score"] = None
    stats["weighted_total_score_note"] = "§12.2 已取消加权总分，各维度分别统计"
    return stats


def save_feedback(store, payload: dict) -> dict:
    """Persist feedback bound server-side to the actual answer (§3.5).

    The client supplies trace_id (or chat_id) plus ratings only; recipe,
    version, question type, index and model come from the execution log /
    trace row, never from the client.  Re-submitting for the same trace
    updates the row instead of double-counting (§4.3).
    """
    ensure_evolution_tables(store)
    ratings = validate_feedback(payload)
    trace_id = payload.get("trace_id")
    chat_id = payload.get("chat_id")
    if not trace_id and not chat_id:
        raise ValueError("trace_id or chat_id is required")
    with store.connect() as c, c.cursor() as cur:
        if trace_id:
            cur.execute(
                "SELECT trace_id::text, chat_id::text, index_version, model,"
                " plan FROM query_traces WHERE trace_id=%s", (trace_id,))
        else:
            cur.execute(
                "SELECT trace_id::text, chat_id::text, index_version, model,"
                " plan FROM query_traces WHERE chat_id=%s"
                " ORDER BY created_at DESC LIMIT 1", (chat_id,))
        trace = cur.fetchone()
        if not trace:
            raise LookupError("trace not found for feedback binding")
        trace_id = trace["trace_id"]
        cur.execute(
            "SELECT recipe_id, recipe_version, question_type, index_version,"
            " answer_model FROM recipe_execution_logs WHERE trace_id=%s"
            " ORDER BY created_at DESC LIMIT 1", (trace_id,))
        exe = cur.fetchone()
        if exe:
            binding = "execution_log"
            recipe_id, recipe_version = exe["recipe_id"], exe["recipe_version"]
            qtype = exe["question_type"]
            index_version = exe["index_version"] or trace["index_version"]
            model = exe["answer_model"] or trace["model"]
        else:
            # Pre-evolution trace: the recipe that produced it is unknown.
            # Say so instead of silently attributing it to the baseline.
            binding = "trace_without_execution_log_recipe_unknown"
            recipe_id = recipe_version = None
            plan = trace.get("plan") or {}
            qtype = (plan.get("recipe_snapshot") or {}).get("question_type")
            index_version, model = trace["index_version"], trace["model"]
        cur.execute(
            """INSERT INTO recipe_feedback
                 (trace_id, chat_id, recipe_id, recipe_version, question_type,
                  index_version, answer_model, satisfaction, factual,
                  evidence, reason, comment, binding_source)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (trace_id) DO NOTHING
               RETURNING *""",
            (trace_id, trace.get("chat_id"), recipe_id, recipe_version,
             qtype, index_version, model, ratings["satisfaction"],
             ratings["factual"], ratings["evidence"], ratings["reason"],
             ratings["comment"], binding))
        row = cur.fetchone()
        if row is None:
            raise ValueError("already rated: feedback cannot be modified")
        return _clean_row(row)


def get_feedback_by_chat_ids(store, chat_ids) -> dict:
    ensure_evolution_tables(store)
    ids = [str(x) for x in (chat_ids or []) if x]
    if not ids:
        return {}
    with store.connect() as c, c.cursor() as cur:
        cur.execute(
            "SELECT chat_id::text AS chat_id, satisfaction, factual, evidence"
            " FROM recipe_feedback WHERE chat_id::text = ANY(%s)", (ids,))
        return {r["chat_id"]: _clean_row(r) for r in cur.fetchall()}


def get_feedback_stats(store, recipe_id: str | None = None,
                       recipe_version: str | None = None) -> dict:
    ensure_evolution_tables(store)
    sql = "SELECT * FROM recipe_feedback WHERE 1=1"
    params: list = []
    if recipe_id:
        sql += " AND recipe_id=%s"
        params.append(recipe_id)
    if recipe_version:
        sql += " AND recipe_version=%s"
        params.append(recipe_version)
    with store.connect() as c, c.cursor() as cur:
        cur.execute(sql, params)
        rows = [_clean_row(r) for r in cur.fetchall()]
    return feedback_stats(rows)


# --------------------------------------------------------------------------
# Deterministic diagnosis (§5): hypotheses with signals, never facts
# --------------------------------------------------------------------------
def _layer_candidates(trace: dict) -> dict[str, list]:
    layers = {}
    for layer in trace.get("retrieval_layers") or []:
        layers[layer.get("layer_name")] = layer.get("candidates") or []
    retrieval = trace.get("retrieval") or {}
    if isinstance(retrieval, dict):
        for name in ("dense", "bm25", "pool", "rerank", "final"):
            if isinstance(retrieval.get(name), list):
                layers.setdefault(name, retrieval[name])
    return layers


def classify_failure(trace: dict, feedback: dict | None = None,
                     current_index_version: str | None = None) -> list[dict]:
    """Rule-based attribution for one trace (+ optional feedback).

    Returns findings [{category, signals, strength, is_hypothesis: True,
    algorithm_candidate_plausible}].  Empty evidence alone cannot prove
    whether the source is missing or retrieval missed, so that finding is
    explicitly weak.
    """
    trace = trace or {}
    fb = feedback or {}
    findings: list[dict] = []

    def add(category, signal, strength="moderate"):
        for f in findings:
            if f["category"] == category:
                f["signals"].append(signal)
                if strength == "strong":
                    f["strength"] = "strong"
                return
        findings.append({
            "category": category, "signals": [signal],
            "strength": strength, "is_hypothesis": True,
            "algorithm_candidate_plausible":
                category in ALGORITHM_CATEGORIES})

    evidence = trace.get("evidence_snapshot") or []
    layers = _layer_candidates(trace)
    pool = layers.get("rerank") or layers.get("pool") or []
    dense = layers.get("dense") or []
    bm25 = layers.get("bm25") or []
    err_cat = trace.get("error_category") or ""

    if "plugin" in err_cat:
        add("PLUGIN_ERROR", f"error_category={err_cat}", "strong")
    if err_cat == "model_error" or trace.get("truncated"):
        add("GENERATION_ERROR",
            f"error_category={err_cat or '-'} truncated="
            f"{bool(trace.get('truncated'))}", "strong")
    if current_index_version and trace.get("index_version") \
            and trace["index_version"] != current_index_version:
        add("INDEX_STALE",
            f"trace index {trace['index_version']} != current "
            f"{current_index_version}")
    blob = _canonical_json({k: trace.get(k) for k in
                            ("retrieval", "plan", "security_audit")})
    if "needs_ocr" in blob:
        add("PARSE_LOSS", "trace metadata flags needs_ocr content")

    if not evidence:
        if pool:
            add("CONTEXT_ASSEMBLY",
                f"pool had {len(pool)} candidates but final evidence empty")
        elif dense or bm25:
            add("RETRIEVAL_MISS",
                "dense/bm25 returned candidates but none reached evidence")
        else:
            add("SOURCE_MISSING",
                "no candidates in any stored layer; cannot distinguish "
                "missing source from retrieval miss on trace alone", "weak")
    if fb.get("reason") == "not_found":
        add("RETRIEVAL_MISS" if (pool or evidence) else "SOURCE_MISSING",
            "user feedback reason=not_found",
            "moderate" if (pool or evidence) else "weak")
    if fb.get("reason") == "ranking":
        add("RERANK_MISS", "user feedback reason=ranking")
    if fb.get("reason") == "reasoning":
        add("GENERATION_ERROR", "user feedback reason=reasoning")
    if fb.get("evidence") in ("missing_important", "unsupported"):
        add("CONTEXT_ASSEMBLY" if evidence else "RETRIEVAL_MISS",
            f"user feedback evidence={fb['evidence']}")
    if fb.get("factual") == "has_errors" and evidence:
        add("GENERATION_ERROR",
            "user feedback factual=has_errors despite evidence present")

    fa = trace.get("fact_assessment") or {}
    if isinstance(fa, dict):
        quote = fa.get("quote_substring_check") or {}
        checked, passed = quote.get("checked") or 0, quote.get("passed") or 0
        if checked and passed < checked:
            add("CITATION_ERROR",
                f"quote substring check {passed}/{checked} passed")
        if fa.get("invalid_facts"):
            add("CITATION_ERROR",
                f"{len(fa['invalid_facts'])} invalid fact(s) recorded")
        decision = fa.get("decision") or {}
        if decision.get("decision") in ("abstain", "ABSTAIN") \
                and fb.get("factual") in ("accurate", "partially_accurate"):
            add("CONTEXT_ASSEMBLY",
                "system abstained but user rated answer factual")

    question = trace.get("question") or ""
    if evidence and classify_question_type(question) == "exact_identifier":
        idents = [t for t in re.findall(r"[A-Za-z]{1,6}[-_]?\d{2,}|\d{4,}",
                                        question)]
        texts = " ".join(str(e.get("text_snapshot") or "") for e in evidence
                         if isinstance(e, dict))
        if idents and not any(i in texts for i in idents):
            add("ENTITY_LINK_ERROR",
                f"identifier(s) {idents} absent from evidence text")
    if not findings:
        add("UNKNOWN", "no deterministic signal matched", "weak")
    return findings


def diagnose(store, *, limit: int = 100,
             current_index_version: str | None = None,
             persist: bool = True) -> dict:
    """Aggregate diagnosis over recent traces + feedback (§5).

    Output is an experiment hypothesis report: pattern counts, sample
    sizes, evidence strength, and which categories may plausibly feed
    candidate generation vs which are root-cause reports (source/parse/
    index).  No production change is made.
    """
    ensure_evolution_tables(store)
    limit = max(1, min(int(limit), 500))
    with store.connect() as c, c.cursor() as cur:
        cur.execute(
            "SELECT trace_id::text, kind, question, status, index_version,"
            " evidence_snapshot, retrieval, plan, fact_assessment,"
            " error_category, truncated, duration_ms, created_at"
            " FROM query_traces ORDER BY created_at DESC LIMIT %s", (limit,))
        traces = [_clean_row(r) for r in cur.fetchall()]
        cur.execute("SELECT * FROM recipe_feedback")
        feedback_by_trace = {str(r["trace_id"]): _clean_row(r)
                             for r in cur.fetchall()}
    patterns: dict[str, dict] = {}
    per_trace = []
    negative = 0
    for trace in traces:
        fb = feedback_by_trace.get(str(trace["trace_id"]))
        is_negative = bool(fb and (
            fb.get("factual") == "has_errors"
            or fb.get("evidence") in ("missing_important", "unsupported")
            or (isinstance(fb.get("satisfaction"), int)
                and fb["satisfaction"] <= 2)))
        findings = classify_failure(trace, fb, current_index_version)
        # Only count a trace toward failure patterns when something is
        # actually wrong (error/abstain/negative feedback/no evidence);
        # otherwise UNKNOWN noise would swamp the report.
        is_failure = bool(is_negative or trace.get("error_category")
                          or not (trace.get("evidence_snapshot") or []))
        if is_negative:
            negative += 1
        if is_failure:
            per_trace.append({"trace_id": trace["trace_id"],
                              "findings": findings})
            for f in findings:
                p = patterns.setdefault(f["category"], {
                    "category": f["category"], "trace_count": 0,
                    "signals": [], "algorithm_candidate_plausible":
                        f["algorithm_candidate_plausible"]})
                p["trace_count"] += 1
                for s in f["signals"]:
                    if s not in p["signals"] and len(p["signals"]) < 8:
                        p["signals"].append(s)
    ranked = sorted(patterns.values(),
                    key=lambda p: -p["trace_count"])
    report = {
        "kind": "diagnosis_hypothesis_report",
        "is_hypothesis": True,
        "note": "诊断是实验假设不是事实结论（§5）；样本量如实标注，"
                "结论按 §1.2 分档，不得跨档宣称。",
        "conclusion_tier": 3,
        "conclusion_tier_name": CONCLUSION_TIERS[3],
        "sample": {"traces_examined": len(traces),
                   "traces_with_feedback": sum(
                       1 for t in traces
                       if str(t["trace_id"]) in feedback_by_trace),
                   "negative_feedback_traces": negative,
                   "failure_traces": len(per_trace)},
        "patterns": ranked,
        "candidate_directions": [
            {"category": p["category"], "trace_count": p["trace_count"],
             "hypothesis": f"{p['category']} 可能与算法环节有关，"
                           "可生成配置变体候选并用 Replay/Shadow 验证"}
            for p in ranked if p["algorithm_candidate_plausible"]
            and p["category"] != "UNKNOWN"],
        "root_cause_reports": [
            {"category": p["category"], "trace_count": p["trace_count"],
             "action": "资料/解析/索引问题，报告根因，不生成算法候选"}
            for p in ranked if not p["algorithm_candidate_plausible"]
            and p["category"] != "UNKNOWN"],
        "per_trace": per_trace[:50],
        "generated_at": _now_iso(),
    }
    if persist:
        slug = "diagnosis-" + _sha256_text(
            _canonical_json([p["category"] + str(p["trace_count"])
                             for p in ranked])
            + report["generated_at"])[:16]
        with store.connect() as c, c.cursor() as cur:
            cur.execute(
                """INSERT INTO evolution_knowledge
                     (slug, entry_type, title, hypothesis, observed_result,
                      credibility, detail)
                   VALUES (%s,'diagnosis',%s,%s,%s,%s,%s::jsonb)
                   ON CONFLICT (slug) DO NOTHING""",
                (slug, "失败诊断假设报告",
                 "; ".join(p["category"] for p in ranked) or "无模式",
                 f"examined={len(traces)} failures={len(per_trace)}",
                 "hypothesis_only",
                 json.dumps(report, ensure_ascii=False, default=str)))
        report["knowledge_slug"] = slug
    return report


# --------------------------------------------------------------------------
# Validator (§6.2/§7): static AST allowlist.  Passing validation does NOT
# make generated code safe to execute (§12.1) -- it only gates packaging.
# --------------------------------------------------------------------------
ALLOWED_IMPORTS = frozenset({
    "math", "statistics", "re", "json", "collections", "itertools",
    "functools", "typing", "dataclasses", "datetime",
})
FORBIDDEN_NAMES = frozenset({
    "eval", "exec", "compile", "__import__", "open", "input", "globals",
    "locals", "vars", "getattr", "setattr", "delattr", "breakpoint",
    "exit", "quit", "help", "memoryview",
})
_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")


def validate_plugin_source(source: str) -> dict:
    """Static check of generated plugin code.  Allowlist imports, no
    dynamic execution, no dunder access, must define execute(request,
    context).  Returns {valid, errors, warnings} -- never raises."""
    errors: list[str] = []
    warnings: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {"valid": False, "errors": [f"syntax_error: {exc}"],
                "warnings": []}
    has_execute = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    errors.append(f"forbidden_import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if node.level or root not in ALLOWED_IMPORTS:
                errors.append(f"forbidden_import_from: {node.module}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                errors.append(f"forbidden_name: {node.id}")
            if node.id.startswith("__") and node.id.endswith("__"):
                errors.append(f"dunder_name: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                errors.append(f"dunder_attribute: {node.attr}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == "execute" and node.col_offset == 0:
                args = [a.arg for a in node.args.args]
                if len(args) >= 2:
                    has_execute = True
                else:
                    errors.append("execute must accept (request, context)")
            for dec in node.decorator_list:
                if isinstance(dec, ast.Name) and dec.id in FORBIDDEN_NAMES:
                    errors.append(f"forbidden_decorator: {dec.id}")
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, str) and (
                    "postgresql://" in node.value
                    or "KNOWBASE_DB" in node.value
                    or "api_key" in node.value.lower()):
                errors.append("secret_shaped_string_literal")
    if not has_execute:
        errors.append("missing_top_level_execute(request, context)")
    if len(source) > 200_000:
        errors.append("source_too_large")
    return {"valid": not errors, "errors": sorted(set(errors)),
            "warnings": warnings}


def validate_manifest(manifest: dict) -> dict:
    errors = []
    if not isinstance(manifest, dict):
        return {"valid": False, "errors": ["manifest_not_object"]}
    for field in ("plugin_id", "version", "plugin_api_version", "type",
                  "entrypoint"):
        if not manifest.get(field):
            errors.append(f"missing_field: {field}")
    if manifest.get("plugin_api_version") not in (None, PLUGIN_API_VERSION):
        errors.append("incompatible_plugin_api_version: "
                      f"{manifest.get('plugin_api_version')}")
    if manifest.get("version") and not _SEMVER_RE.match(
            str(manifest["version"])):
        errors.append("version_not_semver")
    if manifest.get("entrypoint") not in (None, "recipe.py:execute"):
        errors.append("entrypoint_must_be_recipe.py:execute")
    caps = manifest.get("capabilities") or []
    forbidden_caps = {"network", "filesystem_write", "database",
                      "process", "environment"}
    bad = forbidden_caps.intersection(caps)
    if bad:
        errors.append(f"capabilities_exceed_runtime_allowance: {sorted(bad)}")
    return {"valid": not errors, "errors": errors}


# --------------------------------------------------------------------------
# Evolution Knowledge Base (§12.6), seeded with M5-M7 negative results.
# Conclusions are scoped to the conditions tested; never universal truths.
# --------------------------------------------------------------------------
KB_SEED = [
    {"slug": "m4-expand-recall-pool", "title": "扩大召回池不提高最终召回",
     "hypothesis": "pool/Final 扩大可提高 Recall@10",
     "method": "M4-1/M4-2 pool、RRF、权重、Final15/20 离线精确重算与配对",
     "changed": "rerank_top_n/final_context/rrf 权重",
     "environment": "冻结语料 122 文档，Gold 81 题，生产 Final10/pool60",
     "observed_result": "各变体 ≤ baseline；Final15/20 联合改善 0 题；"
                        "max_per_doc=4 为已测最优",
     "degradations": ["延迟与上下文噪声上升"],
     "failure_causes": ["瓶颈是证据判别而非召回量"],
     "applicability": "当前 reranker/Final10 条件下；换判别器需重测",
     "credibility": "offline_recomputation_plus_paired_eval"},
    {"slug": "m4-passage-title-prefix", "title": "passage1200/标题前缀被否",
     "hypothesis": "更长 passage 或标题前缀改善重排判别",
     "method": "M4-3 离线实验", "changed": "passage_truncate_chars=1200",
     "environment": "同冻结语料与 Gold",
     "observed_result": "两者均被拒绝，未进生产",
     "applicability": "当前 reranker 与语料", "credibility": "paired_eval"},
    {"slug": "m5-prescreen-token-overlap",
     "title": "字面 token-overlap 预筛不能作引文支持门禁",
     "hypothesis": "字面重叠可预筛引文支持",
     "method": "M5-0 82 对人工标注校准",
     "observed_result": "precision 0.667（线 0.80 未达），加权 recall 0.183，"
                        "分层几乎不判别；降级为参考信号",
     "applicability": "字面重叠类预筛", "credibility": "human_annotation_82"},
    {"slug": "m5-abstention-calibration", "title": "拒答校准以错答换误拒",
     "hypothesis": "信号阈值校准可同时降误拒与错答",
     "method": "M5-2 真实 API 配对",
     "observed_result": "误拒 30→9，但错答 16→29/30/32，联合门禁失败并回滚；"
                        "PARTIAL 呈现主题相关材料是主因",
     "applicability": "当前信号与 PARTIAL 呈现方式",
     "credibility": "real_api_paired"},
    {"slug": "m5-reranker-discrimination",
     "title": "本地 reranker 证据判别 pairwise 0.184",
     "hypothesis": "现 reranker 可判别支持/不支持证据",
     "method": "M5-3C1 冻结判别评测集",
     "observed_result": "pairwise 0.184 vs 暂定线 0.75，未达且不降线",
     "applicability": "当前本地 reranker 与随机抽取语料（语料质量混杂）",
     "credibility": "frozen_eval_set"},
    {"slug": "m5-cloud-llm-rerank", "title": "云 LLM 离线判别 0.593 仍未达线",
     "hypothesis": "云端强模型可作证据判别器",
     "method": "M5-3C2 离线测量，L3 零外发",
     "observed_result": "pairwise 0.593 有改善但低于 0.75；56s/题延迟独立否决；"
                        "未切生产",
     "applicability": "该模型与该语料；语料完整性可能限制判别上限",
     "credibility": "offline_measurement"},
    {"slug": "m5-query-expansion", "title": "查询扩展无类别有效",
     "hypothesis": "query expansion 改善召回/判别",
     "method": "M5-3A 分类实验", "observed_result": "无一类有效",
     "applicability": "已测扩展方式", "credibility": "paired_eval"},
    {"slug": "m6-association-edges", "title": "关联边不等于可靠知识关联",
     "hypothesis": "稀有锚点共现边可作知识关联",
     "method": "M6-0/M6-0.6 两轮 30 边人工标注，边密度 45.8%",
     "observed_result": "严格 precision 0.100/0.033，价值 precision "
                        "0.633/0.400，噪声 0.600；分数不可作展示阈值；"
                        "不进正式知识层，仅只读「可能相关·未验证」",
     "applicability": "确定性共现边与当前语料",
     "credibility": "human_annotation_60_edges"},
    {"slug": "m6-association-hints-retrieval",
     "title": "关联提示进检索链零增益",
     "hypothesis": "关联提示改善跨文档完整性",
     "method": "M6-0.7 23 题 92 条配对 A/B",
     "observed_result": "ΔR=0，核心双边完整性同为 0.50，B 侧 +26% 时间、"
                        "约 +2263 token 换零增益；不进检索链",
     "applicability": "预建边提示方式；问题驱动补检是另一路线",
     "credibility": "paired_ab_23_questions"},
    {"slug": "m7-supplementary-retrieval",
     "title": "补检机制不等于缺失证据识别",
     "hypothesis": "缺失侧补检可识别并补齐证据",
     "method": "阶段 7 补检实验（§0.1 归纳）",
     "observed_result": "未证明能可靠识别缺失证据；路线未进生产",
     "applicability": "已测补检触发方式", "credibility": "experiment_summary"},
]


def seed_evolution_knowledge(store) -> int:
    with store.connect() as c, c.cursor() as cur:
        for entry in KB_SEED:
            cur.execute(
                """INSERT INTO evolution_knowledge
                     (slug, entry_type, title, hypothesis, method, changed,
                      environment, observed_result, improvements,
                      degradations, failure_causes, applicability,
                      credibility, detail)
                   VALUES (%s,'experiment',%s,%s,%s,%s,%s,%s,%s::jsonb,
                           %s::jsonb,%s::jsonb,%s,%s,%s::jsonb)
                   ON CONFLICT (slug) DO NOTHING""",
                (entry["slug"], entry["title"], entry.get("hypothesis"),
                 entry.get("method"), entry.get("changed"),
                 entry.get("environment"), entry.get("observed_result"),
                 json.dumps(entry.get("improvements") or [],
                            ensure_ascii=False),
                 json.dumps(entry.get("degradations") or [],
                            ensure_ascii=False),
                 json.dumps(entry.get("failure_causes") or [],
                            ensure_ascii=False),
                 entry.get("applicability"), entry.get("credibility"),
                 json.dumps({"source": "spec_v3_12.6_seed_m5_m7"},
                            ensure_ascii=False)))
    return len(KB_SEED)


def list_knowledge(store, *, entry_type: str | None = None,
                   limit: int = 100) -> list[dict]:
    ensure_evolution_tables(store)
    sql = "SELECT * FROM evolution_knowledge WHERE 1=1"
    params: list = []
    if entry_type:
        sql += " AND entry_type=%s"
        params.append(entry_type)
    sql += " ORDER BY created_at ASC LIMIT %s"
    params.append(max(1, min(int(limit), 500)))
    with store.connect() as c, c.cursor() as cur:
        cur.execute(sql, params)
        return [_clean_row(r) for r in cur.fetchall()]


def check_variant_against_knowledge(variant: dict) -> list[dict]:
    """Flag config variants that repeat already-denied routes (§12.6).
    Warnings, not a hard ban: conditions may have changed, but the repeat
    must be conscious and recorded."""
    warnings = []
    v = variant or {}
    if (v.get("rerank_top_n") or 0) > PRODUCTION_DEFAULTS["rerank_top_n"]:
        warnings.append({"slug": "m4-expand-recall-pool",
                         "warning": "扩大 pool 已被 M4-1 否定（当前条件下）"})
    if (v.get("final_context") or 0) > PRODUCTION_DEFAULTS["final_context"]:
        warnings.append({"slug": "m4-expand-recall-pool",
                         "warning": "Final>10 已被 M4-2 否定（联合改善 0 题）"})
    if (v.get("passage_truncate_chars") or 0) > 600:
        warnings.append({"slug": "m4-passage-title-prefix",
                         "warning": "passage>600 方向 M4-3 已测被拒"})
    return warnings


# --------------------------------------------------------------------------
# Candidate generation (§6.1): config variant + complete plugin package.
# Deterministic generator (no model call): diagnosis category -> bounded
# variant presets that do not repeat denied routes by default.
# --------------------------------------------------------------------------
VARIANT_PRESETS = {
    "RERANK_MISS": {"max_per_doc_final": 3},
    "CONTEXT_ASSEMBLY": {"max_per_doc_final": 3, "pool_per_doc": 12},
    "RETRIEVAL_MISS": {"dense_top_k": 70, "bm25_top_k": 140},
    "ENTITY_LINK_ERROR": {"bm25_top_k": 160, "rrf_k": 40},
    "GENERATION_ERROR": {"final_context": 8},
    "CITATION_ERROR": {"final_context": 8, "max_per_doc_final": 3},
    "UNKNOWN": {"rrf_k": 40},
}

_PLUGIN_TEMPLATE = '''"""Generated evidence-selector plugin (config variant carrier).

Implements the v1 plugin contract execute(request, context): diversify
candidate evidence by document with a per-document cap from config.
Generated code is validated and packaged but NOT executed by default
(spec v3 section 12.1: subprocess isolation is not a security boundary).
"""
import json


def execute(request, context):
    config = (context or {}).get("config") or {}
    max_per_doc = int(config.get("max_per_doc_final", 4))
    limit = int(config.get("final_context", 10))
    candidates = (request or {}).get("candidates") or []
    selected = []
    per_doc = {}
    for cand in candidates:
        doc = cand.get("document_id") or cand.get("doc_key") or "unknown"
        if per_doc.get(doc, 0) >= max_per_doc:
            continue
        per_doc[doc] = per_doc.get(doc, 0) + 1
        selected.append(cand)
        if len(selected) >= limit:
            break
    return {
        "status": "ok",
        "data": {"selected_ids": [c.get("id") for c in selected],
                 "selected_count": len(selected)},
        "metadata": {"max_per_doc_final": max_per_doc, "limit": limit,
                     "config_echo": json.loads(json.dumps(config))},
        "warnings": [],
        "error": None,
    }
'''

_PLUGIN_TEST_TEMPLATE = '''"""Contract test for the generated plugin (exploratory, section 12.5:
independent verification comes from stored-trace Replay/Shadow, not from
this self-test)."""
from recipe import execute


def test_execute_diversifies():
    req = {"candidates": [
        {"id": "a1", "document_id": "a"}, {"id": "a2", "document_id": "a"},
        {"id": "b1", "document_id": "b"}]}
    out = execute(req, {"config": {"max_per_doc_final": 1,
                                   "final_context": 10}})
    assert out["status"] == "ok"
    assert out["data"]["selected_ids"] == ["a1", "b1"]
'''


def validate_variant(variant: dict) -> dict:
    if not isinstance(variant, dict) or not variant:
        raise ValueError("variant must be a non-empty object")
    out = {}
    for key, value in variant.items():
        if key not in VARIANT_BOUNDS:
            raise ValueError(f"unknown variant parameter: {key}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"variant {key} must be numeric")
        lo, hi = VARIANT_BOUNDS[key]
        if not lo <= int(value) <= hi:
            raise ValueError(
                f"variant {key}={value} outside safe bounds [{lo},{hi}]")
        out[key] = int(value)
    return out


def build_candidate_package(*, recipe_id: str, version: str, config: dict,
                            variant: dict, diagnosis: dict | None,
                            library_root: Path | None = None) -> dict:
    """Write the complete immutable package; returns path + sha256 +
    validator result.  Refuses to overwrite an existing version."""
    root = Path(library_root) if library_root else LIBRARY_ROOT
    pkg = root / "generated" / recipe_id / version
    if pkg.exists() and any(pkg.iterdir()):
        # Candidate was deleted from DB but package kept: reuse only
        # if identical config, never overwrite a different package.
        try:
            existing = json.loads(
                (pkg / "config.json").read_text(encoding="utf-8"))
            man = json.loads(
                (pkg / "manifest.json").read_text(encoding="utf-8"))
        except Exception:
            raise FileExistsError(f"package version already exists: {pkg}")
        if existing.get("config") == config and \
                existing.get("variant") == variant:
            validator = {
                "source": validate_plugin_source(_PLUGIN_TEMPLATE),
                "manifest": validate_manifest(man)}
            validator["valid"] = validator["source"]["valid"] \
                and validator["manifest"]["valid"]
            digest = hashlib.sha256()
            for rel in sorted(p.relative_to(pkg).as_posix()
                              for p in pkg.rglob("*") if p.is_file()):
                digest.update(rel.encode())
                digest.update((pkg / rel).read_bytes())
            return {"package_path": str(pkg),
                    "package_sha256": digest.hexdigest(),
                    "manifest": man, "validator_result": validator}
        raise FileExistsError(f"package version already exists: {pkg}")
    (pkg / "tests").mkdir(parents=True, exist_ok=True)
    manifest = {
        "plugin_id": recipe_id, "version": version,
        "plugin_api_version": PLUGIN_API_VERSION,
        "type": "evidence_selector", "entrypoint": "recipe.py:execute",
        "supported_question_types": ["*"],
        "capabilities": [], "dependencies": [],
        "resource_limits": {"timeout_s": 30, "memory_mb": 512},
        "parent_version": BASELINE_VERSION,
        "origin": "generated_config_variant",
        "generated_code_execution": "disabled_by_default_section_12_1",
    }
    files = {
        "manifest.json": json.dumps(manifest, ensure_ascii=False, indent=2),
        "config.json": json.dumps({"config": config, "variant": variant},
                                  ensure_ascii=False, indent=2),
        "recipe.py": _PLUGIN_TEMPLATE,
        "README.md": (
            f"# {recipe_id} {version}\n\n"
            f"配置变体候选，父版本 {BASELINE_RECIPE_ID} {BASELINE_VERSION}。\n"
            f"变体: `{json.dumps(variant, ensure_ascii=False)}`\n\n"
            "生成代码默认不执行（规格 §12.1 隔离不可靠）；候选以配置变体"
            "形式经 Replay/Shadow 配对比较，结论分档见评测报告。\n"
            f"诊断依据: `{json.dumps(diagnosis or {}, ensure_ascii=False)[:1000]}`\n"),
        "requirements.lock": "# no third-party dependencies\n",
        "tests/test_recipe.py": _PLUGIN_TEST_TEMPLATE,
    }
    digest = hashlib.sha256()
    for rel, content in sorted(files.items()):
        (pkg / rel).write_text(content, encoding="utf-8")
        digest.update(rel.encode())
        digest.update(content.encode("utf-8"))
    validator = {
        "source": validate_plugin_source(_PLUGIN_TEMPLATE),
        "manifest": validate_manifest(manifest),
    }
    validator["valid"] = validator["source"]["valid"] \
        and validator["manifest"]["valid"]
    return {"package_path": str(pkg), "package_sha256": digest.hexdigest(),
            "manifest": manifest, "validator_result": validator}


def generate_candidate(store=None, *, diagnosis: dict | None = None,
                       variant: dict | None = None,
                       category: str | None = None,
                       library_root: Path | None = None,
                       generator_model: str | None = None,
                       base_config: dict | None = None,
                       display_name: str | None = None,
                       origin: str = "generated_config_variant",
                       idempotency_salt: str | None = None) -> dict:
    """Generate one candidate (idempotent per diagnosis+variant).

    With store=None this is a pure package build (used by tests); with a
    store it also registers the recipe + generation task.  The candidate
    is EXPERIMENTAL/AVAILABLE as a *config variant*; its generated code
    is not executed (see module docstring).
    """
    if variant is None:
        cat = category or _top_diagnosis_category(diagnosis) or "UNKNOWN"
        variant = dict(VARIANT_PRESETS.get(cat, VARIANT_PRESETS["UNKNOWN"]))
    variant = validate_variant(variant)
    kb_warnings = check_variant_against_knowledge(variant)
    config = dict(PRODUCTION_DEFAULTS)
    if base_config:
        config.update({k: int(v) for k, v in base_config.items()
                       if k in config and isinstance(v, (int, float))})
    config.update(variant)
    parent_id, parent_version = BASELINE_RECIPE_ID, BASELINE_VERSION
    if store is not None:
        _base = current_baseline(store)
        if _base:
            parent_id, parent_version = _base["recipe_id"], _base["version"]
    idem = _sha256_text(_canonical_json({
        "base": [parent_id, parent_version], "base_config": base_config,
        "variant": variant,
        "diagnosis_patterns": (diagnosis or {}).get("patterns"), "salt": idempotency_salt}))[:24]
    recipe_id = f"candidate-{idem[:12]}"
    version = "0.1.0"

    if store is not None:
        ensure_evolution_tables(store)
        with store.connect() as c, c.cursor() as cur:
            cur.execute("SELECT * FROM recipe_generation_tasks"
                        " WHERE idempotency_key=%s", (idem,))
            existing = cur.fetchone()
        if existing:
            return {"task": _clean_row(existing), "idempotent_replay": True,
                    "recipe_id": existing["candidate_recipe_id"],
                    "version": existing["candidate_version"],
                    "variant": variant, "kb_warnings": kb_warnings,
                    "generated_code_execution_enabled":
                        generated_code_execution_enabled()}

    pkg = build_candidate_package(
        recipe_id=recipe_id, version=version, config=config,
        variant=variant, diagnosis=diagnosis, library_root=library_root)
    recipe = {
        "recipe_id": recipe_id, "version": version,
        "name": display_name or f"候选变体 {variant}",
        "lifecycle": "EXPERIMENTAL", "runtime_status": "AVAILABLE",
        "origin": origin,
        "parent_recipe_id": parent_id,
        "parent_version": parent_version,
        "question_types": ["*"],
        "components": [{"type": "evidence_selector",
                        "plugin_id": recipe_id, "version": version}],
        "config": config, "manifest": pkg["manifest"],
        "package_path": pkg["package_path"],
        "package_sha256": pkg["package_sha256"],
        "validator_result": pkg["validator_result"],
        "variant": variant, "kb_warnings": kb_warnings,
        "generated_code_execution_enabled":
            generated_code_execution_enabled(),
    }
    if store is None:
        return {"recipe": recipe, "idempotent_replay": False,
                "recipe_id": recipe_id, "version": version,
                "variant": variant, "kb_warnings": kb_warnings,
                "generated_code_execution_enabled":
                    generated_code_execution_enabled()}
    with store.connect() as c, c.cursor() as cur:
        cur.execute(
            """INSERT INTO recipes (recipe_id, version, name, lifecycle,
                 runtime_status, origin, parent_recipe_id, parent_version,
                 question_types, components, config, manifest, package_path,
                 package_sha256, validator_result)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s::jsonb,
                       %s::jsonb,%s,%s,%s::jsonb)
               ON CONFLICT (recipe_id, version) DO NOTHING""",
            (recipe_id, version, recipe["name"], recipe["lifecycle"],
             recipe["runtime_status"], recipe["origin"],
             parent_id, parent_version,
             json.dumps(["*"]),
             json.dumps(recipe["components"], ensure_ascii=False),
             json.dumps(config),
             json.dumps(pkg["manifest"], ensure_ascii=False),
             pkg["package_path"], pkg["package_sha256"],
             json.dumps(pkg["validator_result"], ensure_ascii=False)))
        cur.execute(
            """INSERT INTO recipe_generation_tasks
                 (idempotency_key, status, source_recipe_id, source_version,
                  candidate_recipe_id, candidate_version, diagnosis, variant,
                  generator_model, prompt_version, validator_result,
                  package_path, package_sha256)
               VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s,%s,%s::jsonb,
                       %s,%s)
               RETURNING *""",
            (idem,
             "validated" if pkg["validator_result"]["valid"] else "rejected",
             parent_id, parent_version, recipe_id, version,
             json.dumps(diagnosis or {}, ensure_ascii=False, default=str),
             json.dumps(variant), generator_model,
             "deterministic_variant_generator_v1",
             json.dumps(pkg["validator_result"], ensure_ascii=False),
             pkg["package_path"], pkg["package_sha256"]))
        task = _clean_row(cur.fetchone())
    return {"task": task, "recipe": recipe, "idempotent_replay": False,
            "recipe_id": recipe_id, "version": version, "variant": variant,
            "kb_warnings": kb_warnings,
            "generated_code_execution_enabled":
                generated_code_execution_enabled()}


def _top_diagnosis_category(diagnosis: dict | None) -> str | None:
    for p in (diagnosis or {}).get("patterns") or []:
        if p.get("algorithm_candidate_plausible"):
            return p.get("category")
    return None


# --------------------------------------------------------------------------
# Replay / Shadow paired comparison (§12.3) over stored traces.
# Only parameters simulable from stored candidates (final_context,
# max_per_doc_final) change the simulated evidence set; other variant
# parameters are reported as not simulable from stored traces rather than
# silently treated as no-ops.  Conclusions stay at tier 3 (behavior
# change) -- automatic overlap metrics are not correctness (§1.2/§12.5).
# --------------------------------------------------------------------------
SIMULABLE_PARAMS = ("final_context", "max_per_doc_final")


def simulate_evidence_selection(candidates: list[dict], config: dict) -> list:
    """Apply final_context + per-doc cap to a stored candidate pool."""
    limit = int(config.get("final_context",
                           PRODUCTION_DEFAULTS["final_context"]))
    cap = int(config.get("max_per_doc_final",
                         PRODUCTION_DEFAULTS["max_per_doc_final"]))
    selected, per_doc = [], {}
    for cand in candidates or []:
        if not isinstance(cand, dict):
            continue
        doc = cand.get("document_id") or cand.get("doc_key_hash") \
            or cand.get("doc_key") or "unknown"
        if per_doc.get(doc, 0) >= cap:
            continue
        per_doc[doc] = per_doc.get(doc, 0) + 1
        selected.append(cand.get("unit_id") or cand.get("id"))
        if len(selected) >= limit:
            break
    return [s for s in selected if s is not None]


def compare_trace_pair(trace: dict, candidate_config: dict,
                       baseline_config: dict | None = None) -> dict:
    """One paired comparison: stored baseline evidence vs candidate
    simulation on the same stored pool."""
    evidence = trace.get("evidence_snapshot") or []
    baseline_ids = [str(e.get("content_unit_id") or e.get("chunk_point_id"))
                    for e in evidence if isinstance(e, dict)
                    and (e.get("content_unit_id") or e.get("chunk_point_id"))]
    layers = _layer_candidates(trace)
    pool = layers.get("rerank") or layers.get("pool") or []
    # Stored layer candidates may lack document ids (doc_key_hash is used
    # in diversify records); fall back to baseline evidence docs by id.
    doc_by_id = {str(e.get("content_unit_id")): e.get("document_id")
                 for e in evidence if isinstance(e, dict)}
    pool = [dict(c, document_id=c.get("document_id")
                 or doc_by_id.get(str(c.get("unit_id") or c.get("id"))))
            if isinstance(c, dict) else c for c in pool]
    if pool:
        candidate_ids = [str(i) for i in
                         simulate_evidence_selection(pool, candidate_config)]
        simulable = True
    else:
        candidate_ids = []
        simulable = False
    base_set, cand_set = set(baseline_ids), set(candidate_ids)
    union = base_set | cand_set
    jaccard = round(len(base_set & cand_set) / len(union), 4) if union else 1.0
    base_docs = {e.get("document_id") for e in evidence
                 if isinstance(e, dict) and e.get("document_id")}
    cand_docs = {doc_by_id.get(i) for i in cand_set if doc_by_id.get(i)}
    return {
        "trace_id": trace.get("trace_id"),
        "simulable": simulable,
        "baseline_evidence_count": len(baseline_ids),
        "candidate_evidence_count": len(candidate_ids),
        "overlap_jaccard": jaccard,
        "added_ids": sorted(cand_set - base_set),
        "removed_ids": sorted(base_set - cand_set),
        "baseline_doc_coverage": len(base_docs),
        "candidate_doc_coverage_known": len(cand_docs),
        "behavior_changed": bool(simulable and base_set != cand_set),
    }


def replay_compare(traces: list[dict], candidate_config: dict,
                   baseline_config: dict | None = None,
                   kind: str = "replay") -> dict:
    """Pure paired report over supplied traces (Replay or Shadow-offline).

    Per-trace direction uses only automatic proxies (evidence count / doc
    coverage); the report labels them as behavior change, tier 3, and
    states the sample size.  Small samples are not statistical proof.
    """
    if kind not in ("replay", "shadow"):
        raise ValueError("kind must be replay or shadow")
    baseline_config = baseline_config or dict(PRODUCTION_DEFAULTS)
    non_simulable = [k for k in candidate_config
                     if k not in SIMULABLE_PARAMS
                     and candidate_config.get(k) != baseline_config.get(k)]
    pairs = [compare_trace_pair(t, candidate_config, baseline_config)
             for t in traces or []]
    simulable = [p for p in pairs if p["simulable"]]
    changed = [p for p in simulable if p["behavior_changed"]]
    proxy_up = sum(1 for p in changed
                   if p["candidate_doc_coverage_known"]
                   > p["baseline_doc_coverage"])
    proxy_down = sum(1 for p in changed
                     if p["candidate_doc_coverage_known"]
                     < p["baseline_doc_coverage"])
    return {
        "kind": kind,
        "mode_note": ("Replay: 历史输入配对比较" if kind == "replay" else
                      "Shadow: 候选运行不展示候选答案（此处为存储 trace "
                      "离线模拟，非真实流量）"),
        "sample_size": len(pairs),
        "simulable_traces": len(simulable),
        "non_simulable_traces": len(pairs) - len(simulable),
        "behavior_changed_traces": len(changed),
        "unchanged_traces": len(simulable) - len(changed),
        "mean_overlap_jaccard": round(
            sum(p["overlap_jaccard"] for p in simulable) / len(simulable), 4)
        if simulable else None,
        "automatic_proxy": {
            "doc_coverage_up": proxy_up, "doc_coverage_down": proxy_down,
            "note": "自动代理指标变化，不等于答案正确率改善"},
        "non_simulable_parameters": non_simulable,
        "non_simulable_note": ("以下参数无法从存储 trace 模拟，需真实重跑"
                               "检索才能比较" if non_simulable else None),
        "conclusion_tier": 3 if changed else 2,
        "conclusion_tier_name": CONCLUSION_TIERS[3 if changed else 2],
        "conclusion": ("观察到行为变化（档3）；无独立证据不得宣称正确性改善"
                       if changed else
                       "未观察到可模拟的行为变化（档2 契约兼容）"),
        "statistical_note": "个人知识库流量小，少量样本无统计说服力；"
                            "区分观察改善与确认改善（§12.3）",
        "pairs": pairs,
    }


def run_replay(store, *, candidate_recipe_id: str,
               candidate_version: str | None = None, limit: int = 100,
               kind: str = "replay") -> dict:
    ensure_evolution_tables(store)
    candidate = get_recipe(store, candidate_recipe_id, candidate_version)
    if not candidate:
        raise LookupError(f"recipe not found: {candidate_recipe_id}")
    baseline = current_baseline(store) or baseline_recipe()
    if candidate["recipe_id"] == baseline.get("recipe_id") and \
            candidate["version"] == baseline.get("version"):
        raise ValueError("基线与自身回放没有意义，请选候选方案回放")
    limit = max(1, min(int(limit), 500))
    with store.connect() as c, c.cursor() as cur:
        cur.execute(
            "SELECT trace_id::text, question, evidence_snapshot, retrieval,"
            " plan FROM query_traces ORDER BY created_at DESC LIMIT %s",
            (limit,))
        traces = [_clean_row(r) for r in cur.fetchall()]
        # Attach stored layer candidates when available (M4-0 snapshots).
        for trace in traces:
            trace["retrieval_layers"] = []
            try:
                cur.execute(
                    "SELECT layer_name, candidates FROM"
                    " retrieval_layer_snapshots ls JOIN retrieval_executions"
                    " re ON re.execution_id=ls.execution_id"
                    " WHERE re.trace_id=%s ORDER BY ls.layer_seq",
                    (trace["trace_id"],))
                trace["retrieval_layers"] = [
                    {"layer_name": r["layer_name"],
                     "candidates": r["candidates"]} for r in cur.fetchall()]
            except Exception as exc:  # noqa: BLE001 - surfaced in report
                trace["retrieval_layers_error"] = f"{type(exc).__name__}: {exc}"
    report = replay_compare(traces, candidate.get("config") or {},
                            baseline.get("config") or {}, kind=kind)
    report["candidate"] = {"recipe_id": candidate["recipe_id"],
                           "version": candidate["version"]}
    report["baseline"] = {"recipe_id": baseline["recipe_id"],
                          "version": baseline["version"]}
    with store.connect() as c, c.cursor() as cur:
        cur.execute(
            """INSERT INTO recipe_evaluations
                 (recipe_id, recipe_version, baseline_recipe_id,
                  baseline_version, kind, conclusion_tier, sample_size,
                  report)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s::jsonb) RETURNING id::text""",
            (candidate["recipe_id"], candidate["version"],
             baseline["recipe_id"], baseline["version"], kind,
             report["conclusion_tier"], report["sample_size"],
             json.dumps(report, ensure_ascii=False, default=str)))
        report["evaluation_id"] = cur.fetchone()["id"]
    return report


# --------------------------------------------------------------------------
# Selector (§7.2 as amended by §12.2/§12.3): multi-dimensional constraints,
# manual first, bounded exploration, rollback pointer.  No weighted score.
# --------------------------------------------------------------------------
def _compatible(recipe: dict, question_type: str) -> bool:
    types = recipe.get("question_types") or ["*"]
    return "*" in types or question_type in types


def select_recipe(recipes: list[dict], *, question_type: str = "general_fact",
                  manual_recipe_id: str | None = None,
                  stats_by_recipe: dict | None = None,
                  executions_by_recipe: dict | None = None,
                  exploration_rate: float = 0.1,
                  request_id: str | None = None) -> dict:
    """Pure selection rules; returns the choice plus the reason trail.

    Hard constraints first (a recipe with a clearly bad factual/evidence
    dimension at n>=5 is excluded from automatic selection -- satisfaction
    cannot offset it, §12.2).  Exploration is deterministic per request_id
    so a given request is reproducible, and only EXPERIMENTAL recipes in
    scope receive canary traffic.
    """
    recipes = [r for r in recipes or []]
    stats_by_recipe = stats_by_recipe or {}
    executions_by_recipe = executions_by_recipe or {}
    by_id = {r["recipe_id"]: r for r in recipes}
    default = next((r for r in recipes if r.get("is_default")), None) \
        or next((r for r in recipes
                 if r.get("lifecycle") == "FROZEN_BASELINE"), None) \
        or by_id.get(BASELINE_RECIPE_ID)

    def result(recipe, mode, reasons, fallback=None):
        return {"recipe_id": recipe["recipe_id"],
                "version": recipe["version"], "mode": mode,
                "question_type": question_type, "reasons": reasons,
                "fallback_recipe_id": fallback,
                "previous_default_recipe_id":
                    default["recipe_id"] if default else None}

    if manual_recipe_id:
        manual = by_id.get(manual_recipe_id)
        if manual and manual.get("lifecycle") == "RETIRED":
            raise ValueError("已退役的旧基线不能再启用试用")
        if manual and manual.get("runtime_status") == "AVAILABLE" \
                and _compatible(manual, question_type):
            return result(manual, "manual", ["manual selection honored"])
        if default:
            return result(default, "fallback_default",
                          [f"manual recipe {manual_recipe_id} unavailable "
                           "or incompatible; fell back to default"],
                          fallback=manual_recipe_id)
        raise LookupError("no available recipe")

    eligible, excluded = [], []
    for r in recipes:
        if r.get("runtime_status") != "AVAILABLE" \
                or r.get("lifecycle") == "RETIRED" \
                or not _compatible(r, question_type):
            excluded.append((r["recipe_id"], "unavailable/incompatible"))
            continue
        st = stats_by_recipe.get(r["recipe_id"]) or {}
        bad = []
        for dim in ("factual", "evidence"):
            d = st.get(dim) or {}
            if (d.get("n_judged") or 0) >= 5 \
                    and (d.get("negative_rate") or 0) > 0.5:
                bad.append(f"{dim}_negative_rate={d['negative_rate']}")
        if bad and not r.get("is_default"):
            excluded.append((r["recipe_id"],
                             "multi-dim constraint: " + ",".join(bad)))
            continue
        eligible.append(r)
    if not eligible:
        if default:
            return result(default, "fallback_default",
                          ["no eligible recipe; default retained"],
                          fallback=None)
        raise LookupError("no available recipe")

    # Bounded exploration (canary): deterministic bucket per request.
    experimental = [r for r in eligible
                    if r.get("lifecycle") == "EXPERIMENTAL"
                    and not r.get("is_default")]
    if experimental and exploration_rate > 0:
        bucket = int(_sha256_text(
            f"{request_id or ''}:{question_type}")[:8], 16) / 0xFFFFFFFF
        if bucket < min(max(exploration_rate, 0.0), 0.5):
            pick = min(experimental,
                       key=lambda r: executions_by_recipe.get(
                           r["recipe_id"], 0))
            return result(pick, "canary_exploration",
                          [f"exploration bucket {bucket:.3f} < rate "
                           f"{exploration_rate}; least-executed experimental"
                           " recipe in scope",
                           f"excluded: {excluded}"],
                          fallback=default["recipe_id"] if default else None)

    # Default pointer wins unless a STABLE recipe has sufficient feedback
    # and is not worse on any judged dimension (lexicographic, no score).
    if default and default in eligible:
        default_stats = stats_by_recipe.get(default["recipe_id"]) or {}
        for r in eligible:
            if r.get("lifecycle") != "STABLE" or r.get("is_default"):
                continue
            st = stats_by_recipe.get(r["recipe_id"]) or {}
            if (st.get("sample_size") or 0) < 10:
                continue
            worse = False
            for dim in ("factual", "evidence"):
                mine = (st.get(dim) or {}).get("negative_rate")
                theirs = (default_stats.get(dim) or {}).get("negative_rate")
                if mine is not None and theirs is not None and mine > theirs:
                    worse = True
            sat_mine = (st.get("satisfaction") or {}).get(
                "mean_ordinal_indicator")
            sat_def = (default_stats.get("satisfaction") or {}).get(
                "mean_ordinal_indicator")
            if not worse and sat_mine is not None and sat_def is not None \
                    and sat_mine > sat_def:
                return result(r, "rule_recommended",
                              ["STABLE, n>=10, no judged dimension worse "
                               "than default, satisfaction indicator higher",
                               f"excluded: {excluded}"],
                              fallback=default["recipe_id"])
        return result(default, "default",
                      ["default pointer retained", f"excluded: {excluded}"])
    pick = eligible[0]
    return result(pick, "rule_recommended",
                  ["default unavailable; first eligible recipe",
                   f"excluded: {excluded}"])


def _applied_question_counts(cur) -> dict:
    """Questions a recipe was actually applied to, per (recipe_id, version).

    Distinct trace ids across execution logs and feedback bindings, so
    one question never counts twice.  Zero means never used.

    Only deep-QA executions (chat/chat_stream) count as "applied to
    a question": quick searches also write execution logs, and
    counting them inflated the number (Azure V1 showed 10 applied
    while only 2 were actual questions, the rest quick searches).
    """
    cur.execute(
        "SELECT recipe_id, recipe_version,"
        " count(DISTINCT trace_key) AS n FROM ("
        "  SELECT recipe_id, recipe_version,"
        "   COALESCE(trace_id::text, request_id, id::text) AS trace_key"
        "   FROM recipe_execution_logs"
        "   WHERE kind IN ('chat', 'chat_stream')"
        "  UNION"
        "  SELECT recipe_id, recipe_version, trace_id::text AS trace_key"
        "   FROM recipe_feedback WHERE recipe_id IS NOT NULL"
        " ) applied GROUP BY recipe_id, recipe_version")
    return {(r["recipe_id"], r["recipe_version"]): int(r["n"] or 0)
            for r in cur.fetchall()}


def current_baseline(store) -> dict | None:
    """The single long-term baseline (lifecycle FROZEN_BASELINE).

    Exactly one recipe carries that lifecycle: promoting a trial moves
    it there and retires the previous baseline (RETIRED, kept for
    history/comparison, never deleted, no longer selectable).  Falls back to the original builtin registration only if
    no frozen row exists yet.
    """
    ensure_evolution_tables(store)
    with store.connect() as c, c.cursor() as cur:
        cur.execute("SELECT * FROM recipes"
                    " WHERE lifecycle='FROZEN_BASELINE'"
                    " ORDER BY updated_at DESC LIMIT 1")
        row = cur.fetchone()
    if row:
        return _clean_row(row)
    return get_recipe(store, BASELINE_RECIPE_ID, BASELINE_VERSION)


def effective_baseline_config(store, retrieval_cfg=None) -> dict:
    """Config new candidates are variants OF.

    Original builtin baseline: effective params are models.yaml
    (no overrides applied).  Promoted baseline: its frozen config.
    Using models.yaml after a promotion would silently revert the
    promoted params in every new candidate.
    """
    base = current_baseline(store)
    if base and not (base.get("recipe_id") == BASELINE_RECIPE_ID
                     and base.get("lifecycle") == "FROZEN_BASELINE"):
        cfg = dict(PRODUCTION_DEFAULTS)
        for k, v in (base.get("config") or {}).items():
            if k in cfg and isinstance(v, (int, float)):
                cfg[k] = int(v)
        return cfg
    cfg = dict(PRODUCTION_DEFAULTS)
    for k, v in (retrieval_cfg or {}).items():
        if k in cfg and isinstance(v, (int, float)):
            cfg[k] = int(v)
    return cfg


def list_recipes(store) -> list[dict]:
    ensure_evolution_tables(store)
    with store.connect() as c, c.cursor() as cur:
        cur.execute("SELECT * FROM recipes ORDER BY is_default DESC,"
                    " created_at ASC")
        rows = [_clean_row(r) for r in cur.fetchall()]
        counts = _applied_question_counts(cur)
        # Surface the persisted AI generation reason (stored in the
        # generation task diagnosis at creation) so candidate cards can
        # show it long after the transient generation result is gone.
        cur.execute(
            "SELECT DISTINCT ON (candidate_recipe_id, candidate_version)"
            " candidate_recipe_id, candidate_version, diagnosis,"
            " generator_model FROM recipe_generation_tasks"
            " ORDER BY candidate_recipe_id, candidate_version,"
            " created_at DESC")
        gen = {(g["candidate_recipe_id"], g["candidate_version"]): g
               for g in cur.fetchall()}
    for r in rows:
        n = counts.get((r["recipe_id"], r["version"]), 0)
        r["applied_question_count"] = n
        r["never_used"] = n == 0
        r["is_baseline"] = r.get("lifecycle") == "FROZEN_BASELINE"
        r["is_trial"] = bool(r.get("is_default")) and not r["is_baseline"]
        g = gen.get((r["recipe_id"], r["version"])) or {}
        diag = g.get("diagnosis") or {}
        if isinstance(diag, dict) and diag.get("reason"):
            r["reason"] = str(diag["reason"])
        if g.get("generator_model"):
            r["generator_model"] = g["generator_model"]
    return rows


def delete_recipe(store, recipe_id: str,
                  version: str | None = None) -> dict:
    """Delete a candidate recipe that was never applied to any question.

    Baseline and the currently-effective recipe can never be deleted;
    a recipe applied to >=1 question is kept so history stays
    attributable.  Raises LookupError / ValueError with Chinese reasons.
    """
    recipe = get_recipe(store, recipe_id, version)
    if not recipe:
        raise LookupError("检索方案不存在")
    if recipe.get("lifecycle") == "FROZEN_BASELINE":
        raise ValueError("当前基线不能删除")
    if recipe.get("is_default"):
        raise ValueError("当前生效的配方不能删除，请先结束试用")
    with store.connect() as c, c.cursor() as cur:
        counts = _applied_question_counts(cur)
        n = counts.get((recipe_id, recipe["version"]), 0)
        if n > 0:
            raise ValueError(
                f"该配方已被应用在 {n} 个问题上，不能删除")
        cur.execute("DELETE FROM recipe_evaluations"
                    " WHERE recipe_id=%s AND recipe_version=%s",
                    (recipe_id, recipe["version"]))
        cur.execute("DELETE FROM recipe_generation_tasks"
                    " WHERE candidate_recipe_id=%s"
                    " AND candidate_version=%s",
                    (recipe_id, recipe["version"]))
        cur.execute("DELETE FROM recipes"
                    " WHERE recipe_id=%s AND version=%s",
                    (recipe_id, recipe["version"]))
        if cur.rowcount != 1:
            raise LookupError("检索方案不存在")
    return {"deleted": True, "recipe_id": recipe_id,
            "version": recipe["version"], "name": recipe.get("name"),
            "applied_question_count": 0}


def get_recipe(store, recipe_id: str,
               version: str | None = None) -> dict | None:
    ensure_evolution_tables(store)
    with store.connect() as c, c.cursor() as cur:
        if version:
            cur.execute("SELECT * FROM recipes WHERE recipe_id=%s"
                        " AND version=%s", (recipe_id, version))
        else:
            cur.execute("SELECT * FROM recipes WHERE recipe_id=%s"
                        " ORDER BY created_at DESC LIMIT 1", (recipe_id,))
        row = cur.fetchone()
    return _clean_row(row) if row else None


def set_recipe_runtime_status(store, recipe_id: str, status: str,
                              version: str | None = None) -> dict:
    if status not in RUNTIME_STATES:
        raise ValueError(f"runtime_status must be one of {RUNTIME_STATES}")
    recipe = get_recipe(store, recipe_id, version)
    if not recipe:
        raise LookupError(f"recipe not found: {recipe_id}")
    if status != "AVAILABLE" and \
            recipe.get("lifecycle") == "FROZEN_BASELINE":
        raise ValueError("当前基线不能停用；先试用并设新基线，旧基线自动退役")
    if status == "AVAILABLE" and recipe.get("lifecycle") == "RETIRED":
        raise ValueError("已退役的旧基线不能再启用")
    with store.connect() as c, c.cursor() as cur:
        cur.execute("UPDATE recipes SET runtime_status=%s, updated_at=now()"
                    " WHERE recipe_id=%s AND version=%s",
                    (status, recipe_id, recipe["version"]))
        # Disabling the default moves the pointer back to the baseline so
        # the stable chain always remains selectable (rollback, §7.2).
        if status != "AVAILABLE" and recipe.get("is_default") \
                and recipe.get("lifecycle") != "FROZEN_BASELINE":
            cur.execute("SELECT recipe_id, version FROM recipes"
                        " WHERE lifecycle='FROZEN_BASELINE' LIMIT 1")
            base = cur.fetchone()
            base_id = base["recipe_id"] if base else BASELINE_RECIPE_ID
            base_ver = base["version"] if base else BASELINE_VERSION
            cur.execute("UPDATE recipes SET is_default=FALSE,"
                        " previous_default_recipe_id=%s, updated_at=now()"
                        " WHERE recipe_id=%s AND version=%s",
                        (base_id, recipe_id, recipe["version"]))
            cur.execute("UPDATE recipes SET is_default=TRUE,"
                        " runtime_status='AVAILABLE', updated_at=now()"
                        " WHERE recipe_id=%s AND version=%s",
                        (base_id, base_ver))
    return get_recipe(store, recipe_id, recipe["version"])


def set_default_recipe(store, recipe_id: str,
                       version: str | None = None) -> dict:
    """Move the default pointer; the old pointer is kept for rollback."""
    recipe = get_recipe(store, recipe_id, version)
    if not recipe:
        raise LookupError(f"recipe not found: {recipe_id}")
    if recipe.get("lifecycle") == "RETIRED":
        raise ValueError("已退役的旧基线不能再启用试用")
    if recipe.get("runtime_status") != "AVAILABLE":
        raise ValueError("cannot make a non-AVAILABLE recipe the default")
    with store.connect() as c, c.cursor() as cur:
        cur.execute("SELECT recipe_id FROM recipes WHERE is_default LIMIT 1")
        prev = cur.fetchone()
        prev_id = prev["recipe_id"] if prev else None
        cur.execute("UPDATE recipes SET is_default=FALSE, updated_at=now()"
                    " WHERE is_default")
        cur.execute("UPDATE recipes SET is_default=TRUE,"
                    " previous_default_recipe_id=%s, updated_at=now()"
                    " WHERE recipe_id=%s AND version=%s",
                    (prev_id, recipe_id, recipe["version"]))
    out = get_recipe(store, recipe_id, recipe["version"])
    out["rolled_back_from"] = prev_id
    return out


def rollback_to_baseline(store) -> dict:
    """End a trial: the default pointer returns to the current baseline.

    This is the ONLY way back; there is no separate rollback concept.
    """
    base = current_baseline(store)
    if not base:
        raise LookupError("基线不存在")
    return set_default_recipe(store, base["recipe_id"], base["version"])


def promote_to_baseline(store, recipe_id: str,
                        version: str | None = None) -> dict:
    """Owner-confirmed: a recipe currently on trial becomes the baseline.

    Only the trial in effect can be promoted (it must have real usage
    behind it).  The previous baseline is RETIRED and kept for
    history/comparison; never deleted, no longer selectable.  The promoted recipe stays
    the default, so retrieval does not change at promotion time.
    """
    recipe = get_recipe(store, recipe_id, version)
    if not recipe:
        raise LookupError("检索方案不存在")
    if recipe.get("lifecycle") == "FROZEN_BASELINE":
        raise ValueError("该方案已经是基线")
    if not recipe.get("is_default"):
        raise ValueError("只能把正在试用的方案设为基线，请先启用试用")
    # Promotion gate (owner rule): rated n>=10, mean above baseline,
    # factual-error rate not above baseline.  No bypass via API.
    stats = feedback_stats_by_recipe(store).get("recipes") or []
    mine = next((s for s in stats
                 if s.get("recipe_id") == recipe_id
                 and s.get("recipe_version") == recipe["version"]), {})
    base = next((s for s in stats if s.get("is_baseline")), {})
    reasons = []
    n = int(mine.get("effective_n") or 0)
    if n < 10:
        reasons.append(f"评分样本 n={n}，需 n≥10")
    my_avg, base_avg = mine.get("avg_satisfaction"), base.get("avg_satisfaction")
    if my_avg is None or base_avg is None or not float(my_avg) > float(base_avg):
        reasons.append("均分未高于基线")
    my_fn, base_fn = int(mine.get("factual_n") or 0), int(base.get("factual_n") or 0)
    my_rate = (int(mine.get("factual_errors") or 0) / my_fn) if my_fn else None
    base_rate = (int(base.get("factual_errors") or 0) / base_fn) if base_fn else None
    if my_rate is None or base_rate is None or my_rate > base_rate:
        reasons.append("事实错误率高于基线或样本不足")
    if reasons:
        raise ValueError("尚不能设为基线：" + "；".join(reasons))
    with store.connect() as c, c.cursor() as cur:
        cur.execute("SELECT recipe_id, version, name FROM recipes"
                    " WHERE lifecycle='FROZEN_BASELINE' LIMIT 1")
        old = cur.fetchone()
        cur.execute("UPDATE recipes SET lifecycle='RETIRED',"
                    " updated_at=now()"
                    " WHERE lifecycle='FROZEN_BASELINE'")
        cur.execute("UPDATE recipes SET lifecycle='FROZEN_BASELINE',"
                    " updated_at=now()"
                    " WHERE recipe_id=%s AND version=%s",
                    (recipe_id, recipe["version"]))
        if cur.rowcount != 1:
            raise LookupError("检索方案不存在")
    out = get_recipe(store, recipe_id, recipe["version"])
    out["is_baseline"] = True
    out["is_trial"] = False
    out["previous_baseline"] = (
        {"recipe_id": old["recipe_id"], "version": old["version"],
         "name": old["name"]} if old else None)
    out["message"] = ("已设为基线：后续问答长期使用该方案；"
                      "原基线已退役保留历史，不再可选。")
    return out


def select_recipe_db(store, *, question_type: str = "general_fact",
                     manual_recipe_id: str | None = None,
                     exploration_rate: float = 0.1,
                     request_id: str | None = None,
                     set_as_default: bool = False) -> dict:
    recipes = list_recipes(store)
    stats = {r["recipe_id"]: get_feedback_stats(store, r["recipe_id"])
             for r in recipes}
    with store.connect() as c, c.cursor() as cur:
        cur.execute("SELECT recipe_id, count(*) AS n"
                    " FROM recipe_execution_logs GROUP BY recipe_id")
        executions = {r["recipe_id"]: r["n"] for r in cur.fetchall()}
    choice = select_recipe(
        recipes, question_type=question_type,
        manual_recipe_id=manual_recipe_id, stats_by_recipe=stats,
        executions_by_recipe=executions,
        exploration_rate=exploration_rate, request_id=request_id)
    if set_as_default:
        moved = set_default_recipe(store, choice["recipe_id"],
                                   choice["version"])
        choice["default_pointer_moved"] = True
        choice["rolled_back_from"] = moved.get("rolled_back_from")
    return choice


def list_evaluations(store, recipe_id: str, limit: int = 50) -> list[dict]:
    ensure_evolution_tables(store)
    with store.connect() as c, c.cursor() as cur:
        cur.execute("SELECT * FROM recipe_evaluations WHERE recipe_id=%s"
                    " ORDER BY created_at DESC LIMIT %s",
                    (recipe_id, max(1, min(int(limit), 200))))
        return [_clean_row(r) for r in cur.fetchall()]


# --------------------------------------------------------------------------
# Lightweight runtime (§7.1): reviewed builtin plugins in a subprocess.
# Crash/timeout isolation + schema validation + minimal env.  NOT a
# security sandbox; generated code is refused unless §12.1 gates open.
# --------------------------------------------------------------------------
BUILTIN_PLUGINS = {
    "builtin-evidence-diversifier": {
        "type": "evidence_selector", "reviewed": True,
        "description": "按文档上限多样化证据选择（内置审查插件）"},
    "builtin-health-echo": {
        "type": "custom", "reviewed": True,
        "description": "健康检查回声插件"},
}

_RUNNER_SOURCE = r"""
import json, sys

def diversify(request, context):
    config = (context or {}).get("config") or {}
    cap = int(config.get("max_per_doc_final", 4))
    limit = int(config.get("final_context", 10))
    selected, per_doc = [], {}
    for cand in (request or {}).get("candidates") or []:
        doc = cand.get("document_id") or "unknown"
        if per_doc.get(doc, 0) >= cap:
            continue
        per_doc[doc] = per_doc.get(doc, 0) + 1
        selected.append(cand)
        if len(selected) >= limit:
            break
    return {"status": "ok",
            "data": {"selected_ids": [c.get("id") for c in selected]},
            "metadata": {}, "warnings": [], "error": None}

def echo(request, context):
    return {"status": "ok", "data": {"echo": (request or {}).get("ping")},
            "metadata": {}, "warnings": [], "error": None}

PLUGINS = {"builtin-evidence-diversifier": diversify,
           "builtin-health-echo": echo}

def main():
    payload = json.loads(sys.stdin.read() or "{}")
    fn = PLUGINS.get(payload.get("plugin_id"))
    if fn is None:
        print(json.dumps({"status": "error", "data": None, "metadata": {},
                          "warnings": [],
                          "error": {"code": "UNKNOWN_PLUGIN"}}))
        return
    print(json.dumps(fn(payload.get("request") or {},
                        payload.get("context") or {}), ensure_ascii=False))

if __name__ == "__main__":
    main()
"""


def _validate_plugin_output(obj) -> list[str]:
    errors = []
    if not isinstance(obj, dict):
        return ["output_not_object"]
    if obj.get("status") not in ("ok", "error"):
        errors.append("status_must_be_ok_or_error")
    for field in ("data", "metadata", "warnings", "error"):
        if field not in obj:
            errors.append(f"missing_field: {field}")
    if not isinstance(obj.get("warnings", []), list):
        errors.append("warnings_must_be_list")
    return errors


def run_builtin_plugin(plugin_id: str, request: dict | None = None,
                       context: dict | None = None,
                       timeout_s: float = 10.0) -> dict:
    """Execute a reviewed builtin plugin in a subprocess (JSON IPC).

    Environment is rebuilt from scratch (no inherited secrets), output is
    size-capped and schema-validated, timeout kills the child.
    """
    if plugin_id not in BUILTIN_PLUGINS:
        return {"status": "error", "data": None, "metadata": {},
                "warnings": [],
                "error": {"code": "UNKNOWN_OR_UNREVIEWED_PLUGIN",
                          "message": f"{plugin_id} is not a reviewed "
                                     "builtin plugin"}}
    payload = json.dumps({"plugin_id": plugin_id, "request": request or {},
                          "context": context or {}}, ensure_ascii=False)
    if len(payload.encode("utf-8")) > 10 * 1024 * 1024:
        return {"status": "error", "data": None, "metadata": {},
                "warnings": [], "error": {"code": "INPUT_TOO_LARGE"}}
    env = {"PATH": os.getenv("PATH", ""), "PYTHONIOENCODING": "utf-8",
           "PYTHONDONTWRITEBYTECODE": "1"}
    if os.name == "nt" and os.getenv("SystemRoot"):
        env["SystemRoot"] = os.environ["SystemRoot"]
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _RUNNER_SOURCE], input=payload,
            capture_output=True, text=True, encoding="utf-8",
            timeout=max(0.1, min(float(timeout_s), 120.0)), env=env)
    except subprocess.TimeoutExpired:
        return {"status": "error", "data": None, "metadata": {},
                "warnings": [], "error": {"code": "PLUGIN_TIMEOUT"}}
    if len(proc.stdout or "") > 10 * 1024 * 1024:
        return {"status": "error", "data": None, "metadata": {},
                "warnings": [], "error": {"code": "OUTPUT_TOO_LARGE"}}
    if proc.returncode != 0:
        return {"status": "error", "data": None, "metadata": {},
                "warnings": [],
                "error": {"code": "PLUGIN_CRASH",
                          "message": (proc.stderr or "")[-500:]}}
    try:
        out = json.loads(proc.stdout)
    except (ValueError, TypeError):
        return {"status": "error", "data": None, "metadata": {},
                "warnings": [], "error": {"code": "OUTPUT_INVALID_JSON"}}
    errors = _validate_plugin_output(out)
    if errors:
        return {"status": "error", "data": None, "metadata": {},
                "warnings": [],
                "error": {"code": "OUTPUT_SCHEMA_INVALID",
                          "message": "; ".join(errors)}}
    out.setdefault("metadata", {})["runtime"] = {
        "isolation": "subprocess_crash_isolation_not_sandbox",
        "plugin_id": plugin_id}
    return out


def execute_plugin(plugin_id: str, request: dict | None = None,
                   context: dict | None = None, *,
                   origin: str = "builtin",
                   timeout_s: float = 10.0) -> dict:
    """Gate in front of the runtime (§12.1).

    Generated code: refused unless BOTH the execution switch and the
    isolation-verified flag are set -- and even then this build has no
    verified OS boundary, so it still refuses with the reason recorded.
    """
    if origin == "generated" or plugin_id not in BUILTIN_PLUGINS:
        if not generated_code_execution_enabled():
            code = "GENERATED_CODE_EXECUTION_DISABLED"
            message = ("生成代码执行默认关闭：轻量子进程不是安全隔离"
                       "（§12.1），候选以配置变体形式验证")
        elif not isolation_verified():
            code = "ISOLATION_NOT_VERIFIED"
            message = "隔离边界未经实测验证，拒绝执行生成代码（§12.1）"
        else:
            code = "ISOLATION_NOT_IMPLEMENTED"
            message = ("本构建未实现经验证的 OS 隔离边界；开关已开但仍拒绝"
                       "执行，避免拿生产环境做安全实验")
        return {"status": "error", "data": None, "metadata": {},
                "warnings": [], "error": {"code": code, "message": message}}
    return run_builtin_plugin(plugin_id, request, context,
                              timeout_s=timeout_s)


def evolution_status(store) -> dict:
    ensure_evolution_tables(store)
    recipes = list_recipes(store)
    with store.connect() as c, c.cursor() as cur:
        counts = {}
        for table in ("recipe_feedback", "recipe_execution_logs",
                      "recipe_generation_tasks", "recipe_evaluations",
                      "evolution_knowledge"):
            cur.execute(f"SELECT count(*) AS n FROM {table}")
            counts[table] = cur.fetchone()["n"]
    default = next((r for r in recipes if r.get("is_default")), None)
    baseline = next((r for r in recipes if r.get("is_baseline")), None)
    return {
        "plugin_api_version": PLUGIN_API_VERSION,
        "recipes": len(recipes),
        "active_recipe_id": default["recipe_id"] if default else None,
        "trial_active": bool(default and default.get("is_trial")),
        "default_recipe": ({"recipe_id": default["recipe_id"],
                            "version": default["version"],
                            "name": default.get("name"),
                            "lifecycle": default["lifecycle"],
                            "is_baseline": bool(default.get("is_baseline")),
                            "is_trial": bool(default.get("is_trial")),
                            "applied_question_count":
                                default.get("applied_question_count", 0)}
                           if default else None),
        "baseline_recipe": ({"recipe_id": baseline["recipe_id"],
                             "version": baseline["version"],
                             "name": baseline.get("name"),
                             "lifecycle": baseline["lifecycle"]}
                            if baseline else None),
        "counts": counts,
        "generated_code_execution_enabled":
            generated_code_execution_enabled(),
        "isolation_verified": isolation_verified(),
        "isolation_statement": (
            "轻量子进程仅提供崩溃/超时隔离与输出校验，不是操作系统级"
            "安全沙箱（§12.1）；生成代码默认不执行，候选以配置/流程"
            "变体与审查内置组件组合验证。"),
        "builtin_plugins": sorted(BUILTIN_PLUGINS),
        "conclusion_tiers": CONCLUSION_TIERS,
    }


def feedback_stats_by_recipe(store) -> dict:
    """History analysis: one caliber, real dates, no zero-fill for unrated.

    answers = chat_messages total; rated = feedback rows bound to a chat;
    effective_n = rated with satisfaction; averages use effective_n only.
    """
    ensure_evolution_tables(store)
    dec_case = ("CASE WHEN left(cm.answer,200) LIKE '%%【决策：充分回答】%%'"
                " THEN '充分回答' WHEN left(cm.answer,200) LIKE '%%【决策：部分回答】%%'"
                " THEN '部分回答' WHEN left(cm.answer,200) LIKE '%%【决策：不足拒答】%%'"
                " THEN '不足拒答' WHEN left(cm.answer,200) LIKE '%%【决策：无本地模型】%%'"
                " THEN '无本地模型' ELSE '未声明' END")
    with store.connect() as c, c.cursor() as cur:
        cur.execute(
            "SELECT (SELECT count(*) FROM chat_messages) AS answers,"
            " count(DISTINCT rf.chat_id) FILTER (WHERE rf.chat_id IS NOT NULL) AS rated,"
            " count(*) FILTER (WHERE rf.satisfaction IS NOT NULL) AS effective_n,"
            " count(rf.factual) AS factual_n,"
            " count(rf.evidence) AS evidence_n,"
            " avg(rf.satisfaction) AS avg_satisfaction FROM recipe_feedback rf")
        t = _clean_row(cur.fetchone())
        answers = int(t.get("answers") or 0); rated = int(t.get("rated") or 0)
        eff = int(t.get("effective_n") or 0)
        totals = {"answers": answers, "rated": rated,
                  "unrated": max(answers - rated, 0), "effective_n": eff,
                  "factual_n": int(t.get("factual_n") or 0),
                  "evidence_n": int(t.get("evidence_n") or 0),
                  "coverage_pct": round(rated / answers * 100, 1) if answers else None,
                  "avg_satisfaction": (float(t["avg_satisfaction"])
                                       if t.get("avg_satisfaction") is not None else None)}
        cur.execute(
            "SELECT satisfaction, count(*) AS n FROM recipe_feedback"
            " WHERE satisfaction IS NOT NULL GROUP BY satisfaction")
        dist = {int(r["satisfaction"]): int(r["n"]) for r in cur.fetchall()}
        distribution = [{"stars": v, "n": dist.get(v, 0),
                         "pct": round(dist.get(v, 0) / eff * 100, 1) if eff else None}
                        for v in (5, 4, 3, 2, 1)]
        cur.execute(
            "SELECT recipe_id, recipe_version, question_type, count(*) AS n,"
            " avg(satisfaction) AS avg_satisfaction,"
            " count(*) FILTER (WHERE satisfaction=5) AS s5,"
            " count(*) FILTER (WHERE satisfaction=4) AS s4,"
            " count(*) FILTER (WHERE satisfaction=3) AS s3,"
            " count(*) FILTER (WHERE satisfaction=2) AS s2,"
            " count(*) FILTER (WHERE satisfaction=1) AS s1,"
            " max(created_at) AS last_rated_at FROM recipe_feedback"
            " GROUP BY recipe_id, recipe_version, question_type"
            " ORDER BY n DESC, last_rated_at DESC")
        groups = [_clean_row(r) for r in cur.fetchall()]
        # Every recipe appears (even with zero ratings) so a trial can be
        # compared with the baseline before any score exists; unknown
        # pre-evolution feedback keeps its own NULL row.
        cur.execute(
            "SELECT r.recipe_id, r.version AS recipe_version, r.name,"
            " r.lifecycle, r.is_default,"
            " count(rf.id) AS n, count(rf.satisfaction) AS effective_n,"
            " avg(rf.satisfaction) AS avg_satisfaction,"
            " count(rf.factual) AS factual_n,"
            " count(*) FILTER (WHERE rf.factual='has_errors') AS factual_errors,"
            " count(rf.evidence) AS evidence_n,"
            " count(*) FILTER (WHERE rf.evidence='unsupported') AS evidence_unsupported"
            " FROM recipes r LEFT JOIN recipe_feedback rf"
            "   ON rf.recipe_id=r.recipe_id AND rf.recipe_version=r.version"
            " GROUP BY r.recipe_id, r.version, r.name, r.lifecycle, r.is_default"
            " ORDER BY r.is_default DESC, r.created_at ASC")
        recipes = [_clean_row(r) for r in cur.fetchall()]
        cur.execute(
            "SELECT NULL AS recipe_id, NULL AS recipe_version,"
            " '未知（进化前）' AS name, NULL AS lifecycle, FALSE AS is_default,"
            " count(*) AS n, count(satisfaction) AS effective_n,"
            " avg(satisfaction) AS avg_satisfaction, count(factual) AS factual_n,"
            " count(*) FILTER (WHERE factual='has_errors') AS factual_errors,"
            " count(evidence) AS evidence_n,"
            " count(*) FILTER (WHERE evidence='unsupported') AS evidence_unsupported"
            " FROM recipe_feedback WHERE recipe_id IS NULL")
        unknown = _clean_row(cur.fetchone())
        if int(unknown.get("n") or 0) > 0:
            recipes.append(unknown)
        applied = _applied_question_counts(cur)
        for r in recipes:
            r["low_sample"] = int(r.get("effective_n") or 0) < 10
            r["is_baseline"] = r.get("lifecycle") == "FROZEN_BASELINE"
            r["is_trial"] = bool(r.get("is_default")) and not r["is_baseline"]
            r["applied_question_count"] = applied.get(
                (r.get("recipe_id"), r.get("recipe_version")), 0)
        cur.execute(
            "WITH days AS (SELECT generate_series("
            " (now() AT TIME ZONE 'Asia/Shanghai')::date - 13,"
            " (now() AT TIME ZONE 'Asia/Shanghai')::date, interval '1 day')::date AS day)"
            " SELECT d.day,"
            " (SELECT count(*) FROM chat_messages cm WHERE"
            "  (cm.created_at AT TIME ZONE 'Asia/Shanghai')::date = d.day) AS answers,"
            " (SELECT count(*) FROM recipe_feedback rf WHERE"
            "  (rf.created_at AT TIME ZONE 'Asia/Shanghai')::date = d.day) AS rated,"
            " (SELECT avg(satisfaction) FROM recipe_feedback rf WHERE"
            "  (rf.created_at AT TIME ZONE 'Asia/Shanghai')::date = d.day) AS avg_satisfaction"
            " FROM days d ORDER BY d.day")
        trend14 = [_clean_row(r) for r in cur.fetchall()]
        cur.execute("SELECT factual, evidence FROM recipe_feedback")
        dims = {"factual": {}, "evidence": {}}
        for r in cur.fetchall():
            for k in dims:
                if r.get(k):
                    dims[k][r[k]] = dims[k].get(r[k], 0) + 1
        cur.execute(f"SELECT {dec_case} AS decision, count(*) AS n"
                    " FROM chat_messages cm GROUP BY decision")
        dec = {r["decision"]: int(r["n"]) for r in cur.fetchall()}
        _dec_keys = ["充分回答", "部分回答", "不足拒答", "未声明"]
        if dec.get("无本地模型"):
            _dec_keys.insert(3, "无本地模型")
        decisions = [{"decision": k, "n": dec.get(k, 0),
                      "pct": round(dec.get(k, 0) / answers * 100, 1) if answers else None}
                     for k in _dec_keys]
        cur.execute(
            "SELECT COALESCE(NULLIF(btrim(model), ''), '未记录') AS model,"
            " count(*) AS n FROM chat_messages GROUP BY 1 ORDER BY n DESC, model")
        model_list = [{"model": r["model"], "n": int(r["n"]),
                       "pct": round(int(r["n"]) / answers * 100, 1) if answers else None}
                      for r in cur.fetchall()]
        baseline = next((r for r in recipes if r.get("is_baseline")), None)
        active = next((r for r in recipes if r.get("is_default")), None)
        return {"groups": groups, "trend": trend14, "trend14": trend14,
                "totals": totals, "dims": dims,
                "decisions": {d["decision"]: d["n"] for d in decisions},
                "decision_list": decisions, "distribution": distribution,
                "recipes": recipes, "baseline": baseline,
                "active_recipe": active,
                "trial_active": bool(active and active.get("is_trial")),
                "model_list": model_list,
                "caliber": "answers=历史回答总量; rated=已绑定评价; "
                           "effective_n=有星级评价; 平均分仅用 effective_n; "
                           "事实/证据维度可选, factual_n/evidence_n 可小于 "
                           "effective_n; 已应用问题数只计深度问答不含快速检索; "
                           "未评价不计零分; n<10 不排名"}
