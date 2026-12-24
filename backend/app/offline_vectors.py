"""Offline vector import adapter (2026-12-24).

The offline tool (kb_embed_offline.py) emits vectors.jsonl keyed by
text_sha256 = sha256(chunk_text utf-8), the same key ingest uses for the
embedding cache. Importing therefore means filling embedding_cache:
ingest then reuses imported vectors on cache hit and auto-computes only
the misses, so no document is lost when offline coverage is partial.

Validation is explicit, never silent: bad lines are counted with sample
reasons; a MOCK manifest or a model/dimension mismatch refuses the whole
import before anything is written.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
BATCH = 500


def validate_record(rec, dimension: int):
    """Return (text_sha256, vector) or raise ValueError with reason."""
    if not isinstance(rec, dict):
        raise ValueError("record is not an object")
    h = rec.get("text_sha256")
    if not isinstance(h, str) or not _HEX64.match(h):
        raise ValueError("text_sha256 missing/not hex64")
    v = rec.get("vector")
    if not isinstance(v, list) or len(v) != dimension:
        raise ValueError(f"vector dimension != {dimension}")
    out = []
    for x in v:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError("vector element not numeric")
        fx = float(x)
        if not math.isfinite(fx):
            raise ValueError("vector element not finite")
        out.append(fx)
    norm = math.sqrt(sum(x * x for x in out))
    if abs(norm - 1.0) > 0.01:
        raise ValueError(f"vector norm {norm:.4f} != 1 (not normalized)")
    text = rec.get("text")
    if isinstance(text, str) and text:
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != h:
            raise ValueError("text does not match text_sha256")
    return h, out


def check_manifest(manifest: dict | None, model_name: str, dimension: int):
    if not manifest:
        return
    model = str(manifest.get("model") or "")
    if "MOCK" in model.upper():
        raise ValueError("manifest is MOCK-TEST-ONLY; refusing import")
    if model and model != model_name:
        raise ValueError(f"manifest model {model!r} != active {model_name!r}")
    dim = manifest.get("dimension")
    if dim is not None and int(dim) != dimension:
        raise ValueError(f"manifest dimension {dim} != {dimension}")
    if manifest.get("normalize_embeddings") is False:
        raise ValueError("manifest normalize_embeddings=false; refusing")


def import_vectors(store, vectors_path, *, model_name: str, dimension: int,
                   manifest: dict | None = None) -> dict:
    """Stream vectors.jsonl into embedding_cache. Idempotent."""
    check_manifest(manifest, model_name, dimension)
    path = Path(vectors_path)
    if not path.is_file():
        raise FileNotFoundError(f"vectors file not found: {path}")
    config_version = f"dim{dimension}-norm1"
    stats = {"lines": 0, "valid": 0, "invalid": 0, "duplicate_in_file": 0,
             "already_cached": 0, "imported": 0, "errors": []}
    seen: dict[str, list] = {}
    pending: list[tuple[str, list]] = []

    def flush():
        if not pending:
            return
        existing = store.embedding_cache_get(
            {h for h, _ in pending}, model_name, config_version)
        fresh = [(h, v) for h, v in pending if h not in existing]
        stats["already_cached"] += len(pending) - len(fresh)
        if fresh:
            store.embedding_cache_put(fresh, model_name, config_version)
            stats["imported"] += len(fresh)
        pending.clear()

    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            stats["lines"] += 1
            try:
                h, v = validate_record(json.loads(line), dimension)
            except Exception as exc:  # noqa: BLE001 - counted, surfaced
                stats["invalid"] += 1
                if len(stats["errors"]) < 20:
                    stats["errors"].append(f"line {lineno}: {exc}")
                continue
            stats["valid"] += 1
            if h in seen:
                stats["duplicate_in_file"] += 1
                if seen[h] != v and len(stats["errors"]) < 20:
                    stats["errors"].append(
                        f"line {lineno}: duplicate text_sha256 with "
                        "different vector; first kept")
                continue
            seen[h] = v
            pending.append((h, v))
            if len(pending) >= BATCH:
                flush()
    flush()
    stats["unique_texts"] = len(seen)
    stats["model_version"] = model_name
    stats["config_version"] = config_version
    stats["reuse"] = ("ingest reuses by text_sha256 cache hit; "
                      "misses auto-computed")
    return stats


def cache_stats(store, model_name: str, dimension: int) -> dict:
    config_version = f"dim{dimension}-norm1"
    with store.connect() as c, c.cursor() as cur:
        cur.execute(
            "SELECT count(*) AS n FROM embedding_cache "
            "WHERE model_version=%s AND config_version=%s",
            (model_name, config_version))
        n = int(cur.fetchone()["n"])
    return {"cached_vectors": n, "model_version": model_name,
            "config_version": config_version}
