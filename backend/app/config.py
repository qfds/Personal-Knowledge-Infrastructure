"""Configuration loader for models.yaml and config/project.yaml.

Handles scalar coercion, source root resolution, Windows volume serial checks,
and runtime directory paths.
"""
from __future__ import annotations
import ctypes
import os
import sys
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:
    yaml = None

KNOWBASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(KNOWBASE_DIR / "scripts"))

CONFIG_PATH = KNOWBASE_DIR / "backend" / "config" / "models.yaml"
PROJECT_CONFIG_PATH = KNOWBASE_DIR / "config" / "project.yaml"


def _load_yaml_file(p: Path) -> dict:
    if not p.exists():
        return {}
    text = p.read_text(encoding="utf-8")
    if yaml is not None:
        return yaml.safe_load(text) or {}
    from mini_yaml import loads
    return loads(text) or {}


def load_config(path: str | os.PathLike | None = None) -> dict:
    p = Path(path) if path else CONFIG_PATH
    data = _load_yaml_file(p)
    return _coerce_config(data)


def load_project_config(path: str | os.PathLike | None = None) -> dict:
    p = Path(path) if path else PROJECT_CONFIG_PATH
    return _load_yaml_file(p)


def get_runtime_dirs() -> dict[str, Path]:
    proj = load_project_config()
    rt = proj.get("runtime", {}) if isinstance(proj, dict) else {}
    data_dir = KNOWBASE_DIR / rt.get("data_dir", "data")
    parsed_dir = KNOWBASE_DIR / rt.get("parsed_dir", "data/parsed")
    dirs = {
        "data": data_dir,
        "parsed": parsed_dir,
        "json": parsed_dir / "json",
        "markdown": parsed_dir / "markdown",
        "tables": parsed_dir / "tables",
        "ocr": parsed_dir / "ocr",
        "reports": KNOWBASE_DIR / rt.get("report_dir", "reports"),
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def get_volume_serial(path: str | Path) -> str | None:
    """Return Windows volume serial hex string (e.g. 'A1B2-C3D4') when available."""
    try:
        p = Path(path)
        anchor = p.anchor
        if not anchor or os.name != "nt":
            return None
        vol_name = ctypes.create_unicode_buffer(261)
        fs_name = ctypes.create_unicode_buffer(261)
        serial = ctypes.c_uint32()
        max_comp = ctypes.c_uint32()
        flags = ctypes.c_uint32()
        ok = ctypes.windll.kernel32.GetVolumeInformationW(
            ctypes.c_wchar_p(anchor),
            vol_name, 261,
            ctypes.byref(serial),
            ctypes.byref(max_comp),
            ctypes.byref(flags),
            fs_name, 261,
        )
        if ok:
            v = serial.value
            return f"{(v >> 16) & 0xFFFF:04X}-{v & 0xFFFF:04X}"
    except Exception:
        pass
    return None


def get_source_roots() -> list[dict[str, Any]]:
    """Load configured source_roots from project.yaml with live availability checks."""
    proj = load_project_config()
    raw_roots = proj.get("source_roots", []) if isinstance(proj, dict) else []
    if not raw_roots:
        raw_roots = [{
            "name": "LOCAL_D",
            "path": os.getenv("KNOWBASE_ARCHIVE", "D:\\KnowBaseArchive"),
            "type": "local_ssd",
            "description": "默认归档目录",
        }]
    out: list[dict[str, Any]] = []
    for item in raw_roots:
        if not isinstance(item, dict) or not item.get("path"):
            continue
        p = Path(item["path"])
        available = p.exists() and p.is_dir()
        serial = get_volume_serial(p) if available else None
        expected_serial = item.get("volume_serial")
        serial_ok = True if not expected_serial or not serial else (expected_serial == serial)
        out.append({
            "name": str(item.get("name", "LOCAL_D")),
            "path": str(p),
            "type": str(item.get("type", "local_ssd")),
            "description": str(item.get("description", "")),
            "available": bool(available and serial_ok),
            "exists": available,
            "volume_serial": serial,
            "serial_ok": serial_ok,
        })
    return out


def get_primary_root() -> dict[str, Any]:
    roots = get_source_roots()
    return roots[0] if roots else {
        "name": "LOCAL_D",
        "path": "D:\\KnowBaseArchive",
        "type": "local_ssd",
        "available": False,
        "exists": False,
        "volume_serial": None,
        "serial_ok": True,
    }


def get_supported_extensions() -> dict[str, list[str]]:
    proj = load_project_config()
    exts = proj.get("supported_extensions") if isinstance(proj, dict) else None
    if isinstance(exts, dict) and exts:
        return {k: [e.lower() for e in v] for k, v in exts.items()}
    return {
        "pdf": [".pdf"],
        "word": [".doc", ".docx", ".dot", ".dotx"],
        "excel": [".xls", ".xlsx", ".xlsm", ".xlsb"],
        "ppt": [".ppt", ".pptx", ".pptm"],
        "email": [".eml", ".msg"],
        "image": [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif"],
        "text": [".txt", ".md", ".html", ".htm", ".csv", ".json", ".xml", ".log"],
    }


def _num(value, default, cast):
    try:
        return cast(value)
    except (TypeError, ValueError):
        return default


def _coerce_config(cfg: dict) -> dict:
    """Normalize known scalar fields to their real types, wherever they live."""
    llm = cfg.get("llm")
    if isinstance(llm, dict):
        llm["timeout_seconds"] = _num(llm.get("timeout_seconds", 120), 120, int)
        llm["temperature"] = _num(llm.get("temperature", 0.2), 0.2, float)
        llm["max_tokens"] = _num(llm.get("max_tokens", 2048), 2048, int)
    for section, default in (
        ("embedding", {"dimension": 1024, "batch_size": 8}),
        ("retrieval", {
            "dense_top_k": 50,
            "bm25_top_k": 100,
            "rerank_top_n": 60,
            "final_context": 10,
            "rrf_k": 60,
            "max_per_doc_final": 4,
            "pool_per_doc": 20,
        }),
    ):
        part = cfg.get(section)
        if isinstance(part, dict):
            for k, dv in default.items():
                if k in part:
                    part[k] = _num(part[k], dv, int)
    sec = cfg.setdefault("security", {})
    if isinstance(sec, dict):
        levels = sec.get("cloud_allowed_levels")
        if not isinstance(levels, list):
            sec["cloud_allowed_levels"] = ["L1", "L2"]
        sec["redact_pii"] = bool(sec.get("redact_pii", False))
    return cfg


def get_security_config(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    sec = cfg.get("security", {})
    return {
        "cloud_allowed_levels": list(sec.get("cloud_allowed_levels", ["L1", "L2"])),
        "redact_pii": bool(sec.get("redact_pii", False)),
    }


def get_llm_config(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    llm = cfg.get("llm", {})
    active = llm.get("active", "mock")
    provider = llm.get("providers", {}).get(active, {})
    return {
        "key": active,
        "name": provider.get("name", active),
        "base_url": str(provider.get("base_url", "") or ""),
        "api_key": str(provider.get("api_key", "") or ""),
        "model": str(provider.get("model", active) or active),
        "timeout": _num(llm.get("timeout_seconds", 120), 120, int),
        "temperature": _num(llm.get("temperature", 0.2), 0.2, float),
        "max_tokens": _num(llm.get("max_tokens", 2048), 2048, int),
        "providers": llm.get("providers", {}),
    }
