"""OCR parser (RapidOCR / rapidocr-onnxruntime), lazy-loaded.

Honesty rules:
* Engine missing/disabled/broken -> explicit ``needs_ocr`` metadata with
  the reason recorded; never silently returns empty text as if parsed.
* Recognized text carries per-line confidence, line count and a
  low-confidence flag so downstream consumers can see OCR quality.
* No network access and no model download is attempted here: if the
  package (with its bundled models) is not installed, OCR is reported
  unavailable.  Install via backend/requirements.txt
  (rapidocr-onnxruntime) in the normal deployment step.
* KNOWBASE_OCR_ENABLED=0 disables OCR explicitly (still needs_ocr).
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

from ..canonical import ContentUnit, ParsedDocument

log = logging.getLogger("knowbase.ocr")

LOW_CONFIDENCE_THRESHOLD = 0.6
PARSER_NAME = "rapidocr"
PARSER_VERSION = "1.0"

_engine = None
_engine_error: str | None = None
_engine_lock = threading.Lock()
_engine_tried = False


def ocr_enabled() -> bool:
    return os.getenv("KNOWBASE_OCR_ENABLED", "1").strip().lower() not in (
        "0", "false", "no", "off")


def _load_engine():
    """Lazy singleton.  One attempt per process; failure is cached and
    reported, not retried in a loop (and never triggers a download)."""
    global _engine, _engine_error, _engine_tried
    with _engine_lock:
        if _engine_tried:
            return _engine, _engine_error
        _engine_tried = True
        if not ocr_enabled():
            _engine_error = "ocr_disabled_by_env_KNOWBASE_OCR_ENABLED"
            return None, _engine_error
        try:
            from rapidocr_onnxruntime import RapidOCR
        except Exception as exc:  # noqa: BLE001 - reported, not silent
            _engine_error = (f"rapidocr_onnxruntime_unavailable: "
                             f"{type(exc).__name__}: {exc}")
            log.warning("OCR engine unavailable: %s", _engine_error)
            return None, _engine_error
        try:
            _engine = RapidOCR()
        except Exception as exc:  # noqa: BLE001
            _engine_error = f"rapidocr_init_failed: {type(exc).__name__}: {exc}"
            log.warning("OCR engine init failed: %s", _engine_error)
            return None, _engine_error
        return _engine, None


def reset_engine_for_test() -> None:
    global _engine, _engine_error, _engine_tried
    with _engine_lock:
        _engine, _engine_error, _engine_tried = None, None, False


def normalize_rapidocr_result(raw) -> list[dict]:
    """RapidOCR returns (result, elapse); result items are
    [box, text, score].  Tolerate None / empty / malformed rows."""
    if raw is None:
        return []
    result = raw[0] if isinstance(raw, tuple) else raw
    lines = []
    for item in result or []:
        try:
            _box, text, score = item[0], item[1], item[2]
        except (TypeError, IndexError, KeyError):
            continue
        text = str(text or "").strip()
        if not text:
            continue
        try:
            conf = float(score)
        except (TypeError, ValueError):
            conf = None
        lines.append({"text": text, "confidence": conf})
    return lines


def ocr_image(path: str | Path, *, engine=None) -> dict:
    """OCR one image file.  Returns a status dict; never raises for
    engine/recognition problems (reason is in the dict), raises only for
    a missing input file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(str(p))
    if engine is None:
        engine, error = _load_engine()
        if engine is None:
            return {"ocr_status": "engine_unavailable", "needs_ocr": True,
                    "reason": error, "text": "", "lines": [],
                    "line_count": 0, "mean_confidence": None,
                    "low_confidence": None, "low_confidence_lines": 0}
    try:
        raw = engine(str(p))
    except Exception as exc:  # noqa: BLE001 - recorded, not silent
        log.warning("OCR failed for %s: %s", p.name, exc)
        return {"ocr_status": "recognition_failed", "needs_ocr": True,
                "reason": f"{type(exc).__name__}: {exc}", "text": "",
                "lines": [], "line_count": 0, "mean_confidence": None,
                "low_confidence": None, "low_confidence_lines": 0}
    lines = normalize_rapidocr_result(raw)
    confs = [ln["confidence"] for ln in lines
             if ln["confidence"] is not None]
    mean_conf = round(sum(confs) / len(confs), 4) if confs else None
    low_lines = sum(1 for c in confs if c < LOW_CONFIDENCE_THRESHOLD)
    text = "\n".join(ln["text"] for ln in lines)
    if not text:
        return {"ocr_status": "no_text_recognized", "needs_ocr": True,
                "reason": "engine ran but recognized no text",
                "text": "", "lines": lines, "line_count": 0,
                "mean_confidence": mean_conf, "low_confidence": None,
                "low_confidence_lines": low_lines}
    return {"ocr_status": "ok", "needs_ocr": False, "reason": None,
            "text": text, "lines": lines, "line_count": len(lines),
            "mean_confidence": mean_conf,
            "low_confidence": bool(mean_conf is not None
                                   and mean_conf < LOW_CONFIDENCE_THRESHOLD),
            "low_confidence_lines": low_lines}


def ocr_image_bytes(data: bytes, suffix: str = ".png", *, engine=None) -> dict:
    """OCR in-memory image bytes (embedded PDF/DOCX images) via temp file."""
    import tempfile
    suffix = suffix if suffix.startswith(".") else "." + suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        tf.write(data)
        tmp = tf.name
    try:
        return ocr_image(tmp, engine=engine)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def parse_image_ocr(path: str | Path, *, engine=None) -> ParsedDocument:
    """ParsedDocument for an image: OCR text unit when recognized,
    otherwise zero units + explicit needs_ocr metadata (ingest then marks
    the document needs_ocr instead of indexing empty content)."""
    p = Path(path)
    result = ocr_image(p, engine=engine)
    width = height = fmt = None
    try:
        from PIL import Image
        with Image.open(p) as im:
            width, height = im.size
            fmt = im.format
    except Exception:  # noqa: BLE001 - dimensions are best-effort metadata
        pass
    metadata = {
        "parser": PARSER_NAME if result["ocr_status"] == "ok"
        else "image_placeholder",
        "parser_version": PARSER_VERSION,
        "width": width, "height": height, "image_format": fmt,
        "needs_ocr": result["needs_ocr"],
        "ocr_status": result["ocr_status"],
        "ocr_reason": result["reason"],
        "ocr_line_count": result["line_count"],
        "ocr_mean_confidence": result["mean_confidence"],
        "ocr_low_confidence": result["low_confidence"],
        "ocr_low_confidence_lines": result["low_confidence_lines"],
        "ocr_lines": result["lines"],
    }
    units = []
    if result["text"]:
        units.append(ContentUnit(
            unit_type="ocr_text", ordinal=0, title=p.stem,
            text_content=result["text"],
            metadata={"ocr_mean_confidence": result["mean_confidence"],
                      "ocr_line_count": result["line_count"],
                      "ocr_low_confidence": result["low_confidence"]}))
    return ParsedDocument(file_name=p.name, extension=p.suffix.lower(),
                          title=p.stem, units=units, metadata=metadata)
