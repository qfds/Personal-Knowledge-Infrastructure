"""Observability: rotating file log + correlation IDs (stage 2, M2-0)."""
from __future__ import annotations
import contextvars
import logging
import logging.handlers
import os
import uuid
from pathlib import Path

from .config import KNOWBASE_DIR

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)
trace_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("trace_id", default=None)
parse_run_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("parse_run_id", default=None)
job_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("job_id", default=None)
build_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("build_id", default=None)
document_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("document_id", default=None)
document_version_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("document_version_id", default=None)

_VARS = [("request_id", request_id_var), ("trace_id", trace_id_var),
         ("parse_run_id", parse_run_id_var), ("job_id", job_id_var),
         ("build_id", build_id_var), ("document_id", document_id_var),
         ("document_version_id", document_version_id_var)]


class CorrelationFilter(logging.Filter):
    def filter(self, record):
        parts = [f"{name}={var.get()}" for name, var in _VARS if var.get()]
        record.correlation = " ".join(parts) if parts else "-"
        return True


_configured = False

def setup_logging() -> Path:
    global _configured
    log_dir = Path(os.getenv("KNOWBASE_LOG_DIR", str(KNOWBASE_DIR / "logs")))
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "api.log"
    if _configured:
        return log_path
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s [%(correlation)s] %(message)s")
    handler = logging.handlers.RotatingFileHandler(
        log_path, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8")
    handler.setFormatter(fmt)
    handler.addFilter(CorrelationFilter())
    root = logging.getLogger("knowbase")
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    root.propagate = False
    _configured = True
    return log_path


def new_id() -> str:
    return str(uuid.uuid4())
