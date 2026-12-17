"""Background ingestion queue worker (design doc section 9.3).

Claims queued jobs from PostgreSQL `ingestion_jobs` via SELECT ... FOR UPDATE SKIP LOCKED.
Runs automatically as an in-process daemon thread inside FastAPI lifespan, or standalone:
    python -m app.worker
"""
from __future__ import annotations
import logging
import threading
import time
from pathlib import Path

from .config import get_source_roots
from .db.store import Store
from .ingest import Ingestor

log = logging.getLogger("knowbase.worker")


class IngestionWorker:
    def __init__(self, poll_interval: float = 1.5):
        self.poll_interval = poll_interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._store: Store | None = None
        self._ingestor: Ingestor | None = None

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        try:
            self._ensure()
            assert self._store is not None
            self._store.recover_stale_jobs()
        except Exception:
            pass
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, name="kb-ingest-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0):
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def _ensure(self):
        if self._store is None:
            self._store = Store()
        if self._ingestor is None:
            self._ingestor = Ingestor()

    def _resolve_path(self, source_root_name: str | None, relative_path: str) -> Path | None:
        roots = {r["name"]: r for r in get_source_roots()}
        rc = roots.get(source_root_name or "") or (next(iter(roots.values()), None))
        if not rc or not rc.get("available"):
            return None
        base = Path(rc["path"]).resolve()
        target = (base / relative_path).resolve()
        if not str(target).startswith(str(base)):
            raise ValueError(f"路径越界: {relative_path}")
        return target

    def process_one(self) -> bool:
        self._ensure()
        assert self._store is not None and self._ingestor is not None
        job = self._store.claim_next_job()
        if not job:
            return False

        jid = job["id"]
        rel = job.get("relative_path") or ""
        s_root = job.get("source_root") or "LOCAL_D"
        try:
            target = self._resolve_path(s_root, rel)
            if target is None:
                self._store.job(
                    jid, job.get("document_id"), "source_unavailable", "failed",
                    error={"message": "源档案目录当前不可访问，请检查磁盘连接"},
                    source_root=s_root, relative_path=rel,
                )
                return True
            self._ingestor.ingest_file(
                target, relative_path=rel, source_root=s_root,
                force=(job.get("stage") == "reindex"), job_id=jid,
            )
        except Exception as exc:  # noqa: BLE001
            log.exception("Worker job %s failed", jid)
            self._store.job(
                jid, job.get("document_id"), "failed", "failed",
                error={"message": str(exc)}, source_root=s_root, relative_path=rel,
            )
        return True

    def _run_loop(self):
        while not self._stop.is_set():
            try:
                worked = self.process_one()
                if not worked:
                    self._stop.wait(self.poll_interval)
            except Exception as exc:  # noqa: BLE001
                log.warning("Worker poll error: %s", exc)
                self._stop.wait(3.0)


_worker_singleton: IngestionWorker | None = None


def get_worker() -> IngestionWorker:
    global _worker_singleton
    if _worker_singleton is None:
        _worker_singleton = IngestionWorker()
    return _worker_singleton


if __name__ == "__main__":
    w = IngestionWorker()
    print("KnowBase IngestionWorker running (Ctrl+C to stop)...")
    try:
        w._run_loop()
    except KeyboardInterrupt:
        w.stop()
