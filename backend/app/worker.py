"""Background ingestion queue worker (design doc section 9.3).

Claims queued jobs from PostgreSQL `ingestion_jobs` via SELECT ... FOR UPDATE SKIP LOCKED.
Runs automatically as an in-process daemon thread inside FastAPI lifespan, or standalone:
    python -m app.worker
"""
from __future__ import annotations
import logging
import threading
import time
import uuid
from pathlib import Path

from .config import get_source_roots
from .db.store import Store
from .ingest import Ingestor
from .pathutil import resolve_in_root

log = logging.getLogger("knowbase.worker")

# QA priority: while a user query is running, ingest workers pause
# claiming new jobs so CPU rerank is not starved by embedding/OCR
# (2026-12-23 531s incident).  In-flight job finishes; queue resumes
# automatically afterwards (checkpoint resume via PG queue).
_query_active = 0
_query_lock = threading.Lock()


def note_query_start() -> None:
    global _query_active
    with _query_lock:
        _query_active += 1


def note_query_end() -> None:
    global _query_active
    with _query_lock:
        _query_active = max(0, _query_active - 1)


def query_active() -> bool:
    with _query_lock:
        return _query_active > 0


class IngestionWorker:
    def __init__(self, poll_interval: float = 1.5, workers: int = 2):
        # M4-P: 2 parse workers; embedding serializes inside Embedder.
        # claim_next_job uses SKIP LOCKED so workers never claim same job.
        self.poll_interval = poll_interval
        self.workers = max(1, workers)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._threads: list[threading.Thread] = []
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
            log.exception("worker start: recover_stale_jobs failed (continuing)")
        self._stop.clear()
        self._threads = [
            threading.Thread(target=self._run_loop,
                             name=f"kb-ingest-worker-{i}", daemon=True)
            for i in range(self.workers)]
        for t in self._threads:
            t.start()
        self._thread = self._threads[0]

    def stop(self, timeout: float = 5.0):
        self._stop.set()
        for t in self._threads:
            if t.is_alive():
                t.join(timeout=timeout)

    @property
    def running(self) -> bool:
        return any(t.is_alive() for t in self._threads)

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
        # S1-05 layer 2: resolve root + target, compare with normcase +
        # is_relative_to (handles case variants, trailing dots, 8.3 names).
        return resolve_in_root(Path(rc["path"]), relative_path)

    def process_one(self) -> bool:
        self._ensure()
        if query_active():
            # QA first, but never starve the queue forever: continuous
            # back-to-back queries (2026-12-24) kept a queued job waiting
            # indefinitely.  A job queued >5 min is claimed anyway.
            assert self._store is not None
            try:
                age = self._store.oldest_queued_age_seconds()
            except Exception:
                age = None
            if age is None or age < 300:
                return False
        assert self._store is not None and self._ingestor is not None
        job = self._store.claim_next_job()
        if not job:
            return False

        jid = job["id"]
        rel = job.get("relative_path") or ""
        s_root = job.get("source_root") or "LOCAL_D"
        # S1-18: a fresh attempt_id per execution (never the job id; a retry
        # reuses the job id). S1-20: read the active index version ONCE and
        # pass it explicitly to ingest_file.
        attempt_id = str(uuid.uuid4())
        try:
            target_version = self._store.get_active_index_version()
            target = self._resolve_path(s_root, rel)
            if target is None:
                self._store.job(
                    jid, job.get("document_id"), "source_unavailable", "failed",
                    error={"message": "源档案目录当前不可访问，请检查磁盘连接"},
                    source_root=s_root, relative_path=rel, attempt_id=attempt_id,
                )
                return True
            self._ingestor.ingest_file(
                target, relative_path=rel, source_root=s_root,
                force=(job.get("stage") == "reindex"), job_id=jid,
                target_index_version=target_version, attempt_id=attempt_id,
            )
            # Bulk-import safeguard: transient failures auto-retry with
            # backoff (max 3 attempts), no manual click needed.
            try:
                if self._store.schedule_auto_retry(jid):
                    log.info("job %s scheduled auto-retry", jid)
            except Exception:
                log.exception("schedule_auto_retry failed for %s", jid)
        except Exception as exc:  # noqa: BLE001
            # get_active_index_version / path resolution failures fail the
            # job explicitly; no fallback version is ever guessed.
            log.exception("Worker job %s failed", jid)
            self._store.job(
                jid, job.get("document_id"), "failed", "failed",
                error={"message": str(exc)}, source_root=s_root, relative_path=rel,
                attempt_id=attempt_id,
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
