"""Thread-safe PostgreSQL data access layer using psycopg (v3) with connection pooling."""
from __future__ import annotations
import json
import os
import queue
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any

try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:
    psycopg = None

DDL_PATH = Path(__file__).resolve().parents[2] / "db" / "schema.sql"


def conn_str() -> str:
    return os.getenv(
        "KNOWBASE_DB",
        "postgresql://knowbase:knowbase_local_only@127.0.0.1:5432/knowbase",
    )


class Store:
    """Process-wide singleton with a lightweight thread-safe psycopg connection pool."""

    _instance: "Store | None" = None
    _init_lock = threading.Lock()

    def __new__(cls, dsn: str | None = None, auto_init: bool = True):
        with cls._init_lock:
            if cls._instance is None:
                inst = super().__new__(cls)
                inst._boot(dsn)
                cls._instance = inst
        return cls._instance

    def _boot(self, dsn: str | None):
        if psycopg is None:
            raise RuntimeError("psycopg not installed; pip install 'psycopg[binary]'")
        self.dsn = dsn or conn_str()
        self._pool: queue.LifoQueue = queue.LifoQueue(maxsize=10)
        self._boot_lock = threading.Lock()
        self.init_db()

    def _new_conn(self):
        return psycopg.connect(self.dsn, row_factory=dict_row, autocommit=True)

    def _acquire(self):
        while True:
            try:
                conn = self._pool.get_nowait()
            except queue.Empty:
                return self._new_conn()
            try:
                if conn.closed:
                    continue
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                return conn
            except Exception:
                try:
                    conn.close()
                except Exception:
                    pass

    def _release(self, conn):
        if conn is None or conn.closed:
            return
        try:
            self._pool.put_nowait(conn)
        except queue.Full:
            try:
                conn.close()
            except Exception:
                pass

    @contextmanager
    def connect(self):
        # S1-06: ANY exception closes the connection (it may be broken);
        # only a clean exit returns it to the pool.
        conn = self._acquire()
        try:
            yield conn
        except Exception:
            try:
                conn.close()
            except Exception:
                pass
            raise
        else:
            self._release(conn)

    @contextmanager
    def transaction(self):
        """Dedicated non-autocommit transaction (for SKIP LOCKED queue claiming etc.)."""
        conn = psycopg.connect(self.dsn, row_factory=dict_row, autocommit=False)
        try:
            yield conn
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def close(self):
        while not self._pool.empty():
            try:
                c = self._pool.get_nowait()
                c.close()
            except Exception:
                pass

    def init_db(self):
        ddl = DDL_PATH.read_text(encoding="utf-8")
        with self.connect() as c, c.cursor() as cur:
            cur.execute(ddl)

    # ---------- index versions (S1-16/S1-17/S1-20) ----------
    def get_active_index_version(self) -> str:
        """Single read of the active index version pointer (S1-20).

        Raises RuntimeError if PG is unreachable or the pointer row is
        missing. No fallback, no env var.
        """
        try:
            with self.connect() as c, c.cursor() as cur:
                cur.execute("SELECT active_index_version FROM index_state WHERE id = 1")
                row = cur.fetchone()
        except Exception as exc:
            raise RuntimeError(f"无法读取活动索引版本（数据库不可达）: {exc}") from exc
        if not row or not row.get("active_index_version"):
            raise RuntimeError("无法读取活动索引版本：index_state 缺少指针行")
        return row["active_index_version"]

    def publish_version(self, doc_id: str, version_id: str, status: str = "indexed") -> None:
        """Atomically publish a content version (S1-17 step 5).

        One transaction: documents.current_version_id + status, and
        document_versions.status. Either the new version becomes visible
        (and the old one invisible) or nothing changes.
        """
        with self.transaction() as c, c.cursor() as cur:
            cur.execute(
                "UPDATE documents SET current_version_id=%s, status=%s, updated_at=now() WHERE id=%s",
                (version_id, status, doc_id))
            cur.execute(
                "UPDATE document_versions SET status=%s WHERE id=%s",
                (status, version_id))

    def touch_document_meta(self, doc_id: str, file_size: int, modified_at) -> None:
        """Update a document's stored mtime/size after a hash-verified scan (S1-04)."""
        with self.connect() as c, c.cursor() as cur:
            cur.execute(
                "UPDATE documents SET file_size=%s, modified_at=%s, updated_at=now() WHERE id=%s",
                (file_size, modified_at, doc_id))

    def count_units(self, document_id: str, document_version_id: str, index_version: str) -> int:
        """Units of one (document, content version, index version)."""
        with self.connect() as c, c.cursor() as cur:
            cur.execute(
                "SELECT count(*) AS n FROM content_units"
                " WHERE document_id=%s AND document_version_id=%s AND index_version=%s",
                (document_id, document_version_id, index_version))
            return int(cur.fetchone()["n"])

    def count_chunks(self, document_id: str, index_version: str) -> int:
        """Chunk rows of one (document, index version), via their units."""
        with self.connect() as c, c.cursor() as cur:
            cur.execute(
                """SELECT count(*) AS n FROM content_chunks cc
                   JOIN content_units cu ON cu.id = cc.unit_id
                   WHERE cu.document_id=%s AND cc.index_version=%s""",
                (document_id, index_version))
            return int(cur.fetchone()["n"])

    def list_index_versions(self) -> list[str]:
        """All versions known in index_generations (for cross-collection ops)."""
        with self.connect() as c, c.cursor() as cur:
            cur.execute("SELECT version FROM index_generations ORDER BY version")
            return [r["version"] for r in cur.fetchall()]

    # ---------- index generations / builds (S1-19) ----------
    def upsert_generation(self, version: str, meta: dict, build_id: str | None = None,
                          status: str = "building") -> None:
        """Register (or refresh) an index generation row."""
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                INSERT INTO index_generations (version, parser_name, parser_version,
                  normalizer_name, normalizer_version, chunker_name, chunker_version,
                  chunk_size, overlap, parent_rule, embedding_model,
                  embedding_model_version, embedding_dim, config_hash, build_id, status)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (version) DO UPDATE SET
                  parser_name = EXCLUDED.parser_name,
                  parser_version = EXCLUDED.parser_version,
                  normalizer_name = EXCLUDED.normalizer_name,
                  normalizer_version = EXCLUDED.normalizer_version,
                  chunker_name = EXCLUDED.chunker_name,
                  chunker_version = EXCLUDED.chunker_version,
                  chunk_size = EXCLUDED.chunk_size,
                  overlap = EXCLUDED.overlap,
                  parent_rule = EXCLUDED.parent_rule,
                  embedding_model = EXCLUDED.embedding_model,
                  embedding_model_version = EXCLUDED.embedding_model_version,
                  embedding_dim = EXCLUDED.embedding_dim,
                  config_hash = EXCLUDED.config_hash,
                  build_id = EXCLUDED.build_id,
                  status = EXCLUDED.status
            """, (version, meta["parser_name"], meta["parser_version"],
                  meta["normalizer_name"], meta["normalizer_version"],
                  meta["chunker_name"], meta["chunker_version"],
                  meta["chunk_size"], meta["overlap"], meta["parent_rule"],
                  meta["embedding_model"], meta["embedding_model_version"],
                  meta["embedding_dim"], meta["config_hash"], build_id, status))

    def set_generation_status(self, version: str, status: str) -> None:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("UPDATE index_generations SET status=%s WHERE version=%s",
                        (status, version))

    def create_build(self, build_id: str, target_version: str) -> None:
        with self.connect() as c, c.cursor() as cur:
            cur.execute(
                "INSERT INTO index_builds (id, target_version, status) VALUES (%s, %s, 'building')"
                " ON CONFLICT (id) DO NOTHING",
                (build_id, target_version))

    def set_build_status(self, build_id: str, status: str) -> None:
        with self.connect() as c, c.cursor() as cur:
            if status in ("ready", "switched", "failed"):
                cur.execute("UPDATE index_builds SET status=%s, finished_at=now() WHERE id=%s",
                            (status, build_id))
            else:
                cur.execute("UPDATE index_builds SET status=%s WHERE id=%s",
                            (status, build_id))

    def get_build(self, build_id: str) -> dict | None:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("SELECT id::text, target_version, status, started_at, finished_at"
                        " FROM index_builds WHERE id=%s", (build_id,))
            return cur.fetchone()

    def snapshot_build_items(self, build_id: str, docs: list[dict]) -> None:
        """Manifest snapshot (S1-19): one pending item per documents row at
        build start. Re-running on the same build id keeps existing rows."""
        with self.connect() as c, c.cursor() as cur:
            for d in docs:
                if d.get("current_version_id") is None:
                    continue
                cur.execute("""
                    INSERT INTO index_build_items (build_id, document_id, document_version_id, status)
                    VALUES (%s, %s, %s, 'pending')
                    ON CONFLICT (build_id, document_id) DO NOTHING
                """, (build_id, d["id"], d["current_version_id"]))

    def set_build_item(self, build_id: str, doc_id: str, version_id: str,
                       status: str, error: dict | None = None) -> None:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                INSERT INTO index_build_items (build_id, document_id, document_version_id, status, error)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (build_id, document_id) DO UPDATE SET
                  document_version_id = EXCLUDED.document_version_id,
                  status = EXCLUDED.status,
                  error = EXCLUDED.error,
                  updated_at = now()
            """, (build_id, doc_id, version_id, status,
                  json.dumps(error, ensure_ascii=False) if error is not None else None))

    def list_build_items(self, build_id: str) -> list[dict]:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                SELECT build_id::text, document_id::text, document_version_id::text,
                       status, error, updated_at
                FROM index_build_items WHERE build_id=%s ORDER BY document_id
            """, (build_id,))
            return cur.fetchall()

    def get_version(self, version_id: str) -> dict | None:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                SELECT id::text, document_id::text, version_no, sha256, file_size,
                       modified_at, status, created_at
                FROM document_versions WHERE id=%s
            """, (version_id,))
            return cur.fetchone()

    def index_coverage(self, index_version: str) -> list[dict]:
        """Pre-switch integrity data (S1-19 a/b): per document, how many
        units of the given index version sit on the current content version
        vs on a non-current version, and how many chunk rows they carry."""
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                SELECT d.id::text AS document_id,
                       d.current_version_id::text AS current_version_id,
                       COUNT(cu.id) FILTER (WHERE cu.document_version_id = d.current_version_id) AS units_at_current,
                       COUNT(cu.id) FILTER (WHERE cu.document_version_id IS DISTINCT FROM d.current_version_id) AS units_at_other,
                       COUNT(cc.id) FILTER (WHERE cu.document_version_id = d.current_version_id) AS chunks_at_current,
                       -- v1 unit count at the current version: the stage-1
                       -- baseline. A document with 0 units in v1 (e.g. a
                       -- needs_ocr doc whose canonical JSON has no units)
                       -- legitimately has 0 units in v2; it is covered, not
                       -- missing. COUNT(*) on the LEFT JOIN counted the
                       -- NULL row, so every 0-unit doc reported one phantom
                       -- stale unit (NULL IS DISTINCT FROM current_version_id).
                       (SELECT COUNT(*) FROM content_units cu1
                         WHERE cu1.document_id = d.id
                           AND cu1.document_version_id = d.current_version_id
                           AND cu1.index_version = 'v1') AS units_v1_current
                FROM documents d
                LEFT JOIN content_units cu
                  ON cu.document_id = d.id AND cu.index_version = %s
                LEFT JOIN content_chunks cc
                  ON cc.unit_id = cu.id AND cc.index_version = %s
                GROUP BY d.id, d.current_version_id
                ORDER BY d.id
            """, (index_version, index_version))
            return cur.fetchall()

    # ---------- source_roots ----------
    def upsert_source_root(self, *, name: str, root_path: str, volume_serial: str | None,
                           source_type: str, available: bool) -> str:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                INSERT INTO source_roots (name, root_path, volume_serial, source_type, available, last_scan_at)
                VALUES (%s, %s, %s, %s, %s, now())
                ON CONFLICT (name) DO UPDATE SET
                  root_path = EXCLUDED.root_path,
                  volume_serial = COALESCE(EXCLUDED.volume_serial, source_roots.volume_serial),
                  source_type = EXCLUDED.source_type,
                  available = EXCLUDED.available,
                  last_scan_at = now()
                RETURNING id
            """, (name, root_path, volume_serial, source_type, available))
            return str(cur.fetchone()["id"])

    # ---------- documents & versions ----------
    def get_document_by_path(self, source_root: str, relative_path: str) -> dict | None:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                SELECT id, source_root, relative_path, file_name, extension, file_size,
                       sha256, current_version_id, sensitivity, status, modified_at, created_at, updated_at
                FROM documents
                WHERE source_root = %s AND relative_path = %s
            """, (source_root, relative_path))
            return cur.fetchone()

    def get_document(self, doc_id: str) -> dict | None:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                SELECT id::text, source_root, relative_path, file_name, extension, mime_type,
                       file_size, sha256, current_version_id::text, sensitivity, status,
                       modified_at, created_at, updated_at
                FROM documents WHERE id = %s
            """, (doc_id,))
            doc = cur.fetchone()
            if not doc:
                return None
            cur.execute("""
                SELECT id::text, version_no, sha256, file_size, modified_at, status, created_at
                FROM document_versions WHERE document_id = %s ORDER BY version_no DESC
            """, (doc_id,))
            doc["versions"] = cur.fetchall()
            cur.execute("""
                SELECT pr.id::text, pr.parser_name, pr.parser_version, pr.status,
                       pr.artifact_uri, pr.started_at, pr.finished_at, pr.error
                FROM parse_runs pr
                JOIN document_versions dv ON dv.id = pr.document_version_id
                WHERE dv.document_id = %s
                ORDER BY pr.started_at DESC LIMIT 10
            """, (doc_id,))
            doc["parse_runs"] = cur.fetchall()
            cur.execute("""
                SELECT id::text, unit_type, ordinal, title, left(coalesce(text_content,''), 400) AS preview,
                       page_no, slide_no, sheet_name, section, cell_range
                FROM content_units WHERE document_id = %s ORDER BY ordinal LIMIT 200
            """, (doc_id,))
            doc["units_preview"] = cur.fetchall()
            cur.execute("SELECT count(*) AS n FROM content_units WHERE document_id = %s", (doc_id,))
            doc["unit_count"] = cur.fetchone()["n"]
            cur.execute("""
                SELECT id::text, table_name, sheet_name, cell_range, columns_json,
                       jsonb_array_length(rows_json) AS row_count, data_artifact_uri
                FROM tabular_objects WHERE document_id = %s ORDER BY created_at
            """, (doc_id,))
            doc["tables"] = cur.fetchall()
            return doc

    def upsert_document(self, *, source_root: str, relative_path: str, file_name: str,
                        extension: str, file_size: int, sha256: str,
                        sensitivity: str = "L2", source_root_id: str | None = None,
                        modified_at: Any = None, status: str = "parsing") -> tuple[str, str, int, bool]:
        """Upsert document + document_version.

        Returns (doc_id, version_id, version_no, is_new_content).
        """
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                SELECT id::text, sha256, sensitivity, status, current_version_id::text
                FROM documents WHERE source_root = %s AND relative_path = %s
            """, (source_root, relative_path))
            existing = cur.fetchone()

            if existing is None:
                cur.execute("""
                    INSERT INTO documents
                      (source_root, source_root_id, relative_path, file_name, extension,
                       file_size, sha256, sensitivity, status, modified_at, updated_at)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,now())
                    RETURNING id::text
                """, (source_root, source_root_id, relative_path, file_name, extension,
                      file_size, sha256, sensitivity, status, modified_at))
                doc_id = cur.fetchone()["id"]
            else:
                doc_id = existing["id"]
                cur.execute("""
                    UPDATE documents SET
                      source_root_id = COALESCE(%s, source_root_id),
                      file_name = %s,
                      extension = %s,
                      file_size = %s,
                      sha256 = %s,
                      modified_at = %s,
                      status = %s,
                      updated_at = now()
                    WHERE id = %s
                """, (source_root_id, file_name, extension, file_size, sha256,
                      modified_at, status, doc_id))

            # Check if this exact SHA256 version already exists
            cur.execute("""
                SELECT id::text, version_no, status
                FROM document_versions
                WHERE document_id = %s AND sha256 = %s
            """, (doc_id, sha256))
            ver = cur.fetchone()
            if ver:
                version_id = ver["id"]
                version_no = ver["version_no"]
                is_new_content = ver["status"] not in ("indexed", "needs_ocr")
            else:
                cur.execute("""
                    SELECT COALESCE(MAX(version_no), 0) AS max_v
                    FROM document_versions WHERE document_id = %s
                """, (doc_id,))
                version_no = int(cur.fetchone()["max_v"]) + 1
                cur.execute("""
                    INSERT INTO document_versions
                      (document_id, version_no, sha256, file_size, modified_at, status)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    RETURNING id::text
                """, (doc_id, version_no, sha256, file_size, modified_at, status))
                version_id = cur.fetchone()["id"]
                is_new_content = True

            # S1-17: upsert_document NO LONGER flips current_version_id.
            # The new version becomes visible only via publish_version(),
            # called atomically after the new units/chunks/points verify.
            return doc_id, version_id, version_no, is_new_content

    def set_document_status(self, doc_id: str, status: str, version_id: str | None = None):
        with self.connect() as c, c.cursor() as cur:
            cur.execute("UPDATE documents SET status=%s, updated_at=now() WHERE id=%s", (status, doc_id))
            if version_id:
                cur.execute("UPDATE document_versions SET status=%s WHERE id=%s", (status, version_id))

    def update_document_sensitivity(self, doc_id: str, sensitivity: str) -> bool:
        if sensitivity not in ("L1", "L2", "L3"):
            raise ValueError("sensitivity must be L1, L2, or L3")
        with self.connect() as c, c.cursor() as cur:
            cur.execute("UPDATE documents SET sensitivity=%s, updated_at=now() WHERE id=%s RETURNING id",
                        (sensitivity, doc_id))
            return cur.fetchone() is not None

    def start_parse_run(self, version_id: str, parser_name: str, parser_version: str) -> str:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                INSERT INTO parse_runs (document_version_id, parser_name, parser_version, status)
                VALUES (%s, %s, %s, 'running') RETURNING id::text
            """, (version_id, parser_name, parser_version))
            return cur.fetchone()["id"]

    def finish_parse_run(self, run_id: str, status: str, artifact_uri: str | None = None,
                         error: dict | None = None):
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                UPDATE parse_runs
                SET status=%s, artifact_uri=%s, finished_at=now(), error=%s::jsonb
                WHERE id=%s
            """, (status, artifact_uri, json.dumps(error, ensure_ascii=False) if error else None, run_id))

    def delete_version_data(self, document_id: str, document_version_id: str,
                            index_version: str) -> dict:
        """Scoped delete of one (document, content version, index version).

        Deletes that version's emails/tables (per content version, shared
        across index versions) and its units/chunks for the given index
        version. This is the ONLY bulk-delete path for ingest cleanup
        (S1-17 step 6); there is no unscoped variant. Returns counts.
        """
        with self.connect() as c, c.cursor() as cur:
            cur.execute(
                "DELETE FROM email_messages WHERE document_id=%s AND document_version_id=%s",
                (document_id, document_version_id))
            n_email = cur.rowcount
            cur.execute(
                "DELETE FROM tabular_objects WHERE document_id=%s AND document_version_id=%s",
                (document_id, document_version_id))
            n_table = cur.rowcount
            cur.execute(
                """DELETE FROM content_chunks WHERE unit_id IN (
                       SELECT id FROM content_units
                       WHERE document_id=%s AND document_version_id=%s AND index_version=%s)""",
                (document_id, document_version_id, index_version))
            n_chunk = cur.rowcount
            cur.execute(
                "DELETE FROM content_units"
                " WHERE document_id=%s AND document_version_id=%s AND index_version=%s",
                (document_id, document_version_id, index_version))
            n_unit = cur.rowcount
        return {"emails": n_email, "tables": n_table, "chunks": n_chunk, "units": n_unit}

    def compensate_attempt(self, document_id: str, attempt_id: str) -> dict:
        """Delete ONLY this attempt's UNPUBLISHED data (S1-18).

        Hard rule: a row is deleted only if attempt_id matches AND its
        document_version_id IS DISTINCT FROM documents.current_version_id.
        Published data is never deleted: if this attempt's rows belong to
        the published version, 0 rows are deleted and an error is logged
        (spec S1-18 / S3.10). PG rows for the failed version are deleted
        here; the document_versions row, parse run and job row are retained
        for diagnosis. Returns counts plus a blocked flag.
        """
        import logging
        log = logging.getLogger("knowbase.store")
        with self.connect() as c, c.cursor() as cur:
            cur.execute(
                "SELECT current_version_id FROM documents WHERE id=%s", (document_id,))
            row = cur.fetchone()
            current = row["current_version_id"] if row else None
            cur.execute(
                """DELETE FROM content_chunks WHERE attempt_id=%s AND unit_id IN (
                       SELECT id FROM content_units
                       WHERE document_id=%s AND document_version_id IS DISTINCT FROM %s)""",
                (attempt_id, document_id, current))
            n_chunk = cur.rowcount
            cur.execute(
                "DELETE FROM content_units WHERE document_id=%s AND attempt_id=%s"
                " AND document_version_id IS DISTINCT FROM %s",
                (document_id, attempt_id, current))
            n_unit = cur.rowcount
            cur.execute(
                "DELETE FROM tabular_objects WHERE document_id=%s AND attempt_id=%s"
                " AND document_version_id IS DISTINCT FROM %s",
                (document_id, attempt_id, current))
            n_table = cur.rowcount
            cur.execute(
                "DELETE FROM email_messages WHERE document_id=%s AND attempt_id=%s"
                " AND document_version_id IS DISTINCT FROM %s",
                (document_id, attempt_id, current))
            n_email = cur.rowcount
            # Published-blocked check: rows of this attempt that belong to
            # the published version must have survived (0 deleted for them).
            cur.execute(
                "SELECT count(*) AS n FROM content_units"
                " WHERE document_id=%s AND attempt_id=%s"
                " AND document_version_id IS NOT DISTINCT FROM %s",
                (document_id, attempt_id, current))
            blocked = int(cur.fetchone()["n"])
            if blocked:
                log.error(
                    "compensate_attempt(%s, %s): %s row(s) belong to the published"
                    " version and were NOT deleted",
                    document_id, attempt_id, blocked)
        return {"chunks": n_chunk, "units": n_unit, "tables": n_table,
                "emails": n_email, "blocked_published": blocked}

    def delete_document(self, document_id: str) -> bool:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE id=%s RETURNING id", (document_id,))
            return cur.fetchone() is not None

    def insert_unit(self, document_id: str, unit: dict, search_text: str,
                    version_id: str | None = None, parent_id: str | None = None,
                    index_version: str = "v1", attempt_id: str | None = None) -> str:
        """Insert a unit, or return the existing row on natural-key conflict.

        S1-18 retry idempotency: UNIQUE(document_version_id, ordinal,
        index_version) conflict returns the existing row id and updates its
        attempt_id / text / location fields to this execution's values.
        (If version_id is None the conflict can never fire and this is a
        plain insert, as before.)
        """
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                INSERT INTO content_units
                  (document_id, document_version_id, parent_id, unit_type, ordinal, title,
                   text_content, search_text, page_no, slide_no, sheet_name, section,
                   cell_range, metadata, content_hash, index_version, attempt_id)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,
                        encode(digest(coalesce(%s,''),'sha256'),'hex'), %s, %s)
                ON CONFLICT (document_version_id, ordinal, index_version) DO UPDATE SET
                  attempt_id = EXCLUDED.attempt_id,
                  text_content = EXCLUDED.text_content,
                  search_text = EXCLUDED.search_text,
                  content_hash = EXCLUDED.content_hash,
                  parent_id = EXCLUDED.parent_id,
                  title = EXCLUDED.title,
                  page_no = EXCLUDED.page_no,
                  slide_no = EXCLUDED.slide_no,
                  sheet_name = EXCLUDED.sheet_name,
                  section = EXCLUDED.section,
                  cell_range = EXCLUDED.cell_range,
                  metadata = EXCLUDED.metadata
                RETURNING id::text
            """, (
                document_id, version_id, parent_id, unit["unit_type"], unit["ordinal"],
                unit.get("title"), unit.get("text_content", ""), search_text,
                unit.get("page_no"), unit.get("slide_no"), unit.get("sheet_name"),
                unit.get("section"), unit.get("cell_range"),
                json.dumps(unit.get("metadata", {}), ensure_ascii=False),
                unit.get("text_content", ""),
                index_version, attempt_id,
            ))
            return cur.fetchone()["id"]

    def insert_chunk(self, unit_id: str, chunk_index: int, char_start: int,
                     char_end: int, point_id: str, index_version: str = "v1",
                     attempt_id: str | None = None) -> str:
        """Upsert a content_chunks row (S1-03/S1-17 location mapping).

        chunk = unit.text_content[char_start:char_end]; point_id is the
        deterministic uuid5(unit_id:chunk_index).
        """
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                INSERT INTO content_chunks
                  (unit_id, chunk_index, char_start, char_end, point_id,
                   index_version, attempt_id)
                VALUES (%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (unit_id, chunk_index, index_version) DO UPDATE SET
                  char_start = EXCLUDED.char_start,
                  char_end = EXCLUDED.char_end,
                  point_id = EXCLUDED.point_id,
                  attempt_id = EXCLUDED.attempt_id
                RETURNING id::text
            """, (unit_id, chunk_index, char_start, char_end, point_id,
                  index_version, attempt_id))
            return cur.fetchone()["id"]

    def insert_table(self, document_id: str, unit_id: str | None, table: dict,
                     version_id: str | None = None, attempt_id: str | None = None) -> str:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                INSERT INTO tabular_objects
                  (document_id, document_version_id, content_unit_id, table_name, sheet_name,
                   cell_range, columns_json, rows_json, formulas_json, data_artifact_uri, description,
                   attempt_id)
                VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s::jsonb,%s,%s,%s)
                RETURNING id::text
            """, (
                document_id, version_id, unit_id, table.get("table_name"), table.get("sheet_name"),
                table.get("cell_range"),
                json.dumps(table.get("columns", []), ensure_ascii=False),
                json.dumps(table.get("rows", []), ensure_ascii=False),
                json.dumps(table.get("formulas", []), ensure_ascii=False),
                table.get("data_artifact_uri"),
                table.get("description"),
                attempt_id,
            ))
            return cur.fetchone()["id"]

    def insert_email(self, document_id: str, email_meta: dict, version_id: str | None = None,
                     attempt_id: str | None = None) -> str:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                INSERT INTO email_messages
                  (document_id, document_version_id, message_id, thread_key, sender,
                   recipients, cc, subject, sent_at, in_reply_to, attachments_json, attempt_id)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s)
                RETURNING id::text
            """, (
                document_id, version_id,
                email_meta.get("message_id"), email_meta.get("thread_key"),
                email_meta.get("sender"), email_meta.get("recipients"),
                email_meta.get("cc"), email_meta.get("subject"),
                email_meta.get("sent_at"), email_meta.get("in_reply_to"),
                json.dumps(email_meta.get("attachments", []), ensure_ascii=False),
                attempt_id,
            ))
            return cur.fetchone()["id"]

    def all_units(self) -> list[dict]:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                SELECT cu.id::text, cu.text_content, cu.search_text, cu.unit_type, cu.section,
                       cu.page_no, cu.slide_no, cu.sheet_name, cu.cell_range,
                       d.id::text AS document_id, d.file_name, d.relative_path,
                       d.extension, d.sha256, d.sensitivity
                FROM content_units cu JOIN documents d ON d.id = cu.document_id
                ORDER BY cu.id
            """)
            return cur.fetchall()

    def list_documents(self) -> list[dict]:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                SELECT d.id::text, d.source_root, d.file_name, d.relative_path, d.extension,
                       d.sha256, d.modified_at, d.status, d.sensitivity, d.file_size, d.updated_at,
                       d.current_version_id::text AS current_version_id,
                       (SELECT count(*) FROM content_units cu WHERE cu.document_id = d.id) AS unit_count
                FROM documents d
                ORDER BY d.relative_path
            """)
            return cur.fetchall()

    def list_documents_paginated(self, *, page: int = 1, page_size: int = 50,
                                 q: str = "", status: str = "", extension: str = "",
                                 sensitivity: str = "") -> dict:
        page = max(1, page)
        page_size = min(max(1, page_size), 200)
        where = ["1=1"]
        params: list[Any] = []
        if q.strip():
            where.append("(d.file_name ILIKE %s OR d.relative_path ILIKE %s)")
            like = f"%{q.strip()}%"
            params.extend([like, like])
        if status.strip():
            st = status.strip().lower()
            if st == "indexed":
                where.append("lower(d.status) IN ('indexed','parsed')")
            elif st in ("parsing", "pending"):
                where.append("lower(d.status) IN ('discovered','queued','parsing')")
            else:
                where.append("lower(d.status) = %s")
                params.append(st)
        if extension.strip():
            ext = extension.strip().lower()
            if not ext.startswith("."):
                ext = "." + ext
            where.append("lower(d.extension) = %s")
            params.append(ext)
        if sensitivity.strip():
            # 支持单值或逗号分隔多值（如 "L1,L3"），仅接受合法等级
            levels = [x.strip().upper() for x in sensitivity.split(",")]
            levels = [x for x in dict.fromkeys(levels) if x in ("L1", "L2", "L3")]
            if levels:
                where.append("d.sensitivity IN (" + ",".join(["%s"] * len(levels)) + ")")
                params.extend(levels)
            else:
                where.append("1=0")  # 非法等级不放宽为全部

        where_sql = " AND ".join(where)
        with self.connect() as c, c.cursor() as cur:
            cur.execute(f"SELECT count(*) AS total FROM documents d WHERE {where_sql}", params)
            total = cur.fetchone()["total"]
            cur.execute(f"""
                SELECT d.id::text, d.source_root, d.file_name, d.relative_path, d.extension,
                       d.sha256, d.status, d.sensitivity, d.file_size, d.updated_at,
                       (SELECT count(*) FROM content_units cu WHERE cu.document_id = d.id) AS unit_count,
                       (SELECT count(*) FROM tabular_objects t WHERE t.document_id = d.id) AS table_count
                FROM documents d
                WHERE {where_sql}
                ORDER BY d.updated_at DESC, d.relative_path ASC
                LIMIT %s OFFSET %s
            """, [*params, page_size, (page - 1) * page_size])
            items = cur.fetchall()

            cur.execute("""
                SELECT
                  count(*) AS total,
                  count(*) FILTER (WHERE status IN ('indexed','parsed')) AS indexed,
                  count(*) FILTER (WHERE status = 'needs_ocr') AS needs_ocr,
                  count(*) FILTER (WHERE lower(status) = 'failed') AS failed,
                  count(*) FILTER (WHERE lower(status) = 'partial') AS partial,
                  count(*) FILTER (WHERE lower(status) = 'parsed') AS parsed,
                  count(*) FILTER (WHERE status IN ('discovered','queued','parsing')) AS pending,
                  coalesce(sum(file_size), 0) AS total_bytes
                FROM documents
            """)
            summary = cur.fetchone()
        return {"items": items, "total": total, "page": page, "page_size": page_size, "summary": summary}

    def table_query(self, where_sql: str, params: list[Any]) -> list[dict]:
        with self.connect() as c, c.cursor() as cur:
            cur.execute(f"""
                SELECT t.id::text, t.document_id::text, t.content_unit_id::text,
                       t.document_version_id::text AS document_version_id,
                       t.table_name, t.sheet_name, t.cell_range, t.columns_json, t.rows_json,
                       d.file_name, d.relative_path, d.sensitivity
                FROM tabular_objects t JOIN documents d ON d.id = t.document_id
                WHERE {where_sql}
            """, params)
            return cur.fetchall()

    # ---------- citations / provenance ----------
    def get_citation(self, unit_id: str) -> dict | None:
        if str(unit_id).startswith("table:"):
            tid = str(unit_id).split(":", 1)[1]
            with self.connect() as c, c.cursor() as cur:
                cur.execute("""
                    SELECT t.id::text, t.table_name, t.sheet_name, t.cell_range,
                           t.columns_json, t.rows_json, t.formulas_json, t.data_artifact_uri,
                           t.document_version_id::text AS document_version_id,
                           d.id::text AS document_id, d.file_name, d.relative_path,
                           d.extension, d.sensitivity, d.source_root,
                           d.current_version_id::text AS current_version_id
                    FROM tabular_objects t JOIN documents d ON d.id = t.document_id
                    WHERE t.id = %s
                """, (tid,))
                row = cur.fetchone()
                if not row:
                    return None
                # R20: a table of a non-current version is not citable.
                if row.get("document_version_id") != row.get("current_version_id"):
                    return None
                return {"kind": "table", **row}

        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                SELECT cu.id::text, cu.document_id::text, cu.parent_id::text, cu.unit_type,
                       cu.ordinal, cu.title, cu.text_content, cu.page_no, cu.slide_no,
                       cu.sheet_name, cu.section, cu.cell_range, cu.metadata,
                       cu.index_version, cu.document_version_id::text AS document_version_id,
                       d.file_name, d.relative_path, d.extension, d.sensitivity, d.source_root, d.sha256,
                       d.current_version_id::text AS current_version_id
                FROM content_units cu JOIN documents d ON d.id = cu.document_id
                WHERE cu.id = %s
            """, (unit_id,))
            unit = cur.fetchone()
            if not unit:
                return None
            # S1-16: a unit of a non-current version is not citable.
            if unit.get("document_version_id") != unit.get("current_version_id"):
                return None
            parent = None
            if unit.get("parent_id"):
                cur.execute("""
                    SELECT id::text, unit_type, title, text_content, section
                    FROM content_units
                    WHERE id = %s AND document_version_id = %s AND index_version = %s
                """, (unit["parent_id"], unit["document_version_id"], unit["index_version"]))
                parent = cur.fetchone()
            cur.execute("""
                SELECT id::text, unit_type, ordinal, title, text_content, page_no, slide_no, section
                FROM content_units
                WHERE document_id = %s AND document_version_id = %s AND index_version = %s
                  AND ordinal BETWEEN %s AND %s
                ORDER BY ordinal
            """, (unit["document_id"], unit["document_version_id"], unit["index_version"],
                  max(0, unit["ordinal"] - 2), unit["ordinal"] + 2))
            neighbors = cur.fetchall()
            return {"kind": "unit", "unit": unit, "parent": parent, "neighbors": neighbors}

    # ---------- chats ----------
    def save_chat(self, question: str, answer: str, evidence: list, model: str, security_mode: str = "standard", fact_assessment: dict | None = None) -> str:
        # M5-1: fact_assessment column from migration 008; the same object
        # is returned by the API, rendered by the frontend and stored in
        # Trace, so history rendering cannot drift from Trace.
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                INSERT INTO chat_messages (question, answer, evidence, model, security_mode, fact_assessment)
                VALUES (%s,%s,%s::jsonb,%s,%s,%s::jsonb) RETURNING id::text
            """, (question, answer, json.dumps(evidence, ensure_ascii=False), model, security_mode,
                  json.dumps(fact_assessment, ensure_ascii=False) if fact_assessment is not None else None))
            return cur.fetchone()["id"]

    def block_ids_for_units(self, unit_ids: list) -> dict:
        """M5-1: content_unit_id -> [block_id] via chunk_block_mappings.
        Table pseudo-ids and unmapped units are absent from the result;
        the caller records missing_block_id explicitly, never invents one."""
        ids = [str(u) for u in unit_ids if u and not str(u).startswith("table:")]
        out: dict = {}
        if not ids:
            return out
        with self.connect() as c, c.cursor() as cur:
            for i in range(0, len(ids), 500):
                cur.execute(
                    "SELECT c.unit_id::text AS unit_id, m.block_id "
                    "FROM content_chunks c JOIN chunk_block_mappings m "
                    "ON m.chunk_id = c.id WHERE c.unit_id = ANY(%s::uuid[])",
                    (ids[i:i + 500],))
                for r in cur.fetchall():
                    out.setdefault(r["unit_id"], [])
                    if r["block_id"] not in out[r["unit_id"]]:
                        out[r["unit_id"]].append(r["block_id"])
        return out

    def count_chats(self, q: str = "") -> int:
        with self.connect() as c, c.cursor() as cur:
            if q.strip():
                like = f"%{q.strip()}%"
                cur.execute("SELECT count(*) AS n FROM chat_messages WHERE question ILIKE %s OR answer ILIKE %s", (like, like))
            else:
                cur.execute("SELECT count(*) AS n FROM chat_messages")
            return int(cur.fetchone()["n"])

    def list_chats(self, limit: int = 100, q: str = "", offset: int = 0) -> list[dict]:
        with self.connect() as c, c.cursor() as cur:
            if q.strip():
                like = f"%{q.strip()}%"
                cur.execute("""
                    SELECT c.id::text, c.question, left(coalesce(c.answer,''), 200) AS answer_preview,
                           c.model, c.security_mode, c.created_at,
                           jsonb_array_length(c.evidence) AS evidence_count,
                           t.duration_ms, t.kind AS mode
                    FROM chat_messages c
                    LEFT JOIN query_traces t ON t.chat_id = c.id
                    WHERE c.question ILIKE %s OR c.answer ILIKE %s
                    ORDER BY c.created_at DESC LIMIT %s OFFSET %s
                """, (like, like, limit, offset))
            else:
                cur.execute("""
                    SELECT c.id::text, c.question, left(coalesce(c.answer,''), 200) AS answer_preview,
                           c.model, c.security_mode, c.created_at,
                           jsonb_array_length(c.evidence) AS evidence_count,
                           t.duration_ms, t.kind AS mode
                    FROM chat_messages c
                    LEFT JOIN query_traces t ON t.chat_id = c.id
                    ORDER BY c.created_at DESC LIMIT %s OFFSET %s
                """, (limit, offset))
            return cur.fetchall()

    def get_chat(self, chat_id: str) -> dict | None:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                SELECT c.id::text, c.question, c.answer, c.evidence, c.model,
                       c.security_mode, c.created_at, c.fact_assessment,
                       t.duration_ms, t.kind AS mode
                FROM chat_messages c
                LEFT JOIN query_traces t ON t.chat_id = c.id
                WHERE c.id=%s
            """, (chat_id,))
            return cur.fetchone()

    def delete_chat(self, chat_id: str):
        with self.connect() as c, c.cursor() as cur:
            cur.execute("DELETE FROM chat_messages WHERE id=%s", (chat_id,))

    def clear_chats(self):
        with self.connect() as c, c.cursor() as cur:
            cur.execute("DELETE FROM chat_messages")

    # ---------- jobs queue ----------
    def enqueue_job(self, *, source_root: str, relative_path: str,
                    doc_id: str | None = None, stage: str = "queued") -> str:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                SELECT id::text FROM ingestion_jobs
                WHERE source_root = %s AND relative_path = %s AND status IN ('queued', 'running')
                LIMIT 1
            """, (source_root, relative_path))
            existing = cur.fetchone()
            if existing:
                return existing["id"]
            cur.execute("""
                INSERT INTO ingestion_jobs (document_id, source_root, relative_path, stage, status)
                VALUES (%s, %s, %s, %s, 'queued') RETURNING id::text
            """, (doc_id, source_root, relative_path, stage))
            return cur.fetchone()["id"]

    def oldest_queued_age_seconds(self) -> float | None:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                SELECT extract(epoch FROM now() - min(created_at)) AS age
                FROM ingestion_jobs
                WHERE status = 'queued'
                  AND (next_retry_at IS NULL OR next_retry_at <= now())
            """)
            row = cur.fetchone()
            return float(row["age"]) if row and row["age"] is not None else None

    def claim_next_job(self) -> dict | None:
        with self.transaction() as c, c.cursor() as cur:
            cur.execute("""
                SELECT id::text, document_id::text, source_root, relative_path, stage, attempts
                FROM ingestion_jobs
                WHERE status = 'queued'
                  AND (next_retry_at IS NULL OR next_retry_at <= now())
                ORDER BY created_at ASC
                FOR UPDATE SKIP LOCKED
                LIMIT 1
            """)
            row = cur.fetchone()
            if not row:
                return None
            cur.execute("""
                UPDATE ingestion_jobs
                SET status = 'running', stage = 'starting', updated_at = now()
                WHERE id = %s
            """, (row["id"],))
            return row

    def job(self, job_id, doc_id, stage, status, error=None,
            source_root: str | None = None, relative_path: str | None = None,
            attempt_id: str | None = None):
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                INSERT INTO ingestion_jobs (id, document_id, source_root, relative_path, stage, status, last_error, attempt_id)
                VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s)
                ON CONFLICT (id) DO UPDATE SET
                  document_id = COALESCE(EXCLUDED.document_id, ingestion_jobs.document_id),
                  source_root = COALESCE(NULLIF(EXCLUDED.source_root, ''), ingestion_jobs.source_root),
                  relative_path = COALESCE(NULLIF(EXCLUDED.relative_path, ''), ingestion_jobs.relative_path),
                  stage = EXCLUDED.stage,
                  status = EXCLUDED.status,
                  attempts = CASE WHEN EXCLUDED.status = 'failed' THEN ingestion_jobs.attempts + 1 ELSE ingestion_jobs.attempts END,
                  updated_at = now(),
                  last_error = EXCLUDED.last_error,
                  attempt_id = COALESCE(EXCLUDED.attempt_id, ingestion_jobs.attempt_id)
            """, (job_id, doc_id, source_root, relative_path, stage, status,
                  json.dumps(error, ensure_ascii=False) if error else None, attempt_id))

    def retry_job(self, job_id: str) -> bool:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                UPDATE ingestion_jobs
                SET status = 'queued', stage = 'queued', next_retry_at = NULL, updated_at = now()
                WHERE id = %s AND status = 'failed'
                  AND relative_path IS NOT NULL AND relative_path <> ''
                RETURNING id
            """, (job_id,))
            return cur.fetchone() is not None

    def schedule_auto_retry(self, job_id: str, max_attempts: int = 3) -> bool:
        """Failed job -> queued with exponential backoff (60/300/900s)
        while attempts remain.  Checkpoint resume for bulk import:
        completed documents are never re-done (SHA dedup + embedding
        cache), only the failed file is retried."""
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                UPDATE ingestion_jobs
                SET status = 'queued', stage = 'auto_retry',
                    next_retry_at = now() + (CASE
                        WHEN attempts <= 1 THEN interval '60 seconds'
                        WHEN attempts = 2 THEN interval '300 seconds'
                        ELSE interval '900 seconds' END),
                    updated_at = now()
                WHERE id = %s AND status = 'failed' AND attempts <= %s
                RETURNING id
            """, (job_id, max_attempts))
            return cur.fetchone() is not None

    def recover_stale_jobs(self, stale_minutes: int = 10) -> int:
        """Interrupted 'running' jobs (crash/restart mid-import) are
        automatically requeued for checkpoint resume while attempts
        remain; exhausted ones become failed/retryable manually."""
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                UPDATE ingestion_jobs
                SET status = CASE WHEN attempts < 3 THEN 'queued' ELSE 'failed' END,
                    stage = 'interrupted_resume',
                    attempts = attempts + 1,
                    next_retry_at = NULL,
                    last_error = '{"message": "上次进程退出时任务未完成，已自动续跑"}'::jsonb,
                    updated_at = now()
                WHERE status = 'running'
                  AND updated_at < now() - (%s || ' minutes')::interval
            """, (str(stale_minutes),))
            return cur.rowcount

    def list_jobs(self, limit: int = 80, offset: int = 0, status: str = "") -> dict:
        where = "WHERE j.status = %s" if status else ""
        params = (status, limit, offset) if status else (limit, offset)
        with self.connect() as c, c.cursor() as cur:
            cur.execute(f"""
                SELECT j.id::text, j.document_id::text, j.source_root, j.relative_path,
                       j.stage, j.status, j.attempts, j.attempt_id::text, j.last_error, j.created_at, j.updated_at,
                       d.file_name
                FROM ingestion_jobs j
                LEFT JOIN documents d ON d.id = j.document_id
                {where}
                ORDER BY j.updated_at DESC
                LIMIT %s OFFSET %s
            """, params)
            jobs = cur.fetchall()
            cur.execute("""
                SELECT
                  count(*) FILTER (WHERE status = 'queued') AS queued,
                  count(*) FILTER (WHERE status = 'running') AS running,
                  count(*) FILTER (WHERE status = 'done') AS done,
                  count(*) FILTER (WHERE status = 'failed') AS failed
                FROM ingestion_jobs
            """)
            counts = cur.fetchone()
        total = sum(int(counts[k] or 0) for k in ("queued", "running", "done", "failed"))
        return {"jobs": jobs, "counts": counts, "total": int(counts[status] or 0) if status in counts else total}

# ---- stage 2 methods appended to Store via monkeypatch-free subclass hook ----
def _s2_record_step(self, parse_run_id, stage, status, duration_ms=None,
                    error_category=None, detail=None, started_at=None,
                    finished_at=None):
    with self.connect() as c, c.cursor() as cur:
        cur.execute("""INSERT INTO parse_run_steps
          (parse_run_id, stage, status, started_at, finished_at, duration_ms,
           error_category, detail)
          VALUES (%s,%s,%s,COALESCE(%s,now()),COALESCE(%s,now()),%s,%s,%s::jsonb)""",
          (parse_run_id, stage, status, started_at, finished_at, duration_ms,
           error_category, json.dumps(detail or {}, ensure_ascii=False)))

def _s2_record_artifact(self, parse_run_id, kind, uri=None, detail=None):
    with self.connect() as c, c.cursor() as cur:
        cur.execute("""INSERT INTO parse_run_artifacts (parse_run_id, kind, uri, detail)
          VALUES (%s,%s,%s,%s::jsonb)""",
          (parse_run_id, kind, uri, json.dumps(detail or {}, ensure_ascii=False)))

def _s2_record_blocks(self, document_id, version_id, parse_run_id, attempt_id,
                      blocks, mappings):
    """Insert content_blocks + chunk_block_mappings (idempotent by PK)."""
    with self.connect() as c, c.cursor() as cur:
        cur.executemany("""INSERT INTO content_blocks
              (block_id, document_id, document_version_id, parse_run_id, attempt_id,
               ordinal, block_type, structural_locator, content_hash, text_content, char_count)
              VALUES (%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s)
              ON CONFLICT (block_id) DO UPDATE SET parse_run_id=EXCLUDED.parse_run_id,
                attempt_id=EXCLUDED.attempt_id""",
              [(b["block_id"], document_id, version_id, parse_run_id, attempt_id,
               b["ordinal"], b["block_type"],
               json.dumps(b["structural_locator"], ensure_ascii=False),
               b["content_hash"], b["text_content"], b["char_count"])
               for b in blocks])
        cur.executemany("""INSERT INTO chunk_block_mappings
              (chunk_id, block_id, source_start, source_end, chunk_start, chunk_end,
               mapping_type, attempt_id) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
              ON CONFLICT DO NOTHING""",
              [(m["chunk_id"], m["block_id"], m["source_start"], m["source_end"],
               m["chunk_start"], m["chunk_end"], m.get("mapping_type", "direct"), attempt_id)
               for m in mappings])
    return {"blocks": len(blocks), "mappings": len(mappings)}

def _s2_set_parse_coverage(self, parse_run_id, coverage, error_category=None, job_id=None):
    with self.connect() as c, c.cursor() as cur:
        cur.execute("""UPDATE parse_runs SET coverage=%s::jsonb,
          error_category=COALESCE(%s, error_category), job_id=COALESCE(%s, job_id)
          WHERE id=%s""",
          (json.dumps(coverage, ensure_ascii=False) if coverage is not None else None,
           error_category, job_id, parse_run_id))

def _s2_set_current_parse_run(self, version_id, parse_run_id):
    with self.connect() as c, c.cursor() as cur:
        cur.execute("UPDATE document_versions SET current_parse_run_id=%s WHERE id=%s",
                    (parse_run_id, version_id))

def _s2_document_evidence(self, doc_id):
    """M2-3: document/version status + coverage + truncations + parse history."""
    with self.connect() as c, c.cursor() as cur:
        cur.execute("SELECT * FROM documents WHERE id=%s", (doc_id,))
        doc = cur.fetchone()
        if not doc:
            return None
        cur.execute("""SELECT dv.*, pr.coverage, pr.status AS parse_status,
            pr.error_category FROM document_versions dv
          LEFT JOIN parse_runs pr ON pr.id = dv.current_parse_run_id
          WHERE dv.document_id=%s ORDER BY dv.version_no DESC""", (doc_id,))
        versions = cur.fetchall()
        cur.execute("""SELECT pr.id::text, pr.status, pr.parser_name, pr.started_at,
            pr.finished_at, pr.error_category, pr.coverage
          FROM parse_runs pr JOIN document_versions dv ON dv.id=pr.document_version_id
          WHERE dv.document_id=%s ORDER BY pr.started_at DESC LIMIT 20""", (doc_id,))
        runs = cur.fetchall()
        cur.execute("SELECT count(*) AS n FROM content_blocks WHERE document_id=%s", (doc_id,))
        nblocks = cur.fetchone()["n"]
    def derive(status):
        return {"indexed": "PARSED", "PARTIAL": "PARTIAL", "partial": "PARTIAL",
                "failed": "FAILED", "needs_ocr": "NEEDS_OCR",
                "unsupported": "UNSUPPORTED"}.get(status, "UNCLASSIFIED")
    cur_ver = next((v for v in versions if str(v["id"]) == str(doc.get("current_version_id"))), None)
    return {"document_id": str(doc["id"]), "file_name": doc["file_name"],
            "document_status": derive(doc["status"]),
            "current_version_status": derive(cur_ver["status"]) if cur_ver else "UNCLASSIFIED",
            "coverage": cur_ver.get("coverage") if cur_ver else None,
            "block_count": nblocks,
            "versions": [{**{k: str(v[k]) if k in ("id", "document_id", "current_parse_run_id") else v[k]
                             for k in v}} for v in versions],
            "parse_runs": runs}

def _sanitize_trace(trace: dict) -> dict:
    """Secret denylist gate (spec supplement): nothing secret-named or
    secret-shaped reaches Trace storage, whatever the caller passed.
    Allowlist-first redaction lives in retrieval.trace_capture."""
    from ..retrieval.trace_capture import redact_sensitive, scrub_secret_values
    from ..config import get_security_config
    from ..llm import redact_text
    trace = dict(trace)
    summary = {"redacted_count": 0, "redacted_fields": []}
    # M5-4a: Trace must not store sensitive plaintext. Secret scrub plus
    # PII/terms redaction on the question and evidence snapshot text/name
    # (hashes in the snapshot still pin the original evidence).
    terms = get_security_config().get("redact_terms") or ()
    q, n = scrub_secret_values(trace.get("question") or "")
    q, n2 = redact_text(q, terms)
    trace["question"] = q
    if n + n2:
        summary["redacted_count"] += n + n2
        summary["redacted_fields"].append("question<value-pattern>")
    for key in ("plan", "retrieval", "security_audit", "model_params",
                "execution", "chat_verification"):
        if trace.get(key) is not None:
            trace[key], sub = redact_sensitive(trace[key])
            summary["redacted_count"] += sub["redacted_count"]
            summary["redacted_fields"].extend(sub["redacted_fields"])
    snap = []
    for entry in trace.get("evidence_snapshot") or []:
        entry = dict(entry) if isinstance(entry, dict) else entry
        if isinstance(entry, dict):
            for field_name in ("text_snapshot", "file_name"):
                if entry.get(field_name):
                    v, n = redact_text(str(entry[field_name]), terms)
                    entry[field_name] = v
                    if n:
                        summary["redacted_count"] += n
                        summary["redacted_fields"].append(
                            f"evidence_snapshot.{field_name}<pii>")
        snap.append(entry)
    # M5-1: fact quotes/raw lines are evidence-derived text; same PII
    # redaction as the snapshot before Trace storage (quote/source hashes
    # still pin the original). Validation status/errors are untouched.
    fa = trace.get("fact_assessment")
    if isinstance(fa, dict):
        import copy as _copy
        fa = _copy.deepcopy(fa)
        def _redact_field(obj, key):
            if isinstance(obj, dict) and obj.get(key):
                v, n = redact_text(str(obj[key]), terms)
                if n:
                    obj[key] = v
                    summary["redacted_count"] += n
                    summary["redacted_fields"].append(f"fact_assessment.{key}<pii>")
        for fact in fa.get("facts") or []:
            for key in ("fact_text", "raw_line", "derivation",
                        "inference_basis", "uncertainty"):
                _redact_field(fact, key)
            for chk in fact.get("quote_checks") or []:
                _redact_field(chk, "quote")
            for ref in fact.get("evidence_refs") or []:
                for span in ref.get("quote_spans") or []:
                    _redact_field(span, "text")
        fa, sub = redact_sensitive(fa)
        summary["redacted_count"] += sub["redacted_count"]
        summary["redacted_fields"].extend(sub["redacted_fields"])
        trace["fact_assessment"] = fa
    clean_snap, sub = redact_sensitive(snap)
    trace["evidence_snapshot"] = clean_snap
    summary["redacted_count"] += sub["redacted_count"]
    summary["redacted_fields"].extend(sub["redacted_fields"])
    trace["secret_redaction"] = summary if summary["redacted_count"] else None
    return trace


def _s2_save_trace(self, trace: dict) -> str:
    # M4-0 T1: trace + retrieval execution + layer snapshots land in one
    # transaction, so a trace never points at a half-written execution.
    trace = _sanitize_trace(trace)
    with self.transaction() as c, c.cursor() as cur:
        cur.execute("""INSERT INTO query_traces
          (request_id, chat_id, kind, question, status, index_version, collection_name,
           embedding_model, reranker_model, retrieval_config, plan, retrieval,
           evidence_snapshot, security_audit, model, model_params, finish_reason,
           truncated, error_category, error, duration_ms,
           retention_class, diagnostic_run_id, secret_redaction,
           fact_assessment)
          VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s::jsonb,%s::jsonb,
                  %s::jsonb,%s,%s::jsonb,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb)
          RETURNING trace_id::text""",
          (trace.get("request_id"), trace.get("chat_id"), trace["kind"],
           trace["question"], trace["status"], trace.get("index_version"),
           trace.get("collection_name"), trace.get("embedding_model"),
           trace.get("reranker_model"),
           json.dumps(trace.get("retrieval_config"), ensure_ascii=False) if trace.get("retrieval_config") else None,
           json.dumps(trace.get("plan"), ensure_ascii=False, default=str) if trace.get("plan") else None,
           json.dumps(trace.get("retrieval"), ensure_ascii=False, default=str) if trace.get("retrieval") else None,
           json.dumps(trace.get("evidence_snapshot") or [], ensure_ascii=False, default=str),
           json.dumps(trace.get("security_audit"), ensure_ascii=False, default=str) if trace.get("security_audit") else None,
           trace.get("model"),
           json.dumps(trace.get("model_params"), ensure_ascii=False, default=str) if trace.get("model_params") else None,
           trace.get("finish_reason"), bool(trace.get("truncated")),
           trace.get("error_category"), trace.get("error"), trace.get("duration_ms"),
           trace.get("retention_class") or "standard",
           trace.get("diagnostic_run_id"),
           json.dumps(trace.get("secret_redaction"), ensure_ascii=False)
           if trace.get("secret_redaction") else None,
           json.dumps(trace.get("fact_assessment"), ensure_ascii=False, default=str)
           if trace.get("fact_assessment") is not None else None))
        trace_id = cur.fetchone()["trace_id"]
        execution = trace.get("execution")
        if execution:
            cur.execute("""INSERT INTO retrieval_executions
              (execution_id, trace_id, index_version, started_at, finished_at,
               plan, config, capture_status, capture_error)
              VALUES (%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s,%s)""",
              (execution["execution_id"], trace_id,
               execution.get("index_version"), execution.get("started_at"),
               execution.get("finished_at"),
               json.dumps(execution.get("plan"), ensure_ascii=False, default=str) if execution.get("plan") else None,
               json.dumps(execution.get("config"), ensure_ascii=False, default=str) if execution.get("config") else None,
               execution.get("capture_status") or "PARTIAL",
               execution.get("capture_error")))
            for layer in execution.get("layers") or []:
                cur.execute("""INSERT INTO retrieval_layer_snapshots
                  (execution_id, layer_name, layer_seq, configured_top_k,
                   actual_top_k, returned_count, captured_count,
                   snapshot_status, snapshot_hash, capture_error,
                   upstream_layer, input_set_hash, executed_at,
                   candidates, detail)
                  VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb)""",
                  (execution["execution_id"], layer["layer_name"],
                   layer["layer_seq"], layer.get("configured_top_k"),
                   layer.get("actual_top_k"), layer["returned_count"],
                   layer["captured_count"], layer["snapshot_status"],
                   layer.get("snapshot_hash"), layer.get("capture_error"),
                   layer.get("upstream_layer"), layer.get("input_set_hash"),
                   layer.get("executed_at"),
                   json.dumps(layer.get("candidates") or [],
                              ensure_ascii=False, default=str),
                   json.dumps(layer.get("detail") or {},
                              ensure_ascii=False, default=str)))
        verification = trace.get("chat_verification")
        if verification:
            llm_v = verification.get("llm") or {}
            final_req = llm_v.get("final_request") or {}
            cur.execute("""INSERT INTO chat_send_verifications
              (trace_id, execution_id, verification_status,
               provider_receipt_status, serialization_hash_version, model,
               request_bytes, request_sha256, finish_reason, usage, detail)
              VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb)""",
              (trace_id,
               (execution or {}).get("execution_id"),
               llm_v.get("verification_status") or "UNKNOWN",
               llm_v.get("provider_receipt_status")
               or "PROVIDER_RECEIPT_UNVERIFIED",
               llm_v.get("serialization_hash_version"),
               verification.get("model"),
               final_req.get("request_bytes"),
               final_req.get("request_sha256"),
               llm_v.get("finish_reason"),
               json.dumps(llm_v.get("usage"), ensure_ascii=False,
                          default=str) if llm_v.get("usage") else None,
               json.dumps(verification, ensure_ascii=False, default=str)))
        return trace_id

def _s2_get_trace(self, trace_id):
    with self.connect() as c, c.cursor() as cur:
        cur.execute("SELECT * FROM query_traces WHERE trace_id=%s", (trace_id,))
        row = cur.fetchone()
        if not row:
            return None
        # M4-0 T1: attach execution + layers when present. Old traces have
        # none; a rolled-back schema reports the lookup error explicitly.
        row["retrieval_execution"] = None
        row["retrieval_layers"] = []
        try:
            cur.execute("""SELECT execution_id::text, trace_id::text,
                index_version, started_at, finished_at, plan, config,
                capture_status, capture_error, created_at
                FROM retrieval_executions WHERE trace_id=%s
                ORDER BY created_at DESC LIMIT 1""", (trace_id,))
            execution = cur.fetchone()
            if execution:
                for k in ("started_at", "finished_at", "created_at"):
                    if execution.get(k) is not None:
                        execution[k] = str(execution[k])
                row["retrieval_execution"] = execution
                cur.execute("""SELECT layer_name, layer_seq,
                    configured_top_k, actual_top_k, returned_count,
                    captured_count, snapshot_status, snapshot_hash,
                    capture_error, upstream_layer, input_set_hash,
                    executed_at, candidates, detail
                    FROM retrieval_layer_snapshots
                    WHERE execution_id=%s ORDER BY layer_seq""",
                    (execution["execution_id"],))
                layers = cur.fetchall()
                for layer in layers:
                    if layer.get("executed_at") is not None:
                        layer["executed_at"] = str(layer["executed_at"])
                row["retrieval_layers"] = layers
        except Exception as exc:  # noqa: BLE001 - surfaced, not silent
            row["retrieval_layers_error"] = f"{type(exc).__name__}: {exc}"
        # M4-0 T2: attach chat send verification when present.
        row["chat_verification"] = None
        try:
            cur.execute("""SELECT verification_status,
                provider_receipt_status, serialization_hash_version, model,
                request_bytes, request_sha256, finish_reason, usage, detail,
                execution_id::text AS execution_id, created_at
                FROM chat_send_verifications WHERE trace_id=%s""",
                (trace_id,))
            verification = cur.fetchone()
            if verification:
                if verification.get("created_at") is not None:
                    verification["created_at"] = str(
                        verification["created_at"])
                row["chat_verification"] = verification
        except Exception as exc:  # noqa: BLE001 - surfaced, not silent
            row["chat_verification_error"] = f"{type(exc).__name__}: {exc}"
        return row

Store.record_step = _s2_record_step
Store.record_artifact = _s2_record_artifact
Store.record_blocks = _s2_record_blocks
Store.set_parse_coverage = _s2_set_parse_coverage
Store.set_current_parse_run = _s2_set_current_parse_run
Store.document_evidence = _s2_document_evidence
Store.save_trace = _s2_save_trace
Store.get_trace = _s2_get_trace

# ---- M4-P embedding cache ----
def _m4p_cache_get(self, hashes, model_version, config_version):
    if not hashes:
        return {}
    with self.connect() as c, c.cursor() as cur:
        cur.execute("""SELECT content_hash, vector FROM embedding_cache
          WHERE content_hash = ANY(%s) AND model_version=%s
            AND config_version=%s""",
          (list(hashes), model_version, config_version))
        return {r["content_hash"]: r["vector"] for r in cur.fetchall()}

def _m4p_cache_put(self, items, model_version, config_version):
    if not items:
        return
    with self.connect() as c, c.cursor() as cur:
        cur.executemany("""INSERT INTO embedding_cache
          (content_hash, model_version, config_version, vector)
          VALUES (%s,%s,%s,%s::jsonb)
          ON CONFLICT (content_hash, model_version, config_version)
          DO NOTHING""",
          [(h, model_version, config_version, json.dumps(v)) for h, v in items])

Store.embedding_cache_get = _m4p_cache_get
Store.embedding_cache_put = _m4p_cache_put

# ---- M4-P bulk inserts ----
def _m4p_insert_chunks_bulk(self, rows, index_version="v1", attempt_id=None):
    """rows: list of (unit_id, chunk_index, char_start, char_end, point_id).
    Returns {(unit_id, chunk_index): chunk_id}."""
    out = {}
    if not rows:
        return out
    with self.connect() as c, c.cursor() as cur:
        cur.executemany("""INSERT INTO content_chunks
          (unit_id, chunk_index, char_start, char_end, point_id,
           index_version, attempt_id)
          VALUES (%s,%s,%s,%s,%s,%s,%s)
          ON CONFLICT (unit_id, chunk_index, index_version) DO UPDATE SET
            char_start = EXCLUDED.char_start,
            char_end = EXCLUDED.char_end,
            point_id = EXCLUDED.point_id,
            attempt_id = EXCLUDED.attempt_id""",
          [(u, ci, cs, ce, pid, index_version, attempt_id)
           for (u, ci, cs, ce, pid) in rows])
        cur.execute("""SELECT id::text AS id, unit_id::text AS unit_id,
            chunk_index FROM content_chunks
          WHERE attempt_id=%s AND index_version=%s""",
          (attempt_id, index_version))
        for r in cur.fetchall():
            out[(r["unit_id"], r["chunk_index"])] = r["id"]
    return out

Store.insert_chunks_bulk = _m4p_insert_chunks_bulk

def _m4p_set_state_ts(self, version_id, column):
    assert column in ("parsed_at", "text_searchable_at", "vector_searchable_at")
    with self.connect() as c, c.cursor() as cur:
        cur.execute(f"UPDATE document_versions SET {column}=now() WHERE id=%s",
                    (version_id,))

Store.set_state_timestamp = _m4p_set_state_ts
