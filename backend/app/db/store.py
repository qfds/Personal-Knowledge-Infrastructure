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
        conn = self._acquire()
        try:
            yield conn
        except psycopg.OperationalError:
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

            cur.execute("""
                UPDATE documents SET current_version_id = %s WHERE id = %s
            """, (version_id, doc_id))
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

    def clear_document_units(self, document_id: str):
        with self.connect() as c, c.cursor() as cur:
            cur.execute("DELETE FROM email_messages WHERE document_id=%s", (document_id,))
            cur.execute("DELETE FROM tabular_objects WHERE document_id=%s", (document_id,))
            cur.execute("DELETE FROM content_units WHERE document_id=%s", (document_id,))

    def delete_document(self, document_id: str) -> bool:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE id=%s RETURNING id", (document_id,))
            return cur.fetchone() is not None

    def insert_unit(self, document_id: str, unit: dict, search_text: str,
                    version_id: str | None = None, parent_id: str | None = None) -> str:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                INSERT INTO content_units
                  (document_id, document_version_id, parent_id, unit_type, ordinal, title,
                   text_content, search_text, page_no, slide_no, sheet_name, section,
                   cell_range, metadata, content_hash)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,
                        encode(digest(coalesce(%s,''),'sha256'),'hex'))
                RETURNING id::text
            """, (
                document_id, version_id, parent_id, unit["unit_type"], unit["ordinal"],
                unit.get("title"), unit.get("text_content", ""), search_text,
                unit.get("page_no"), unit.get("slide_no"), unit.get("sheet_name"),
                unit.get("section"), unit.get("cell_range"),
                json.dumps(unit.get("metadata", {}), ensure_ascii=False),
                unit.get("text_content", ""),
            ))
            return cur.fetchone()["id"]

    def insert_table(self, document_id: str, unit_id: str | None, table: dict,
                     version_id: str | None = None) -> str:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                INSERT INTO tabular_objects
                  (document_id, document_version_id, content_unit_id, table_name, sheet_name,
                   cell_range, columns_json, rows_json, formulas_json, data_artifact_uri, description)
                VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s::jsonb,%s,%s)
                RETURNING id::text
            """, (
                document_id, version_id, unit_id, table.get("table_name"), table.get("sheet_name"),
                table.get("cell_range"),
                json.dumps(table.get("columns", []), ensure_ascii=False),
                json.dumps(table.get("rows", []), ensure_ascii=False),
                json.dumps(table.get("formulas", []), ensure_ascii=False),
                table.get("data_artifact_uri"),
                table.get("description"),
            ))
            return cur.fetchone()["id"]

    def insert_email(self, document_id: str, email_meta: dict, version_id: str | None = None) -> str:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                INSERT INTO email_messages
                  (document_id, document_version_id, message_id, thread_key, sender,
                   recipients, cc, subject, sent_at, in_reply_to, attachments_json)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb)
                RETURNING id::text
            """, (
                document_id, version_id,
                email_meta.get("message_id"), email_meta.get("thread_key"),
                email_meta.get("sender"), email_meta.get("recipients"),
                email_meta.get("cc"), email_meta.get("subject"),
                email_meta.get("sent_at"), email_meta.get("in_reply_to"),
                json.dumps(email_meta.get("attachments", []), ensure_ascii=False),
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
                       d.sha256, d.status, d.sensitivity, d.file_size, d.updated_at,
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
            where.append("d.status = %s")
            params.append(status.strip())
        if extension.strip():
            ext = extension.strip().lower()
            if not ext.startswith("."):
                ext = "." + ext
            where.append("lower(d.extension) = %s")
            params.append(ext)
        if sensitivity.strip():
            where.append("d.sensitivity = %s")
            params.append(sensitivity.strip().upper())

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
                  count(*) FILTER (WHERE status = 'failed') AS failed,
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
                           d.id::text AS document_id, d.file_name, d.relative_path,
                           d.extension, d.sensitivity, d.source_root
                    FROM tabular_objects t JOIN documents d ON d.id = t.document_id
                    WHERE t.id = %s
                """, (tid,))
                row = cur.fetchone()
                if not row:
                    return None
                return {"kind": "table", **row}

        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                SELECT cu.id::text, cu.document_id::text, cu.parent_id::text, cu.unit_type,
                       cu.ordinal, cu.title, cu.text_content, cu.page_no, cu.slide_no,
                       cu.sheet_name, cu.section, cu.cell_range, cu.metadata,
                       d.file_name, d.relative_path, d.extension, d.sensitivity, d.source_root, d.sha256
                FROM content_units cu JOIN documents d ON d.id = cu.document_id
                WHERE cu.id = %s
            """, (unit_id,))
            unit = cur.fetchone()
            if not unit:
                return None
            parent = None
            if unit.get("parent_id"):
                cur.execute("""
                    SELECT id::text, unit_type, title, text_content, section
                    FROM content_units WHERE id = %s
                """, (unit["parent_id"],))
                parent = cur.fetchone()
            cur.execute("""
                SELECT id::text, unit_type, ordinal, title, text_content, page_no, slide_no, section
                FROM content_units
                WHERE document_id = %s AND ordinal BETWEEN %s AND %s
                ORDER BY ordinal
            """, (unit["document_id"], max(0, unit["ordinal"] - 2), unit["ordinal"] + 2))
            neighbors = cur.fetchall()
            return {"kind": "unit", "unit": unit, "parent": parent, "neighbors": neighbors}

    # ---------- chats ----------
    def save_chat(self, question: str, answer: str, evidence: list, model: str, security_mode: str = "standard"):
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                INSERT INTO chat_messages (question, answer, evidence, model, security_mode)
                VALUES (%s,%s,%s::jsonb,%s,%s)
            """, (question, answer, json.dumps(evidence, ensure_ascii=False), model, security_mode))

    def list_chats(self, limit: int = 100, q: str = "") -> list[dict]:
        with self.connect() as c, c.cursor() as cur:
            if q.strip():
                like = f"%{q.strip()}%"
                cur.execute("""
                    SELECT id::text, question, left(coalesce(answer,''), 200) AS answer_preview,
                           model, security_mode, created_at,
                           jsonb_array_length(evidence) AS evidence_count
                    FROM chat_messages
                    WHERE question ILIKE %s OR answer ILIKE %s
                    ORDER BY created_at DESC LIMIT %s
                """, (like, like, limit))
            else:
                cur.execute("""
                    SELECT id::text, question, left(coalesce(answer,''), 200) AS answer_preview,
                           model, security_mode, created_at,
                           jsonb_array_length(evidence) AS evidence_count
                    FROM chat_messages ORDER BY created_at DESC LIMIT %s
                """, (limit,))
            return cur.fetchall()

    def get_chat(self, chat_id: str) -> dict | None:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                SELECT id::text, question, answer, evidence, model, security_mode, created_at
                FROM chat_messages WHERE id=%s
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
            source_root: str | None = None, relative_path: str | None = None):
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                INSERT INTO ingestion_jobs (id, document_id, source_root, relative_path, stage, status, last_error)
                VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb)
                ON CONFLICT (id) DO UPDATE SET
                  document_id = COALESCE(EXCLUDED.document_id, ingestion_jobs.document_id),
                  stage = EXCLUDED.stage,
                  status = EXCLUDED.status,
                  attempts = CASE WHEN EXCLUDED.status = 'failed' THEN ingestion_jobs.attempts + 1 ELSE ingestion_jobs.attempts END,
                  updated_at = now(),
                  last_error = EXCLUDED.last_error
            """, (job_id, doc_id, source_root, relative_path, stage, status,
                  json.dumps(error, ensure_ascii=False) if error else None))

    def retry_job(self, job_id: str) -> bool:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                UPDATE ingestion_jobs
                SET status = 'queued', stage = 'queued', next_retry_at = NULL, updated_at = now()
                WHERE id = %s AND status = 'failed'
                RETURNING id
            """, (job_id,))
            return cur.fetchone() is not None

    def recover_stale_jobs(self, stale_minutes: int = 10) -> int:
        """Mark interrupted 'running' jobs from prior process crashes as failed/retryable."""
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                UPDATE ingestion_jobs
                SET status = 'failed',
                    stage = 'interrupted',
                    last_error = '{"message": "上次进程退出时任务未完成，可点击重试"}'::jsonb,
                    updated_at = now()
                WHERE status = 'running'
                  AND updated_at < now() - (%s || ' minutes')::interval
            """, (str(stale_minutes),))
            return cur.rowcount

    def list_jobs(self, limit: int = 80) -> dict:
        with self.connect() as c, c.cursor() as cur:
            cur.execute("""
                SELECT j.id::text, j.document_id::text, j.source_root, j.relative_path,
                       j.stage, j.status, j.attempts, j.last_error, j.created_at, j.updated_at,
                       d.file_name
                FROM ingestion_jobs j
                LEFT JOIN documents d ON d.id = j.document_id
                ORDER BY j.updated_at DESC
                LIMIT %s
            """, (limit,))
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
        return {"jobs": jobs, "counts": counts}
