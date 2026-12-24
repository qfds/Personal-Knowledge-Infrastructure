-- KnowBase Schema (V1.1 — aligned with Design Doc V1.0 Appendix A)
-- Source of truth in PostgreSQL; Qdrant holds rebuildable search vectors.
-- Safe to run repeatedly on existing V1 databases (uses IF NOT EXISTS & ALTER ADD COLUMN IF NOT EXISTS).

CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS source_roots (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  name TEXT NOT NULL UNIQUE,
  root_path TEXT NOT NULL,
  volume_serial TEXT,
  source_type TEXT NOT NULL DEFAULT 'local_ssd',
  available BOOLEAN NOT NULL DEFAULT TRUE,
  last_scan_at TIMESTAMPTZ,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS documents (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  source_root TEXT NOT NULL DEFAULT 'LOCAL_D',
  source_root_id UUID REFERENCES source_roots(id),
  relative_path TEXT NOT NULL,
  file_name TEXT NOT NULL,
  extension TEXT,
  mime_type TEXT,
  file_size BIGINT,
  sha256 CHAR(64),
  current_version_id UUID,
  sensitivity TEXT NOT NULL DEFAULT 'L2',
  status TEXT NOT NULL DEFAULT 'discovered',
  modified_at TIMESTAMPTZ,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE(source_root, relative_path)
);

ALTER TABLE documents ADD COLUMN IF NOT EXISTS source_root_id UUID REFERENCES source_roots(id);
ALTER TABLE documents ADD COLUMN IF NOT EXISTS current_version_id UUID;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS modified_at TIMESTAMPTZ;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT now();

CREATE TABLE IF NOT EXISTS document_versions (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  version_no INT NOT NULL DEFAULT 1,
  sha256 CHAR(64) NOT NULL,
  file_size BIGINT,
  modified_at TIMESTAMPTZ,
  status TEXT NOT NULL DEFAULT 'discovered',
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE(document_id, sha256),
  UNIQUE(document_id, version_no)
);
CREATE INDEX IF NOT EXISTS ix_versions_sha256 ON document_versions(sha256);
CREATE INDEX IF NOT EXISTS ix_versions_doc ON document_versions(document_id);

CREATE TABLE IF NOT EXISTS parse_runs (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  document_version_id UUID NOT NULL REFERENCES document_versions(id) ON DELETE CASCADE,
  parser_name TEXT NOT NULL,
  parser_version TEXT NOT NULL,
  status TEXT NOT NULL,
  artifact_uri TEXT,
  started_at TIMESTAMPTZ DEFAULT now(),
  finished_at TIMESTAMPTZ,
  error JSONB
);
CREATE INDEX IF NOT EXISTS ix_parse_runs_ver ON parse_runs(document_version_id);

CREATE TABLE IF NOT EXISTS content_units (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  document_version_id UUID REFERENCES document_versions(id) ON DELETE CASCADE,
  parent_id UUID REFERENCES content_units(id) ON DELETE CASCADE,
  unit_type TEXT NOT NULL,
  ordinal INT NOT NULL DEFAULT 0,
  title TEXT,
  text_content TEXT,
  search_text TEXT,
  page_no INT,
  slide_no INT,
  sheet_name TEXT,
  section TEXT,
  cell_range TEXT,
  metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
  content_hash CHAR(64)
);

ALTER TABLE content_units ADD COLUMN IF NOT EXISTS document_version_id UUID REFERENCES document_versions(id) ON DELETE CASCADE;
ALTER TABLE content_units ADD COLUMN IF NOT EXISTS slide_no INT;
ALTER TABLE content_units ADD COLUMN IF NOT EXISTS sheet_name TEXT;

CREATE INDEX IF NOT EXISTS ix_cu_doc ON content_units(document_id);
CREATE INDEX IF NOT EXISTS ix_cu_parent ON content_units(parent_id);
CREATE INDEX IF NOT EXISTS ix_cu_ver ON content_units(document_version_id);
CREATE INDEX IF NOT EXISTS ix_cu_search ON content_units USING GIN (to_tsvector('simple', coalesce(search_text,'')));

CREATE TABLE IF NOT EXISTS tabular_objects (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  document_version_id UUID REFERENCES document_versions(id) ON DELETE CASCADE,
  content_unit_id UUID REFERENCES content_units(id) ON DELETE SET NULL,
  sheet_name TEXT,
  table_name TEXT,
  cell_range TEXT,
  columns_json JSONB NOT NULL DEFAULT '[]'::jsonb,
  rows_json JSONB NOT NULL DEFAULT '[]'::jsonb,
  formulas_json JSONB NOT NULL DEFAULT '[]'::jsonb,
  data_artifact_uri TEXT,
  description TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER TABLE tabular_objects ADD COLUMN IF NOT EXISTS document_version_id UUID REFERENCES document_versions(id) ON DELETE CASCADE;
ALTER TABLE tabular_objects ADD COLUMN IF NOT EXISTS formulas_json JSONB NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE tabular_objects ADD COLUMN IF NOT EXISTS data_artifact_uri TEXT;

CREATE INDEX IF NOT EXISTS ix_tab_doc ON tabular_objects(document_id);

CREATE TABLE IF NOT EXISTS email_messages (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  document_version_id UUID REFERENCES document_versions(id) ON DELETE CASCADE,
  message_id TEXT,
  thread_key TEXT,
  sender TEXT,
  recipients TEXT,
  cc TEXT,
  subject TEXT,
  sent_at TEXT,
  in_reply_to TEXT,
  attachments_json JSONB NOT NULL DEFAULT '[]'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_email_doc ON email_messages(document_id);
CREATE INDEX IF NOT EXISTS ix_email_thread ON email_messages(thread_key);

CREATE TABLE IF NOT EXISTS ingestion_jobs (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  source_root_id UUID REFERENCES source_roots(id) ON DELETE SET NULL,
  document_id UUID REFERENCES documents(id) ON DELETE CASCADE,
  document_version_id UUID REFERENCES document_versions(id) ON DELETE SET NULL,
  relative_path TEXT,
  source_root TEXT,
  stage TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'queued',
  attempts INT NOT NULL DEFAULT 0,
  next_retry_at TIMESTAMPTZ,
  last_error JSONB,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS source_root_id UUID REFERENCES source_roots(id) ON DELETE SET NULL;
ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS document_version_id UUID REFERENCES document_versions(id) ON DELETE SET NULL;
ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS relative_path TEXT;
ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS source_root TEXT;

CREATE INDEX IF NOT EXISTS ix_jobs_status ON ingestion_jobs(status, next_retry_at);
CREATE INDEX IF NOT EXISTS ix_jobs_doc ON ingestion_jobs(document_id);

CREATE TABLE IF NOT EXISTS chat_messages (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  question TEXT NOT NULL,
  answer TEXT,
  evidence JSONB NOT NULL DEFAULT '[]'::jsonb,
  model TEXT,
  security_mode TEXT DEFAULT 'standard',
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS security_mode TEXT DEFAULT 'standard';
