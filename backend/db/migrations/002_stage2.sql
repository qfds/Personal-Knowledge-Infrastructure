-- Stage 2 (M2-1/M2-2): parse evidence layer + query trace. Additive only.
ALTER TABLE parse_runs ADD COLUMN IF NOT EXISTS job_id UUID;
ALTER TABLE parse_runs ADD COLUMN IF NOT EXISTS coverage JSONB;
ALTER TABLE parse_runs ADD COLUMN IF NOT EXISTS error_category TEXT;
ALTER TABLE document_versions ADD COLUMN IF NOT EXISTS current_parse_run_id UUID;
ALTER TABLE document_versions ADD COLUMN IF NOT EXISTS content_time TIMESTAMPTZ;
CREATE TABLE IF NOT EXISTS parse_run_steps (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  parse_run_id UUID NOT NULL REFERENCES parse_runs(id) ON DELETE CASCADE,
  stage TEXT NOT NULL, status TEXT NOT NULL,
  started_at TIMESTAMPTZ NOT NULL DEFAULT now(), finished_at TIMESTAMPTZ,
  duration_ms INT, error_category TEXT, detail JSONB NOT NULL DEFAULT '{}'::jsonb);
CREATE INDEX IF NOT EXISTS ix_prs_run ON parse_run_steps(parse_run_id);
CREATE TABLE IF NOT EXISTS parse_run_artifacts (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  parse_run_id UUID NOT NULL REFERENCES parse_runs(id) ON DELETE CASCADE,
  kind TEXT NOT NULL, uri TEXT, detail JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS content_blocks (
  block_id TEXT PRIMARY KEY,
  document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  document_version_id UUID NOT NULL REFERENCES document_versions(id) ON DELETE CASCADE,
  parse_run_id UUID REFERENCES parse_runs(id) ON DELETE SET NULL,
  attempt_id UUID,
  ordinal INT NOT NULL, block_type TEXT NOT NULL,
  structural_locator JSONB NOT NULL, content_hash CHAR(64) NOT NULL,
  text_content TEXT NOT NULL, char_count INT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now());
CREATE INDEX IF NOT EXISTS ix_cb_ver ON content_blocks(document_version_id);
CREATE INDEX IF NOT EXISTS ix_cb_doc ON content_blocks(document_id);
CREATE TABLE IF NOT EXISTS chunk_block_mappings (
  chunk_id UUID NOT NULL REFERENCES content_chunks(id) ON DELETE CASCADE,
  block_id TEXT NOT NULL REFERENCES content_blocks(block_id) ON DELETE CASCADE,
  source_start INT NOT NULL, source_end INT NOT NULL,
  chunk_start INT NOT NULL, chunk_end INT NOT NULL,
  mapping_type TEXT NOT NULL DEFAULT 'direct', attempt_id UUID,
  PRIMARY KEY (chunk_id, block_id, source_start, chunk_start));
CREATE INDEX IF NOT EXISTS ix_cbm_block ON chunk_block_mappings(block_id);
CREATE TABLE IF NOT EXISTS query_traces (
  trace_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  request_id TEXT, chat_id UUID, kind TEXT NOT NULL,
  question TEXT NOT NULL, status TEXT NOT NULL,
  index_version TEXT, collection_name TEXT,
  embedding_model TEXT, reranker_model TEXT, retrieval_config JSONB,
  plan JSONB, retrieval JSONB, evidence_snapshot JSONB NOT NULL DEFAULT '[]'::jsonb,
  security_audit JSONB, model TEXT, model_params JSONB,
  finish_reason TEXT, truncated BOOLEAN NOT NULL DEFAULT FALSE,
  error_category TEXT, error TEXT, duration_ms INT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now());
CREATE INDEX IF NOT EXISTS ix_qt_created ON query_traces(created_at DESC);
CREATE INDEX IF NOT EXISTS ix_qt_chat ON query_traces(chat_id);
ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS trace_id UUID;
