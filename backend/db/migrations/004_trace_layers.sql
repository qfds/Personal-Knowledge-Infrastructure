-- M4-0 T1: retrieval layer trace snapshots (additive).
-- One real query execution -> six layer snapshots (dense/bm25/rrf/pool/
-- rerank/diversify_final). Candidates store unit_id/score/rank only,
-- no text, no fixed-length truncation: JSONB sized by actual returned_count.
-- Rollback: 004_trace_layers_rollback.sql

CREATE TABLE IF NOT EXISTS retrieval_executions (
  execution_id UUID PRIMARY KEY,
  trace_id UUID NOT NULL REFERENCES query_traces(trace_id) ON DELETE CASCADE,
  index_version TEXT,
  started_at TIMESTAMPTZ,
  finished_at TIMESTAMPTZ,
  plan JSONB,
  config JSONB,
  capture_status TEXT NOT NULL DEFAULT 'PARTIAL'
    CHECK (capture_status IN ('COMPLETE','PARTIAL','FAILED')),
  capture_error TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_re_trace ON retrieval_executions(trace_id);

CREATE TABLE IF NOT EXISTS retrieval_layer_snapshots (
  snapshot_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  execution_id UUID NOT NULL
    REFERENCES retrieval_executions(execution_id) ON DELETE CASCADE,
  layer_name TEXT NOT NULL,
  layer_seq INT NOT NULL,
  configured_top_k INT,
  actual_top_k INT,
  returned_count INT NOT NULL,
  captured_count INT NOT NULL,
  snapshot_status TEXT NOT NULL
    CHECK (snapshot_status IN ('COMPLETE','PARTIAL','FAILED')),
  snapshot_hash TEXT,
  capture_error TEXT,
  upstream_layer TEXT,
  input_set_hash TEXT,
  executed_at TIMESTAMPTZ,
  candidates JSONB NOT NULL DEFAULT '[]'::jsonb,
  detail JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (execution_id, layer_name),
  CHECK (snapshot_status <> 'COMPLETE' OR captured_count = returned_count),
  CHECK (captured_count <= returned_count)
);
CREATE INDEX IF NOT EXISTS ix_rls_execution
  ON retrieval_layer_snapshots(execution_id, layer_seq);

-- Retention marking (spec supplement): formal diagnostic traces are
-- explicitly labelled and excluded from rolling cleanup.
ALTER TABLE query_traces ADD COLUMN IF NOT EXISTS retention_class TEXT
  NOT NULL DEFAULT 'standard'
  CHECK (retention_class IN ('standard','formal_diagnostic'));
ALTER TABLE query_traces ADD COLUMN IF NOT EXISTS diagnostic_run_id TEXT;
ALTER TABLE query_traces ADD COLUMN IF NOT EXISTS secret_redaction JSONB;
CREATE INDEX IF NOT EXISTS ix_qt_retention
  ON query_traces(retention_class, created_at);

CREATE TABLE IF NOT EXISTS trace_retention_log (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  action TEXT NOT NULL,
  manifest_path TEXT,
  delete_count INT NOT NULL DEFAULT 0,
  detail JSONB,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
