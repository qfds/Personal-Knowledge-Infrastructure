-- M4-0 T1 rollback: drop layer trace tables + retention marking columns
-- (additive change; query_traces rows remain readable by old code).
DROP TABLE IF EXISTS trace_retention_log;
DROP TABLE IF EXISTS retrieval_layer_snapshots;
DROP TABLE IF EXISTS retrieval_executions;
ALTER TABLE query_traces DROP COLUMN IF EXISTS secret_redaction;
ALTER TABLE query_traces DROP COLUMN IF EXISTS diagnostic_run_id;
ALTER TABLE query_traces DROP COLUMN IF EXISTS retention_class;
