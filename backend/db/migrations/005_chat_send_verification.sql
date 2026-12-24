-- M4-0 T2: chat send verification (additive).
-- Four states: Final selected / prompt serialization / HTTP send boundary /
-- provider usage+finish_reason. Digests and counts only, never plaintext.
-- Rollback: 005_chat_send_verification_rollback.sql

CREATE TABLE IF NOT EXISTS chat_send_verifications (
  verification_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  trace_id UUID NOT NULL UNIQUE
    REFERENCES query_traces(trace_id) ON DELETE CASCADE,
  execution_id UUID,
  verification_status TEXT NOT NULL,
  provider_receipt_status TEXT NOT NULL
    DEFAULT 'PROVIDER_RECEIPT_UNVERIFIED',
  serialization_hash_version TEXT,
  model TEXT,
  request_bytes INT,
  request_sha256 TEXT,
  finish_reason TEXT,
  usage JSONB,
  detail JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_csv_execution
  ON chat_send_verifications(execution_id);
