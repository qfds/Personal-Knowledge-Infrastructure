-- M5-1 fact grading: persist the FEA fact assessment with chat + trace.
-- Additive only; rollback drops both columns.
ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS fact_assessment JSONB;
ALTER TABLE query_traces ADD COLUMN IF NOT EXISTS fact_assessment JSONB;
