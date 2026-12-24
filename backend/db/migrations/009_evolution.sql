-- KnowBase v3 evolution layer (spec v3 §12): recipes, feedback,
-- execution logs, generation tasks, evaluations, evolution knowledge.
-- Additive only; idempotent (CREATE TABLE/INDEX IF NOT EXISTS), safe to
-- re-run.  Baseline recipe registration + KB seed happen in
-- backend/app/evolution.py ensure_evolution_tables() (also idempotent).
-- Backup before applying on production; rollback:
-- 009_evolution_rollback.sql (drops only these six tables).
CREATE TABLE IF NOT EXISTS recipes (
  recipe_id TEXT NOT NULL,
  version TEXT NOT NULL,
  name TEXT NOT NULL,
  lifecycle TEXT NOT NULL DEFAULT 'EXPERIMENTAL',
  runtime_status TEXT NOT NULL DEFAULT 'AVAILABLE',
  origin TEXT NOT NULL DEFAULT 'builtin',
  parent_recipe_id TEXT,
  parent_version TEXT,
  question_types JSONB NOT NULL DEFAULT '["*"]'::jsonb,
  components JSONB NOT NULL DEFAULT '[]'::jsonb,
  config JSONB NOT NULL DEFAULT '{}'::jsonb,
  manifest JSONB NOT NULL DEFAULT '{}'::jsonb,
  package_path TEXT,
  package_sha256 TEXT,
  validator_result JSONB,
  is_default BOOLEAN NOT NULL DEFAULT FALSE,
  previous_default_recipe_id TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  PRIMARY KEY (recipe_id, version)
);
CREATE TABLE IF NOT EXISTS recipe_feedback (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  trace_id UUID NOT NULL UNIQUE,
  chat_id UUID,
  recipe_id TEXT,
  recipe_version TEXT,
  question_type TEXT,
  index_version TEXT,
  answer_model TEXT,
  satisfaction INT,
  factual TEXT,
  evidence TEXT,
  reason TEXT,
  comment TEXT,
  binding_source TEXT NOT NULL DEFAULT 'execution_log',
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_recipe_feedback_recipe
  ON recipe_feedback(recipe_id, recipe_version, question_type, created_at DESC);
CREATE TABLE IF NOT EXISTS recipe_execution_logs (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  trace_id UUID,
  request_id TEXT,
  kind TEXT,
  recipe_id TEXT NOT NULL,
  recipe_version TEXT NOT NULL,
  question_type TEXT,
  index_version TEXT,
  answer_model TEXT,
  selection_mode TEXT NOT NULL DEFAULT 'default',
  status TEXT,
  duration_ms INT,
  evidence_count INT,
  fallback_used BOOLEAN NOT NULL DEFAULT FALSE,
  snapshot JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_recipe_exec_recipe
  ON recipe_execution_logs(recipe_id, recipe_version, question_type, created_at DESC);
CREATE INDEX IF NOT EXISTS ix_recipe_exec_trace
  ON recipe_execution_logs(trace_id);
CREATE TABLE IF NOT EXISTS recipe_generation_tasks (
  task_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  idempotency_key TEXT NOT NULL UNIQUE,
  status TEXT NOT NULL DEFAULT 'pending',
  source_recipe_id TEXT,
  source_version TEXT,
  candidate_recipe_id TEXT,
  candidate_version TEXT,
  diagnosis JSONB,
  variant JSONB,
  generator_model TEXT,
  prompt_version TEXT,
  validator_result JSONB,
  package_path TEXT,
  package_sha256 TEXT,
  error TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_recipe_gen_status
  ON recipe_generation_tasks(status, created_at DESC);
CREATE TABLE IF NOT EXISTS recipe_evaluations (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  recipe_id TEXT NOT NULL,
  recipe_version TEXT NOT NULL,
  baseline_recipe_id TEXT,
  baseline_version TEXT,
  kind TEXT NOT NULL,
  conclusion_tier INT NOT NULL DEFAULT 3,
  sample_size INT NOT NULL DEFAULT 0,
  report JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_recipe_eval_recipe
  ON recipe_evaluations(recipe_id, recipe_version, created_at DESC);
CREATE TABLE IF NOT EXISTS evolution_knowledge (
  slug TEXT PRIMARY KEY,
  entry_type TEXT NOT NULL DEFAULT 'experiment',
  title TEXT NOT NULL,
  hypothesis TEXT,
  method TEXT,
  changed TEXT,
  environment TEXT,
  observed_result TEXT,
  improvements JSONB NOT NULL DEFAULT '[]'::jsonb,
  degradations JSONB NOT NULL DEFAULT '[]'::jsonb,
  failure_causes JSONB NOT NULL DEFAULT '[]'::jsonb,
  applicability TEXT,
  credibility TEXT,
  detail JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
