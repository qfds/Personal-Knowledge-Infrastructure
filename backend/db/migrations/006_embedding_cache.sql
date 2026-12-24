-- M4-P: embedding cache. Additive only.
CREATE TABLE IF NOT EXISTS embedding_cache (
  content_hash CHAR(64) NOT NULL,
  model_version TEXT NOT NULL,
  config_version TEXT NOT NULL,
  vector JSONB NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  PRIMARY KEY (content_hash, model_version, config_version));
