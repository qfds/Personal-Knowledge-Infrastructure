-- Stage 3 M3-3: knowledge asset management data model. Additive only.
-- Spec: KnowBase stage 3.1 spec v1.0 section 4 / 4.2 / 4.3, locked
-- supplements A5 (scan scope), A6 (Asset/Document mapping), B2 (dual
-- completeness: File Accounting vs Scan Scope).
--
-- Identity separation (4.1): Asset (discovered file asset, own identity) /
-- Asset Location (every path it has occupied, history kept) /
-- Content Identity (full SHA-256 content identity) /
-- Document Version (system-recognised document content version).
-- Content duplication is NOT business identity: many Assets may share one
-- Content Identity and must not be auto-merged into one Document.
--
-- A6 mapping constraints enforced here:
--   * one Asset -> at most one Document (single nullable FK column);
--   * many Assets -> same Content Identity (no UNIQUE on that FK);
--   * many Assets need not share a Document (no UNIQUE on document_id;
--     linking copies to one Document is an explicit decision, never a
--     side effect of equal hashes);
--   * one Document -> many Document Versions (existing table);
--   * Document Version may reference a Content Identity (new nullable FK)
--     while Asset Locations keep the original paths independently.
--
-- State discipline (4.2): every manifest item / asset has exactly ONE
-- current_state (single column + CHECK enum = mutually exclusive by
-- construction); asset_state_events is the append-only history ledger
-- (failure history vs current failure stay separate).
-- Hash discipline: DUPLICATE is only representable with a full SHA-256
-- (hash_status='FULL_SHA256'); prescreen (size+mtime / sampled hash) can
-- never confirm a duplicate at the DB level.
--
-- Rollback: 003_asset_management_rollback.sql (drops only the objects
-- created here; no existing table data is touched). Backup before apply.

CREATE TABLE IF NOT EXISTS content_identities (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  hash_algo TEXT NOT NULL DEFAULT 'sha256' CHECK (hash_algo = 'sha256'),
  sha256 CHAR(64) NOT NULL UNIQUE CHECK (sha256 ~ '^[0-9a-f]{64}$'),
  file_size BIGINT CHECK (file_size IS NULL OR file_size >= 0),
  first_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  last_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS inventory_runs (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  -- A5: scan scope must be definable and reproducible.
  root_path TEXT NOT NULL,
  rules_version TEXT NOT NULL,
  follow_symlinks BOOLEAN NOT NULL DEFAULT FALSE,
  symlink_policy TEXT NOT NULL DEFAULT 'record_only'
    CHECK (symlink_policy IN ('record_only', 'skip', 'follow')),
  file_type_filter JSONB NOT NULL DEFAULT '{}'::jsonb,
  exclude_rules JSONB NOT NULL DEFAULT '[]'::jsonb,
  scanner_version TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'RUNNING'
    CHECK (status IN ('RUNNING', 'INTERRUPTED', 'COMPLETED', 'FAILED')),
  resumed_from_run_id UUID REFERENCES inventory_runs(id) ON DELETE SET NULL,
  started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  finished_at TIMESTAMPTZ,
  -- A5: a scan is not an atomic snapshot; changes during the scan are
  -- counted and block a COMPLETE verdict (REQUIRES_RESCAN).
  changed_during_scan_count INT NOT NULL DEFAULT 0
    CHECK (changed_during_scan_count >= 0),
  -- B2: dual completeness, independently recorded; both required.
  file_accounting_complete BOOLEAN NOT NULL DEFAULT FALSE,
  scan_scope_complete BOOLEAN NOT NULL DEFAULT FALSE,
  is_complete BOOLEAN NOT NULL DEFAULT FALSE,
  completeness_status TEXT NOT NULL DEFAULT 'UNKNOWN'
    CHECK (completeness_status IN
      ('UNKNOWN', 'COMPLETE', 'INCOMPLETE', 'REQUIRES_RESCAN')),
  CHECK (is_complete = (file_accounting_complete AND scan_scope_complete)),
  CHECK (completeness_status <> 'COMPLETE' OR is_complete),
  -- Reconciliation snapshot at finalize time (auditable counters; the
  -- live truth is always recomputable from manifest_items).
  discovered_count INT NOT NULL DEFAULT 0,
  indexed_count INT NOT NULL DEFAULT 0,
  failed_count INT NOT NULL DEFAULT 0,
  skipped_count INT NOT NULL DEFAULT 0,
  duplicate_count INT NOT NULL DEFAULT 0,
  pending_count INT NOT NULL DEFAULT 0,
  source_missing_count INT NOT NULL DEFAULT 0,
  directory_total INT NOT NULL DEFAULT 0,
  directory_complete INT NOT NULL DEFAULT 0,
  directory_failed INT NOT NULL DEFAULT 0,
  error_count INT NOT NULL DEFAULT 0,
  detail JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_inv_runs_root
  ON inventory_runs(root_path, started_at DESC);

CREATE TABLE IF NOT EXISTS assets (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  -- A6: nullable (discovered asset may have no Document yet); single
  -- column => an Asset maps to at most one Document.
  document_id UUID REFERENCES documents(id) ON DELETE SET NULL,
  content_identity_id UUID REFERENCES content_identities(id)
    ON DELETE SET NULL,
  current_state TEXT NOT NULL DEFAULT 'DISCOVERED' CHECK (current_state IN
    ('DISCOVERED', 'PENDING', 'INDEXED', 'FAILED', 'SKIPPED', 'DUPLICATE',
     'SOURCE_MISSING', 'INACCESSIBLE')),
  first_seen_run_id UUID REFERENCES inventory_runs(id) ON DELETE SET NULL,
  last_seen_run_id UUID REFERENCES inventory_runs(id) ON DELETE SET NULL,
  discovered_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  last_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_assets_document ON assets(document_id);
CREATE INDEX IF NOT EXISTS ix_assets_content
  ON assets(content_identity_id);
CREATE INDEX IF NOT EXISTS ix_assets_state ON assets(current_state);

CREATE TABLE IF NOT EXISTS asset_locations (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  asset_id UUID NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
  root_path TEXT NOT NULL,
  relative_path TEXT NOT NULL,
  full_path TEXT NOT NULL,
  is_current BOOLEAN NOT NULL DEFAULT TRUE,
  first_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  last_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  disappeared_at TIMESTAMPTZ,
  CHECK (is_current OR disappeared_at IS NOT NULL)
);
-- History is kept, but at most one CURRENT location per asset and at
-- most one asset currently occupying a given path.
CREATE UNIQUE INDEX IF NOT EXISTS uq_asset_loc_current_asset
  ON asset_locations(asset_id) WHERE is_current;
CREATE UNIQUE INDEX IF NOT EXISTS uq_asset_loc_current_path
  ON asset_locations(root_path, relative_path) WHERE is_current;
CREATE INDEX IF NOT EXISTS ix_asset_loc_asset ON asset_locations(asset_id);

CREATE TABLE IF NOT EXISTS inventory_directory_status (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  run_id UUID NOT NULL REFERENCES inventory_runs(id) ON DELETE CASCADE,
  relative_path TEXT NOT NULL,  -- '' = scan root itself
  status TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN
    ('PENDING', 'SCANNING', 'COMPLETE', 'FAILED', 'SKIPPED',
     'INACCESSIBLE')),
  file_count INT NOT NULL DEFAULT 0,
  subdir_count INT NOT NULL DEFAULT 0,
  error_category TEXT,
  error_detail TEXT,
  started_at TIMESTAMPTZ,
  finished_at TIMESTAMPTZ,
  UNIQUE (run_id, relative_path)
);
CREATE INDEX IF NOT EXISTS ix_inv_dir_run
  ON inventory_directory_status(run_id, status);

CREATE TABLE IF NOT EXISTS inventory_errors (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  run_id UUID NOT NULL REFERENCES inventory_runs(id) ON DELETE CASCADE,
  directory_status_id UUID REFERENCES inventory_directory_status(id)
    ON DELETE SET NULL,
  relative_path TEXT,
  error_category TEXT NOT NULL CHECK (error_category IN
    ('PERMISSION_DENIED', 'VANISHED', 'SYMLINK_LOOP', 'SYMLINK_SKIPPED',
     'CHANGED_DURING_SCAN', 'IO_ERROR', 'UNSUPPORTED', 'OTHER')),
  detail TEXT,
  occurred_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_inv_err_run
  ON inventory_errors(run_id, error_category);

CREATE TABLE IF NOT EXISTS manifest_items (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  run_id UUID NOT NULL REFERENCES inventory_runs(id) ON DELETE CASCADE,
  asset_id UUID REFERENCES assets(id) ON DELETE SET NULL,
  location_id UUID REFERENCES asset_locations(id) ON DELETE SET NULL,
  relative_path TEXT NOT NULL,
  file_name TEXT NOT NULL,
  extension TEXT,
  file_size BIGINT CHECK (file_size IS NULL OR file_size >= 0),
  mtime TIMESTAMPTZ,
  sha256 CHAR(64) CHECK (sha256 IS NULL OR sha256 ~ '^[0-9a-f]{64}$'),
  hash_status TEXT NOT NULL DEFAULT 'NOT_HASHED' CHECK (hash_status IN
    ('NOT_HASHED', 'PRESCREEN_ONLY', 'FULL_SHA256', 'HASH_FAILED')),
  prescreen_key TEXT,  -- size+mtime prefilter only, never identity
  current_state TEXT NOT NULL DEFAULT 'DISCOVERED' CHECK (current_state IN
    ('DISCOVERED', 'PENDING', 'INDEXED', 'FAILED', 'SKIPPED', 'DUPLICATE',
     'SOURCE_MISSING', 'INACCESSIBLE')),
  duplicate_of_item_id UUID REFERENCES manifest_items(id)
    ON DELETE SET NULL,
  document_id UUID REFERENCES documents(id) ON DELETE SET NULL,
  detail JSONB NOT NULL DEFAULT '{}'::jsonb,
  discovered_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  -- Resume safety: one manifest row per (run, path); re-registering the
  -- same path in the same run is a no-op, never a second row.
  UNIQUE (run_id, relative_path),
  -- Hash discipline at the DB level: no confirmed duplicate without a
  -- full SHA-256 and a canonical item it duplicates.
  CHECK (current_state <> 'DUPLICATE' OR
    (hash_status = 'FULL_SHA256' AND sha256 IS NOT NULL
     AND duplicate_of_item_id IS NOT NULL)),
  CHECK (current_state <> 'INDEXED' OR document_id IS NOT NULL),
  CHECK (hash_status <> 'FULL_SHA256' OR sha256 IS NOT NULL)
);
CREATE INDEX IF NOT EXISTS ix_manifest_run_state
  ON manifest_items(run_id, current_state);
CREATE INDEX IF NOT EXISTS ix_manifest_sha ON manifest_items(sha256);
CREATE INDEX IF NOT EXISTS ix_manifest_asset ON manifest_items(asset_id);

CREATE TABLE IF NOT EXISTS asset_state_events (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  asset_id UUID REFERENCES assets(id) ON DELETE CASCADE,
  manifest_item_id UUID REFERENCES manifest_items(id) ON DELETE CASCADE,
  run_id UUID REFERENCES inventory_runs(id) ON DELETE SET NULL,
  from_state TEXT,
  to_state TEXT NOT NULL,
  reason TEXT,
  detail JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  CHECK (asset_id IS NOT NULL OR manifest_item_id IS NOT NULL)
);
CREATE INDEX IF NOT EXISTS ix_ase_asset
  ON asset_state_events(asset_id, created_at);
CREATE INDEX IF NOT EXISTS ix_ase_item
  ON asset_state_events(manifest_item_id, created_at);

-- A6: a Document Version may reference the Content Identity whose parse
-- result it uses, without discarding the original Asset Locations.
ALTER TABLE document_versions
  ADD COLUMN IF NOT EXISTS content_identity_id UUID
  REFERENCES content_identities(id) ON DELETE SET NULL;
CREATE INDEX IF NOT EXISTS ix_versions_content_identity
  ON document_versions(content_identity_id);
