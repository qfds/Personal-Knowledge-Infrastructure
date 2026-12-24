-- KnowBase stage 1 structural migration (spec v3, S1-16 / S1-19 / S1-22).
-- Additive only: new tables, new columns, new indexes. No existing column
-- is altered and no existing row is deleted, apart from the DATA-CONFORMANCE
-- REPAIR section below, whose UPDATEs only fill NULL linkage columns.
-- Run first on a temp DB restored from the stage-0 dump, then live (spec §2.2).
--
-- === config_hash inputs (contract §13, MEASURED 2026-12-19) ===
-- Canonical JSON (keys sorted, separators (",", ":"), UTF-8, no spaces):
-- {"chunker":{"chunk_size":800,"name":"sliding-window","overlap":100,"parent_rule":"parser-natural-unit","version":"1"},"embedding":{"dim":1024,"model":"BAAI/bge-m3","model_version":"unmeasured (model revision not readable locally; model files in the local model cache)"},"normalizer":{"name":"jieba+cjk-bigram","version":"jieba version unmeasured (dsh python not readable locally); rules: jieba.cut + CJK bigram + WORD_RE (text_utils.py)"},"parser":{"name":"mixed (pdf_parser/docx_parser/excel_parser/ppt_parser/text_parser/email_parser)","version":"pdf 1.0; docx 2.0; excel 1.0; ppt 1.0; text 1.0; email 1.0"}}
-- config_hash = SHA256 of that canonical JSON:
-- 63e63ad1d2bcdc14f34264f07f790245d3c3c641316dbe864fa748b1474e280e
-- Underlying library versions (pypdf/python-docx/openpyxl/python-pptx) are
-- recorded literally as 'unmeasured (dsh python not readable locally)' --
-- never guessed. The v1 seed row below stores the parser/normalizer/
-- embedding version strings exactly as measured in contract §13.
-- Preconditions verified 2026-12-19 on the live DB: 0 non-NULL
-- (document_version_id, ordinal) duplicate groups and 0 within-doc
-- (document_id, ordinal) duplicate groups, so uq_cu_nat succeeds after the
-- repair; 281 content_units rows have NULL document_version_id; 379 units
-- total; 7 documents; 3 document_versions.

-- Index generation registry and active pointer (S1-16, R22)
CREATE TABLE IF NOT EXISTS index_generations (
  version TEXT PRIMARY KEY,
  parser_name TEXT NOT NULL,
  parser_version TEXT NOT NULL,
  normalizer_name TEXT NOT NULL,
  normalizer_version TEXT NOT NULL,
  chunker_name TEXT NOT NULL,
  chunker_version TEXT NOT NULL,
  chunk_size INT NOT NULL,
  overlap INT NOT NULL,
  parent_rule TEXT NOT NULL,
  embedding_model TEXT NOT NULL,
  embedding_model_version TEXT NOT NULL,
  embedding_dim INT NOT NULL,
  config_hash TEXT NOT NULL,
  build_id UUID,
  status TEXT NOT NULL DEFAULT 'building',  -- building/active/failed/retired
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS index_state (
  id INT PRIMARY KEY DEFAULT 1,
  active_index_version TEXT NOT NULL,
  previous_index_version TEXT,
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  CONSTRAINT single_row CHECK (id = 1)
);
-- Build manifest (S1-19)
CREATE TABLE IF NOT EXISTS index_builds (
  id UUID PRIMARY KEY,
  target_version TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'building',  -- building/verifying/ready/switched/failed
  started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  finished_at TIMESTAMPTZ
);
CREATE TABLE IF NOT EXISTS index_build_items (
  build_id UUID NOT NULL REFERENCES index_builds(id) ON DELETE CASCADE,
  document_id UUID NOT NULL,
  document_version_id UUID NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending',  -- pending/building/done/failed/removed
  error JSONB,
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  PRIMARY KEY (build_id, document_id)
);
-- v1 seed row: measured values from contract §13 (placeholders in spec §2.2 replaced)
INSERT INTO index_generations (version, parser_name, parser_version, normalizer_name, normalizer_version,
  chunker_name, chunker_version, chunk_size, overlap, parent_rule,
  embedding_model, embedding_model_version, embedding_dim, config_hash, status)
VALUES ('v1', 'mixed (pdf_parser/docx_parser/excel_parser/ppt_parser/text_parser/email_parser)',
  'pdf 1.0; docx 2.0; excel 1.0; ppt 1.0; text 1.0; email 1.0',
  'jieba+cjk-bigram',
  'jieba version unmeasured (dsh python not readable locally); rules: jieba.cut + CJK bigram + WORD_RE (text_utils.py)',
  'sliding-window', '1', 800, 100, 'parser-natural-unit',
  'BAAI/bge-m3',
  'unmeasured (model revision not readable locally; model files in the local model cache)',
  1024,
  '63e63ad1d2bcdc14f34264f07f790245d3c3c641316dbe864fa748b1474e280e',
  'active')
ON CONFLICT (version) DO NOTHING;
INSERT INTO index_state (id, active_index_version, previous_index_version)
VALUES (1, 'v1', 'v1') ON CONFLICT (id) DO NOTHING;
-- Content units: index version column and per-attempt write id (S1-16, S1-18)
ALTER TABLE content_units ADD COLUMN IF NOT EXISTS index_version TEXT NOT NULL DEFAULT 'v1';
ALTER TABLE content_units ADD COLUMN IF NOT EXISTS attempt_id UUID;
CREATE INDEX IF NOT EXISTS ix_cu_doc_ver ON content_units(document_id, index_version);
CREATE INDEX IF NOT EXISTS ix_cu_ver_cur ON content_units(document_version_id, index_version);
-- Chunk position-mapping table (S1-03/S1-17/S1-22, R19)
CREATE TABLE IF NOT EXISTS content_chunks (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  unit_id UUID NOT NULL REFERENCES content_units(id) ON DELETE CASCADE,
  chunk_index INT NOT NULL,
  char_start INT NOT NULL,
  char_end INT NOT NULL,
  point_id UUID NOT NULL,
  index_version TEXT NOT NULL DEFAULT 'v1',
  attempt_id UUID,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE(unit_id, chunk_index, index_version),
  UNIQUE(point_id, index_version)
);
CREATE INDEX IF NOT EXISTS ix_cc_unit ON content_chunks(unit_id);
CREATE INDEX IF NOT EXISTS ix_cc_point ON content_chunks(point_id);
-- Task execution id (S1-18)
ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS attempt_id UUID;
-- MARKED EXTENSION (a): attempt_id on tabular_objects and email_messages
-- (contract Appendix, R12 intent: failure compensation covers tables/emails
-- uniformly; the parent populates these in insert_table/insert_email).
ALTER TABLE tabular_objects ADD COLUMN IF NOT EXISTS attempt_id UUID;
ALTER TABLE email_messages ADD COLUMN IF NOT EXISTS attempt_id UUID;

-- === DATA-CONFORMANCE REPAIR (contract §13; marked addition to spec §2.2) ===
-- 4 documents lack document_versions rows (3 parsed + 1 needs_ocr) and 281
-- content_units rows have NULL document_version_id. Without this repair the
-- S1-16 filters (cu.document_version_id = d.current_version_id) hide
-- 281/379 units. Pure linkage: no status or content change.
-- 1) One version row per document that has none (version_no=1, sha256 /
--    file_size / modified_at / status copied from documents). Documents with
--    a NULL sha256 cannot get a version row (sha256 is NOT NULL) and are
--    skipped here; they must be handled manually (none expected: all 7 live
--    documents carry a sha256). ON CONFLICT DO NOTHING keeps re-runs safe.
INSERT INTO document_versions (document_id, version_no, sha256, file_size, modified_at, status)
SELECT d.id, 1, d.sha256, d.file_size, d.modified_at, d.status
FROM documents d
WHERE d.sha256 IS NOT NULL
  AND NOT EXISTS (SELECT 1 FROM document_versions dv WHERE dv.document_id = d.id)
ON CONFLICT (document_id, sha256) DO NOTHING;
-- 2) Point each repaired document at its (only) version row.
UPDATE documents d
SET current_version_id = dv.id
FROM document_versions dv
WHERE dv.document_id = d.id
  AND d.current_version_id IS NULL
  AND dv.version_no = 1
  AND NOT EXISTS (
    SELECT 1 FROM document_versions dv2
    WHERE dv2.document_id = d.id AND dv2.version_no > 1
  );
-- 3) Link that document's NULL-version units to its current version.
UPDATE content_units cu
SET document_version_id = d.current_version_id
FROM documents d
WHERE cu.document_id = d.id
  AND cu.document_version_id IS NULL
  AND d.current_version_id IS NOT NULL;
-- Retry-幂等 natural key (S1-18). Created AFTER the repair so every row
-- carries a non-NULL document_version_id when the constraint lands.
CREATE UNIQUE INDEX IF NOT EXISTS uq_cu_nat ON content_units(document_version_id, ordinal, index_version);
