-- M4-P: three-state timestamps on document_versions. Additive only.
ALTER TABLE document_versions ADD COLUMN IF NOT EXISTS parsed_at TIMESTAMPTZ;
ALTER TABLE document_versions ADD COLUMN IF NOT EXISTS text_searchable_at TIMESTAMPTZ;
ALTER TABLE document_versions ADD COLUMN IF NOT EXISTS vector_searchable_at TIMESTAMPTZ;
