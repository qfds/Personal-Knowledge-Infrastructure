ALTER TABLE document_versions DROP COLUMN IF EXISTS parsed_at;
ALTER TABLE document_versions DROP COLUMN IF EXISTS text_searchable_at;
ALTER TABLE document_versions DROP COLUMN IF EXISTS vector_searchable_at;
