-- Rollback for 003_asset_management.sql.
-- Drops ONLY the objects created by 003, in FK-safe order. No existing
-- table or row is modified except removing the additive
-- document_versions.content_identity_id column (values in it are lost;
-- they are re-derivable from document_versions.sha256).
-- Take a backup first. Inventory/asset history recorded after 003 is
-- discarded by this rollback -- that is the explicit cost of rolling back.
DROP TABLE IF EXISTS asset_state_events;
DROP TABLE IF EXISTS manifest_items;
DROP TABLE IF EXISTS inventory_errors;
DROP TABLE IF EXISTS inventory_directory_status;
DROP TABLE IF EXISTS asset_locations;
DROP TABLE IF EXISTS assets;
DROP TABLE IF EXISTS inventory_runs;
ALTER TABLE document_versions DROP COLUMN IF EXISTS content_identity_id;
DROP TABLE IF EXISTS content_identities;
