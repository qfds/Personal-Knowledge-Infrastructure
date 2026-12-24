-- Rollback for 009_evolution.sql: drops ONLY the v3 evolution tables.
-- Historical traces/feedback in pre-existing tables are untouched;
-- recipe_feedback / execution history in these tables is lost, so export
-- first if it must be kept.
DROP TABLE IF EXISTS recipe_evaluations;
DROP TABLE IF EXISTS recipe_generation_tasks;
DROP TABLE IF EXISTS recipe_execution_logs;
DROP TABLE IF EXISTS recipe_feedback;
DROP TABLE IF EXISTS evolution_knowledge;
DROP TABLE IF EXISTS recipes;
