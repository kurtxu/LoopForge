-- Personal OpenAI-compatible Chat Completions credential (Base URL, API Key,
-- optional provider label and model catalog). CodeBuddy, Codex, Claude Code
-- and agent CLIs keep their existing columns. Apply manually; startup does
-- not run this script. gorm AutoMigrate also adds the column on process start.

ALTER TABLE user_configs ADD COLUMN openai_compatible TEXT NULL;
