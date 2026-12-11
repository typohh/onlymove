-- Motif feedback (2026-12-11): the log behind POST /motif-edit. Additive; only the
-- new Worker writes it, so apply BEFORE the deploy:
--   cd pwa && npx wrangler d1 execute tsumego-reports --remote \
--       --file=migrations/2026-12-11_motif_edits.sql
-- See the note beside the CREATE in schema.sql.

CREATE TABLE IF NOT EXISTS motif_edits (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    TEXT NOT NULL,
    problem    TEXT NOT NULL,
    motifs     TEXT NOT NULL,
    predicted  TEXT NOT NULL,
    offered    TEXT NOT NULL,
    created_at TEXT NOT NULL
);
