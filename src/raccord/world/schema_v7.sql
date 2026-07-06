-- v6 -> v7: model registry rows learn where their weight file lives (M8).
-- 'raccord model scan' records the scanned path so 'raccord model verify'
-- can re-hash it and flag drift. NULL for rows registered without a file
-- (e.g. the fake backend's synthetic checkpoint) — those are unverifiable.

ALTER TABLE model_registry ADD COLUMN source_path TEXT;
