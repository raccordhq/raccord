-- v1 -> v2: model registry rows gain a display name, an optional entity
-- binding (a LoRA/embedding that adapts a specific entity), and a default
-- adapter weight, consumed by the M2 conditioning compiler.

ALTER TABLE model_registry ADD COLUMN name TEXT NOT NULL DEFAULT '';
ALTER TABLE model_registry ADD COLUMN entity_id TEXT REFERENCES entities(id);
ALTER TABLE model_registry ADD COLUMN weight REAL NOT NULL DEFAULT 1.0;
