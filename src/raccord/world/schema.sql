-- Raccord world schema v1 (M1).
-- Applied by raccord.world.db; PRAGMA user_version tracks the version.

CREATE TABLE entities (
    id         TEXT PRIMARY KEY,
    kind       TEXT NOT NULL CHECK (kind IN
        ('character', 'prop', 'location', 'wardrobe', 'lighting_setup', 'style')),
    name       TEXT NOT NULL UNIQUE,
    descriptor TEXT NOT NULL  -- canonical JSON
);

CREATE TABLE entity_states (
    id        TEXT PRIMARY KEY,
    entity_id TEXT NOT NULL REFERENCES entities(id),
    name      TEXT NOT NULL,
    UNIQUE (entity_id, name)
);

CREATE TABLE reference_images (
    id       TEXT PRIMARY KEY,
    state_id TEXT NOT NULL REFERENCES entity_states(id),
    blob_ref TEXT NOT NULL,
    role     TEXT NOT NULL CHECK (role IN
        ('front', 'three_quarter', 'profile', 'full_body', 'detail')),
    note     TEXT NOT NULL DEFAULT ''
);
CREATE INDEX idx_reference_images_state ON reference_images(state_id);

CREATE TABLE embeddings (
    state_id TEXT NOT NULL REFERENCES entity_states(id),
    kind     TEXT NOT NULL CHECK (kind IN ('identity', 'appearance', 'color_signature')),
    vector   BLOB NOT NULL,
    model_id TEXT NOT NULL,
    stale    INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (state_id, kind)
);

CREATE TABLE world_events (
    seq       INTEGER PRIMARY KEY AUTOINCREMENT,
    wallclock TEXT NOT NULL,
    story_pos TEXT,
    type      TEXT NOT NULL,
    payload   TEXT NOT NULL  -- canonical JSON of the typed event
);
CREATE INDEX idx_world_events_story_pos ON world_events(story_pos);

CREATE TABLE rules (
    id      TEXT PRIMARY KEY,
    kind    TEXT NOT NULL,
    params  TEXT NOT NULL,  -- canonical JSON
    retired INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE scenes (
    id     TEXT PRIMARY KEY,
    number INTEGER NOT NULL UNIQUE,
    title  TEXT NOT NULL DEFAULT ''
);

CREATE TABLE shots (
    id          TEXT PRIMARY KEY,
    story_pos   TEXT NOT NULL,
    -- canonical JSON: ["entity_id", ...]. States are NEVER pinned here:
    -- they resolve as-of story_pos at compile time (I4, two clocks).
    expected    TEXT NOT NULL,
    framing     TEXT NOT NULL CHECK (framing IN ('close', 'medium', 'wide')),
    motion_note TEXT NOT NULL DEFAULT '',  -- canonical JSON of the Motion vocabulary (I6)
    parent_shot TEXT REFERENCES shots(id)
);

-- Takes and verdicts are written from M2/M3 on; tables exist from v1 (spec).
-- Take rows are immutable once inserted (I3).
CREATE TABLE takes (
    id          TEXT PRIMARY KEY,
    shot_id     TEXT NOT NULL REFERENCES shots(id),
    manifest    TEXT NOT NULL,  -- canonical JSON reproducibility manifest
    output_blob TEXT NOT NULL
);

CREATE TABLE verdicts (
    id             TEXT PRIMARY KEY,
    take_id        TEXT NOT NULL REFERENCES takes(id),
    classification TEXT NOT NULL CHECK (classification IN
        ('pass', 'pass_with_warnings', 'repairable', 'fail')),
    scores         TEXT NOT NULL,  -- JSON: per-check scores + drift curves
    diagnosis      TEXT NOT NULL DEFAULT ''
);

CREATE TABLE model_registry (
    id           TEXT PRIMARY KEY,
    family       TEXT NOT NULL,
    role         TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    capabilities TEXT NOT NULL  -- JSON capability profile
);
