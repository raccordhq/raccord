-- v3 -> v4: the orchestrator's persistent job queue (M4). Jobs and their
-- dependency edges live in the same database as everything else so a
-- crash-interrupted batch resumes from durable state. Rows are never
-- deleted; 'done' and 'failed' are terminal states.

CREATE TABLE jobs (
    id          TEXT PRIMARY KEY,
    kind        TEXT NOT NULL CHECK (kind IN ('generate', 'verify')),
    shot_id     TEXT NOT NULL REFERENCES shots(id),
    attempt     INTEGER NOT NULL,
    state       TEXT NOT NULL CHECK (state IN ('queued', 'running', 'done', 'failed')),
    payload     TEXT NOT NULL DEFAULT '{}',   -- canonical JSON (hardening hint, ...)
    take_id     TEXT REFERENCES takes(id),    -- set when a generate lands its take
    gpu_seconds REAL NOT NULL DEFAULT 0,
    outcome     TEXT NOT NULL DEFAULT ''      -- 'needs_human', failure reason, ...
);
CREATE INDEX idx_jobs_state ON jobs(state);
CREATE INDEX idx_jobs_shot ON jobs(shot_id);

CREATE TABLE job_deps (
    job_id     TEXT NOT NULL REFERENCES jobs(id),
    depends_on TEXT NOT NULL REFERENCES jobs(id),
    PRIMARY KEY (job_id, depends_on)
);
CREATE INDEX idx_job_deps_depends_on ON job_deps(depends_on);
