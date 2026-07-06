-- v5 -> v6: widen the job-kind constraint for M7 repair jobs (escalation
-- ladder step 4). SQLite cannot alter a CHECK constraint, so jobs and
-- job_deps are rebuilt in place; rows, dependency edges, and insertion
-- order (rowid) are preserved verbatim.

CREATE TABLE jobs_v6 (
    id          TEXT PRIMARY KEY,
    kind        TEXT NOT NULL CHECK (kind IN ('generate', 'verify', 'repair')),
    shot_id     TEXT NOT NULL REFERENCES shots(id),
    attempt     INTEGER NOT NULL,
    state       TEXT NOT NULL CHECK (state IN ('queued', 'running', 'done', 'failed')),
    payload     TEXT NOT NULL DEFAULT '{}',   -- canonical JSON (hardening hint, repair plan, ...)
    take_id     TEXT REFERENCES takes(id),    -- set when a generate/repair lands its take
    gpu_seconds REAL NOT NULL DEFAULT 0,
    outcome     TEXT NOT NULL DEFAULT ''      -- 'needs_human', failure reason, ...
);
INSERT INTO jobs_v6 SELECT * FROM jobs ORDER BY rowid;

CREATE TABLE job_deps_v6 (
    job_id     TEXT NOT NULL REFERENCES jobs_v6(id),
    depends_on TEXT NOT NULL REFERENCES jobs_v6(id),
    PRIMARY KEY (job_id, depends_on)
);
INSERT INTO job_deps_v6 SELECT * FROM job_deps ORDER BY rowid;

DROP TABLE job_deps;
DROP TABLE jobs;
ALTER TABLE jobs_v6 RENAME TO jobs;
ALTER TABLE job_deps_v6 RENAME TO job_deps;

CREATE INDEX idx_jobs_state ON jobs(state);
CREATE INDEX idx_jobs_shot ON jobs(shot_id);
CREATE INDEX idx_job_deps_depends_on ON job_deps(depends_on);
