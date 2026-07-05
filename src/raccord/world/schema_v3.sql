-- v2 -> v3: verdict feedback (M3 calibration hook — data only, logic in M5)
-- and an index for take -> verdicts lookups. Feedback rows record explicit
-- human accept/reject decisions against a verdict; combined with the
-- verdict's classification they yield the accept/override history that M5
-- calibrates thresholds from. Rows are append-only, like takes and verdicts.

CREATE INDEX idx_verdicts_take ON verdicts(take_id);

CREATE TABLE verdicts_feedback (
    id         TEXT PRIMARY KEY,
    verdict_id TEXT NOT NULL REFERENCES verdicts(id),
    action     TEXT NOT NULL CHECK (action IN ('accept', 'reject')),
    note       TEXT NOT NULL DEFAULT '',
    wallclock  TEXT NOT NULL
);
CREATE INDEX idx_verdicts_feedback_verdict ON verdicts_feedback(verdict_id);
