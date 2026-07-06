-- v4 -> v5: M6 rules in full. The rules projection records WHERE a
-- story-scoped retirement cut a rule off (the event log stays the truth),
-- and scenes gain the frozen axis of action: established by the first
-- passing take, written once by the verdict persister, never rewritten.
-- The axis is derived verification state like verdicts — deliberately NOT
-- part of the event-sourced bible, so it never moves snapshot hashes.

ALTER TABLE rules ADD COLUMN retired_at TEXT;
ALTER TABLE scenes ADD COLUMN axis TEXT;
