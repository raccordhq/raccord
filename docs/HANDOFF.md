# Handoff

> Read this first in every new session. Overwritten by /handoff.

## Current milestone + status
M2 done and committed (`c728a5f`). M1 done (`5c4a5f4` + hardening `1e8a279`).
Working tree clean; check.sh green (ruff, mypy --strict, 165 CPU-only tests).
M3 is next; its spec (docs/milestones/M3.md) does not exist yet — stop and say
so if asked to implement it before the spec arrives.

## Just completed (this session)
- M1: core kernel (canonical hashing, content ids + ULID, StoryPos, errors) and
  the event-sourced WorldStore (write-once blob CAS, SQLite WAL + atomic
  migrations, typed WorldEvent log, World.at two-clock resolution, entity API
  with embedding stale-sync, Embedder port).
- M2: six-pass conditioning compiler → frozen ConditioningBundle + bundle_hash,
  ContinuityContract with wan2.x defaults (compile/data/wan2.x.json), lossless
  take manifests, ComfyUI adapter lowering to Wan T2V/I2V graph templates over
  a status-based ComfyClient port; Shot/Motion, takes, model registry in world.
- Both milestones went through multi-agent adversarial review; all confirmed
  findings fixed (see commit messages of 1e8a279 / c728a5f and ADR-0002).

## Known gaps / TODOs
- Real HTTP ComfyClient impl missing; port ready (src/raccord/adapters/ports.py).
- Registry `capabilities` column is write-only; overlay semantics deferred to
  M3 scheduler (ADR-0002 §5; src/raccord/world/schema_v2.sql).
- FrameScorer/FrameExtractor have fakes only (src/raccord/compile/ports.py);
  M3 supplies real chain-frame scoring.
- No Project record: project_id is an explicit compile input
  (src/raccord/compile/bundle.py).
- Takes have no accepted/verdict linkage yet; verdicts table exists unused.
- Wardrobe/lighting_setup descriptors undefined (src/raccord/world/descriptors.py);
  scenes table unused; `[ml]` extra still empty (pyproject.toml).

## Next milestone: M3 (Continuity Linter v0 — identity + color, verdict engine)
Likely first steps once docs/milestones/M3.md lands:
1. src/raccord/lint/ports.py — detector/embedder protocols + deterministic fakes
   (heavy ML only in impl modules; arch test already enforces ports stay clean).
2. Identity check: take frames vs canonical identity vectors already stored by
   world.compute_embeddings; color check vs scene siblings/location signature.
3. VerdictEngine fusing per-check score curves against ContinuityContract
   thresholds (compile/contract.py) → verdict rows + take acceptance status.

## Session decisions not yet in BLUEPRINT/ADRs
- create_entity auto-creates a "default" state (two events; fold falls back to
  first-added state).
- Snapshot hashes are content-only; world versions hash stored payload bytes
  (survive event-model evolution); write-side guards keep the strict fold safe
  (double retire_rule rejected). Consider folding these into an ADR during M3.

Run /clear before the next milestone prompt. No /checkpoint needed — the tree
is clean and both milestones are committed.
