# Handoff

> Placeholder — overwritten by /handoff at the end of each working session.
> Read this file first in every new session.

## Current milestone
None. Scaffold only; no product code exists yet.

## Just completed
Repo bootstrap: layout, tooling (uv, ruff, mypy strict, pytest), docs
(BLUEPRINT, MILESTONES, PROGRESS, ADR-0001), CLAUDE.md, slash commands.

## Known gaps / TODOs
- docs/milestones/ is empty — the M1 spec arrives via a later prompt.
- `[ml]` optional extra is declared but empty; populate when adapter/check
  implementations land (torch, insightface, open_clip, ...).

## Next
M1 (core domain + World State Store, L1) once docs/milestones/M1.md exists.
Likely first steps: value objects, ids, hashing in src/raccord/core, then the
event-sourced store in src/raccord/world.
