# Handoff

> Read this first in every new session. Overwritten by /handoff.

## Current milestone + status
M7 done, committed (`0c213a6`). check.sh green (ruff, mypy --strict, 412
CPU-only tests). Tree clean EXCEPT untracked `docs/Raccord.lnk` — a stray
Windows shortcut, not ours; deliberately left out of the commit (delete or
gitignore it). M8 has no spec yet (docs/milestones/M8.md) — stop and say so
if asked to implement it early.

## Just completed (this session)
- New repair layer (src/raccord/repair/): Repairer protocol + port families
  (FaceRestorer/IdentitySwapper, VideoInpainter, ColorMatcher), synthetic
  identity/color repairers; layer map now repair→lint,world,core.
- Ladder step 4 (orchestrate/ladder.py repair_plan + RepairPolicy,
  scheduler.py): repair jobs (schema v6 widens the kind CHECK) run in the
  verify phase; repaired takes = NEW immutable takes with {repaired_from,
  repairer_id, spans, params_hash} provenance, re-verified like any take
  (I3). Span gate 0.2 (< repairable 0.25); repair_first=("color",)
  pre-empts the re-roll; repair GPU-seconds hit the shot budget;
  needs_human diagnosis now carries the full ladder history.
- Semantic judge: VLMJudge port (lint/ports.py), SemanticJudgeCheck
  (lint/judge.py: constrained JSON, retry once → undecidable, hard call
  cap), VerdictEngine dead-band → judge arbitration; judge-dependent pass
  caps at pass_with_warnings; judge/undecided persisted in verdict scores.
  PropCustody.condition lowers a semantic obligation inside the span only.
- Config (cli/config.py RepairConfig/JudgeConfig) + CLI wiring of the
  synthetic repairers; real-ML candidates appended to docs/ml-setup.md.

## Known gaps / TODOs
- No prop (inpaint) synthetic repairer: REPAIR_KIND_BY_CHECK maps custody/
  presence→"prop" but cli/backends.py wires identity+color only.
- Judge unwired in SyntheticVerifier (lint/synthetic.py): semantic
  obligations surface as undecided in the fake pipeline (fixture-covered);
  JudgeConfig (max_judge_calls, dead_band) not yet threaded from cli/app.py
  into VerdictEngine/SemanticJudgeCheck.
- No real-ML repair/judge impls; candidates + VRAM plan in docs/ml-setup.md.
- Carried: intra-clip stability check (blueprint L4) not built; real HTTP
  ComfyClient (cli/backends.py); EDL/FCPXML/OTIO export + dashboard (L5);
  character-color obligations unchecked (lint/color.py = locations);
  geometry/axis/style unchecked in fake pipeline; wardrobe/lighting_setup
  descriptors; registry capabilities write-only; CLI reject path;
  scripts/smoke_ml.py untested without [ml].

## Next milestone: M8 (spec pending)
Blueprint remainders, likely: intra-clip stability check (also scores chain
candidates), real ComfyClient, L5 review/report + EDL/FCPXML/OTIO export.
First steps once the spec lands: read it against BLUEPRINT L4/L5, then plan
per /milestone.

## Session decisions not yet in BLUEPRINT/ADRs (ADR candidates)
- Repairer.repair consumes VIDEO BYTES (like Verifier.verify), not frames —
  re-encoding is format-specific; frames live at the port families.
- Orchestrate mirrors Repairer structurally in orchestrate/ports.py (no
  orchestrate→repair import edge, same seam pattern as adapters).
- Repair gate (0.2) deliberately stricter than repairable (0.25): faults
  between the two re-roll but are never patched.
- One repair per (shot, kind, attempt): termination never depends on the
  GPU budget alone; a failed repair falls back to the normal ladder.
- A None custody condition is excluded from the hashed rule params, so
  pre-M7 rule ids stay stable (world/rules.py rule_params).
- Undecided/judge-passed obligations never yield a clean pass; the judge
  cap counts questions (not retries) and capped asks land in provenance.
