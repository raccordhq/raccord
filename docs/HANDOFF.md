# Handoff

> Read this first in every new session. Overwritten by /handoff.

## Current milestone + status
M5 done, committed (`2b2ffee`). Working tree clean; check.sh green (ruff,
mypy --strict, 332 CPU-only tests). M6 has no spec yet
(docs/milestones/M6.md) — stop and say so if asked to implement it early.

## Just completed (this session)
- AppearanceStyleCheck (src/raccord/lint/appearance.py): ObjectDetector-located
  subject crops + full frames through the world Embedder port vs entity
  appearance vectors and the project Style vector; no-canon subjects surface
  as unchecked, never fail.
- PropPresenceCheck (src/raccord/lint/props.py): presence per contracted prop
  + prop_custody scene rules; "missing/spawned prop ... from frame N to M".
- Contracts now emit appearance (character/prop) and prop_presence (prop)
  obligations with a `label` param = entity.name.lower() (compile/contract.py).
- Ladder step 3 (orchestrate/ladder.py, scheduler.py): after attempts exhaust
  on a chained shot whose used chain frame scored < POOR_TAIL_SCORE (0.8),
  re-enqueue at the SAME attempt with chain_rank+1 and the take's hardening
  carried forward — bundle differs only in chain_frame (tested).
- Calibration v1 (compile/calibration.py): pure fold of feedback history over
  family defaults (±0.02/event, clamp default ±0.1; monotone/bounded/
  convergent via hypothesis); snapshot into manifest["thresholds"] at render,
  pinned at verify; `plan` previews live calibration.
- Synthetic pipeline serves the new checks: fake backend paints appearance
  vectors; detection = exact painted-identity match vs the label's pack.
- Real-ML: OpenClipAppearanceEmbedder + OwlV2ObjectDetector (lint/impl_ml.py),
  scripts/smoke_ml.py, docs/ml-setup.md; [ml] grew torch/open-clip/transformers.

## Known gaps / TODOs
- Style obligations stay unchecked in the FAKE pipeline (nothing frame-wide to
  embed; lint fixtures cover the path) — src/raccord/lint/synthetic.py.
- Character-color obligations still unchecked (ColorLightingCheck serves
  locations only) — src/raccord/lint/color.py.
- scripts/smoke_ml.py + OWLv2/open_clip API use untested without the [ml] env.
- Real HTTP ComfyClient still missing (src/raccord/cli/backends.py); ladder
  steps 4–5 deferred (orchestrate/ladder.py); registry `capabilities` column
  write-only; wardrobe/lighting_setup descriptors undefined; no EDL/OTIO (L5).
- CLI has no reject path (calibration's "tighten" only reachable via store API).

## Next milestone: M6 (spec pending)
Blueprint remainders, likely: geometry/screen-grammar + intra-clip stability
checks, semantic judge (escalation-only VLM), ladder steps 4–5, real
ComfyClient, L5 export (EDL/FCPXML/OTIO). First steps once the spec lands:
read it against BLUEPRINT L4/L5, then plan per /milestone.

## Session decisions not yet in BLUEPRINT/ADRs (ADR candidates)
- Step-3 semantics: same attempt (seed frozen), hardening carried forward,
  bounded by tail candidates (8) + gpu budget; fires only after steps 1–2.
- chain_rank + thresholds are manifest extras; rerender replays both.
- Calibration is derived state (fold over verdicts_feedback join) — no v5
  schema; overrides detected by classification (accept on repairable/fail),
  not the "override: " note.
- LADDER_ADDRESSABLE grew appearance/prop_presence/prop_custody; scene-level
  faults re-seed but never drive hardening hints.
- Synthetic detection uses CURRENT state pack refs (matches the "canonical
  embeddings are always current" precedent).

Tree is clean and M5 is committed — no /checkpoint needed. Run /clear before
the next milestone prompt.
