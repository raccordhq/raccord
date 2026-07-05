# Handoff

> Read this first in every new session. Overwritten by /handoff.

## Current milestone + status
M3 and M4 done, committed (`2c48416`, `69641cb`), tagged **v0.1.0** — Phase 0
complete. Working tree clean; check.sh green (ruff, mypy --strict, 279
CPU-only tests). M5 is next; its spec (docs/milestones/M5.md) does not exist
yet — stop and say so if asked to implement it before the spec arrives.

## Just completed (this session)
- M3: continuity linter v0 — IdentityCheck (detect→IoU track→embed→cosine
  assignment→drift spans), pure-numpy ColorLightingCheck (canon + sibling
  stats), VerdictEngine (repairable = localized ladder-addressable spans),
  TailStabilityScorer fulfilling the M2 FrameScorer port, verdict/feedback
  persistence (schema v3), [ml]-guarded SCRFD/ArcFace wiring.
- M4: persistent JobQueue + phase scheduler with ladder steps 1–2 and hard
  budgets → fail(needs_human); compile hardening hook; fake backend +
  synthetic verifier pipeline; typer CLI (init…rerender, take accept/
  override); worst-first HTML report with SVG sparklines.
- Both went through multi-agent adversarial review; all confirmed findings
  fixed — headline: chained children now re-point their dependency edge to
  the ladder retry's verify job instead of permanently failing.

## Known gaps / TODOs
- Real HTTP ComfyClient still missing; `render --backend comfyui` errors
  clearly (src/raccord/cli/backends.py; port in src/raccord/adapters/ports.py).
- Ladder steps 3–5 deferred (src/raccord/orchestrate/ladder.py): chain-frame
  substitution, targeted repair, human queue.
- Appearance + prop-presence checks missing: character color and prop
  obligations surface as "unchecked" in verdicts (src/raccord/lint/verdict.py).
- Calibration is data-only: verdicts_feedback rows accumulate, no logic yet
  (src/raccord/world/schema_v3.sql; M5).
- Registry `capabilities` column still write-only (ADR-0002 §5); scheduler
  reads the family data file instead (src/raccord/orchestrate/scheduler.py).
- Fake backend reproduces identity exactly only when a state's selected refs
  equal its pack (src/raccord/adapters/fake_backend.py, documented).
- Wardrobe/lighting_setup descriptors undefined; scenes table unused; no
  EDL/OTIO export yet (L5). `render` always re-renders matching shots.

## Next milestone: M5 (appearance/prop checks, ladder 3, calibration)
Likely first steps once docs/milestones/M5.md lands:
1. Appearance check behind a DINOv2/SigLIP-class port + fake (serves the
   currently-unchecked character color/appearance obligations).
2. Prop presence via an open-vocab detector port (contract-driven queries).
3. Ladder step 3 (chain-frame substitution) in orchestrate/ladder.py.
4. Threshold calibration from verdicts_feedback accept/override history.

## Session decisions not yet in BLUEPRINT/ADRs (ADR candidates for M5)
- needs_human = verdict classification "fail" + diagnosis prefix
  "needs_human:" + job outcome; the schema CHECK enum is unchanged.
- lint consumes L2 contracts via structural protocols (ContractView) to
  honor I1; consider moving contract types to core — report hits the same
  wall in M5.
- `take override` records feedback action "accept" with an "override:" note;
  there is no reject path in the CLI yet.
- Take manifests carry extras (attempt, project_id, family, hardening,
  chain_source_take, gpu_seconds, rerender_of) that rerender depends on.
- Verify recompiles the contract at the take's stored world_version (I4),
  but canonical embeddings are always current — they are derived data.
- Ladder attribute policy: identity→marks (fallback eyes), color→palette.
- Still un-ADR'd from M1/M2: create_entity auto-creates a "default" state;
  snapshot hashes are content-only while versions hash stored payload bytes.

No /checkpoint needed — the tree is clean and both milestones are committed
and tagged. Run /clear before the next milestone prompt.
