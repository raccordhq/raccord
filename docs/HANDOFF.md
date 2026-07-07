# Handoff

> Read this first in every new session. Overwritten by /handoff.

## Current milestone + status
M10 done, tagged v0.2.0 — **blueprint Phase 2 complete**. check.sh green
(ruff, mypy --strict, 546 CPU-only tests + 1 designed skip: hunyuan i2v
conformance). No M11 spec exists (docs/milestones/M11.md) — Phase-3
milestones arrive as specs via the same prompt pattern; stop and say so if
asked to implement one early.

## Just completed (this session, M10)
- `raccord.api` (src/raccord/api.py): the ONE semver-committed public
  facade (docs/api.md) — open_project, compile_shot, shot_contract,
  calibrated_thresholds, world_at, lint_take (take-bytes mode = pipeline
  re-verify; frames mode via new lint/ports.py `FrameVerifier`),
  enqueue_render, run_pending, enqueue_repair, accept/override_take,
  rerender_take, persist_take (external-render round-trip), blob_bytes,
  plus re-exported value types. Backend wiring absorbed here
  (cli/backends.py deleted); ProjectConfig moved cli/config.py →
  core/config.py.
- Layer map reshaped (CLAUDE.md updated): cli→api,export,report,ui,world,
  core; ui→api,report,world,core; api→everything below. NO
  compile/lint/orchestrate/adapters/repair import anywhere under cli/ or
  ui/ — the M9 ui/facade.py orchestrate exemption is GONE
  (tests/test_architecture.py: facade-only test + api as a single-module
  layer + node-pack import test).
- ui/facade.py `OrchestratorFacade` now holds only the daemon shape
  (worker thread, EventBus, kicks) with injectable plan_render/plan_repair/
  run_batch callables defaulting to api functions; ui/data.contract_json is
  pure shaping over api.shot_contract.
- comfyui_raccord/ (top level): RaccordProject, RaccordCompileShot
  (positive/negative/references IMAGE/lora JSON/seed/chain IMAGE),
  RaccordContract, RaccordLint (classification/score/diagnosis),
  RaccordPersistTake (video_path or frames[needs [ml] imageio]);
  conversions localized + guarded in convert.py; imports with no
  ComfyUI/torch; docs/comfyui-nodes.md has install + node reference +
  example workflow JSON. check.sh + mypy + ruff now cover the pack.
- Acceptance evidence: node compile byte-stable (tests/comfyui);
  RaccordLint drift-fixture classification AND worst-score parity with a
  real orchestrator run through ONE shared verify_frames instance;
  api.compile_shot(attempt=1) bundle-hash == pipeline take manifest hash.

## Known gaps / TODOs
- Real HTTP ComfyClient still unwired (api.py `_wire_backend` refuses
  comfyui; serve/render --backend comfyui refuse); ltx2/hunyuan workflow
  graphs unvalidated against real ComfyUI node packs. The node pack's
  `backend` input inherits this: only "fake" wires today.
- No frames-first verifier ships for any family (BackendWiring.
  frame_verifier=None; the synthetic clip format is bytes-native by
  design). RaccordLint in a real ComfyUI graph therefore needs the real-ML
  frame stack — natural companion to the ComfyClient work.
- RaccordPersistTake frames route needs imageio ([ml]); untested without
  it beyond the refusal path. `convert.frames_to_video_bytes` encode
  kwargs unvalidated against a real imageio install.
- Prop (inpaint) repairer unwired; judge unwired in SyntheticVerifier;
  JudgeConfig still not threaded into VerdictEngine.
- UI: no take-reject button; daemon embeddings refresh is synthetic-stack
  only (api._refresh_embeddings, runs inside enqueue_render/run_pending).
- Carried: intra-clip stability check (blueprint L4); character-color
  obligations unchecked; geometry/axis/style unchecked in fake pipeline;
  wardrobe/lighting_setup descriptors; registry capabilities column
  write-only; scripts/smoke_ml.py untested without [ml].

## Next: Phase-3 horizon (specs pending — do not start without one)
Blueprint remainders + Phase-3 candidates, roughly in dependency order:
1. Real HTTP ComfyClient + real-ML frame verifier stack (closes the oldest
   gap; makes the node pack + `raccord render --backend comfyui` real).
2. Multi-entity interaction checks (blueprint L4 growth).
3. Audio continuity.
4. Cloud adapters via the same BackendAdapter interface.
5. Drift-correction dataset mining (accept/override history → finetune
   data).
Specs follow the same prompt pattern (docs/milestones/M<n>.md); PROGRESS.md
tracks status.

## Session decisions not yet in BLUEPRINT/ADRs (ADR candidates)
- raccord.api is THE compatibility surface from v0.2.0; everything else
  explicitly internal (docs/api.md). Facade functions open per-call
  store/queue connections; `Project` is immutable + thread-safe.
- open_project wires the backend eagerly (fail-fast for daemon/nodes) and
  registers the fake checkpoint pin — required so facade-compiled bundles
  hash identically to pipeline bundles (I2).
- lint_take never persists verdicts (inspection ≠ render); external takes
  stamp head world version + threshold snapshot at persist time so later
  lint judges them faithfully.
- comfyui_raccord ships in-repo (top level, outside the wheel) and is
  covered by check.sh; ComfyUI IMAGE conversion is duck-typed
  (detach/cpu/numpy) so torch is never imported outside guarded helpers.
