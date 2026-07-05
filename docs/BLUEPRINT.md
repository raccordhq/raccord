# Raccord Blueprint (condensed — authoritative for all milestones)

## Purpose
Generative video models are probabilistic; stories are not. Raccord makes continuity a guaranteed, inspectable property of a project: the user defines a fictional world once as structured data, every shot's conditioning is compiled deterministically from it, every rendered clip is machine-verified against it, and every take is exactly reproducible. Target user: solo creator, one consumer GPU (24 GB class), overnight batch workflow. Raccord is NOT a video model, NOT an editor (it exports EDL/OTIO toward NLEs), NOT a prompt tool (prompts are compiler output), NOT cloud-dependent (all verification runs locally).

## Object model
- Project → owns one World, one Script, a Model Registry, all Takes.
- World = versioned bible: Entities + Rules, evolving via World Events (event-sourced).
- Entity (Character | Prop | Location | Wardrobe | LightingSetup | Style) carries three synchronized representations: descriptor (structured attributes), reference pack (3–12 curated canonical images), embedding set (identity/appearance/color vectors computed from the pack). Editing one invalidates and rebuilds the others.
- Entity States: entities are state machines over story time ("Elena/default", "Elena/rain-soaked"); each state has its own pack + embeddings. World Events switch states at a story position ("4.2: jacket torn") — later shots condition on and verify against the new state.
- Rules: declarative constraints (axis-of-action per scene, prop custody spans, lighting continuity, style locks). Compile into conditioning hints AND linter checks.
- Script → Scene → Shot. A Shot holds intent only (entities present, framing, motion, story position, optional parent shot for chaining) — never prompt text.
- Continuity Contract: per-shot compiled list of verifiable obligations + thresholds. Human-readable. What a Take is judged against.
- Take: immutable render attempt = exact conditioning bundle + backend graph + model hashes + seed + output blob + Verdict.
- Verdict: per-check scores, per-frame drift curves, classification pass | pass-with-warnings | repairable | fail, diagnosis.

## Two clocks (never confuse)
Story order governs WHICH entity state applies to a shot. Wall-clock order governs versioning/reproducibility. A shot for scene 2 rendered today uses scene-2 world state, not the latest.

## Architecture — five layers (strict downward dependencies only)
L1 WorldStore: SQLite (WAL) for entities/states/events/rules/shots/takes/verdicts; vector index for embeddings; content-addressed blob store (files named by hash) for reference images and renders. Event-sourced world: current bible = fold over event log; any past version reconstructible.
L2 ConditioningCompiler: (Shot, World@story-version, backend) → hashed conditioning bundle, in fixed passes: entity resolution → identity-block assembly (descriptor rendered through per-model template; canonical wording, user never edits prompt text) → reference selection (framing-aware, within backend reference budget) → adapter stack (LoRAs pinned by hash+weight from Model Registry) → chain policy (chain frame = highest-verdict-scoring frame near end of parent take, not blindly last frame) → seed policy (seed = stable hash of project/shot/entity-set/attempt; never random). Bundle lowered by a BackendAdapter. Adapter interface: capabilities() / lower(bundle)->job / submit(job) / collect(job)->take. Primary adapter: ComfyUI (parameterized workflow-graph templates per model family: Wan 2.x T2V/I2V first; LTX-2, Hunyuan later). Cloud adapters fit same interface later.
L3 Orchestrator: persistent job queue (generate | verify | repair) honoring the shot dependency graph. VRAM scheduler batches by phase on single-GPU (render batch → unload generator → load verifier stack (~4–6 GB) → verify batch → decide repairs → reload), device-profile aware. Executes the escalation ladder with hard budgets (max attempts, max GPU-minutes per shot); exhausting budget is a normal visible outcome.
L4 ContinuityLinter: pluggable check suite; each check consumes (take frames, contract) and emits per-frame score curve + scalar verdict. Checks: identity (face detect+track+embed vs canonical identity vectors; ArcFace-class), appearance/style (DINOv2/SigLIP-class embeddings of subject crops + frames vs entity/style vectors), prop/presence (open-vocab detection driven by the contract; Grounding-DINO/OWLv2-class), color/lighting (histograms, white point, key direction vs scene siblings + location signature), geometry/screen-grammar (monocular depth + subject pose → axis-of-action, eyelines), intra-clip stability (embedding velocity, flow coherence; also scores candidate chain frames), semantic judge (small local VLM, constrained-JSON answers, invoked ONLY on escalation — arbitrates, never gates). VerdictEngine fuses scores against contract thresholds; thresholds ship as per-model-family defaults and are calibrated per project from human accept/override history.
L5 Review&Report: continuity dashboard (shots × verdicts, drift trends, worst-first), take room (video + check-curve heatmaps, side-by-side vs canon and adjacent passing shots, accept/re-roll/repair/override), world browser, contract preview (inspect obligations BEFORE rendering), export of accepted takes as files + EDL/FCPXML/OTIO manifest.

## Escalation ladder (ordered, bounded, cheaper-first)
1 re-seed (attempt-indexed) → 2 harden conditioning (fault-directed: promote failing attribute in identity block, swap in more specific references, nudge adapter weight) → 3 chain-frame substitution → 4 targeted repair pass (face restore/identity swap, localized video inpaint, scene-referred color match; repaired takes re-verified) → 5 human, with full diagnosis.

## Reproducibility
Every take stores a manifest: world version, shot hash, bundle hash, backend template+version, model/LoRA/VAE/text-encoder hashes, seed, sampler settings, verifier model hashes + thresholds. `raccord rerender <take>` reproduces bit-for-bit on same hardware class. Model Registry pins all weights by content hash and records per-family capability profiles (reference budget, max duration, I2V support, native resolution) consumed by compiler and adapters.

## Interfaces
Primary: CLI/daemon (raccord plan | render <pattern> | report | rerender). Desktop UI = local web app served by daemon (L5). ComfyUI node pack exposing compiler+linter as nodes (on-ramp). Python API mirroring CLI.

## Acceptance targets (product-level)
Catch rate ≥90% of human-confirmed continuity faults pre-flagged by linter; <5% of `pass` verdicts overridden; ≥60% of `repairable` resolved inside ladder; verification overhead <15% of total GPU time; 100% of takes re-render from manifest.
