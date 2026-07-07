# CLAUDE.md — Raccord

Raccord is a local-first continuity engine for generative video: the user defines a fictional world once as structured data, every shot's conditioning is compiled deterministically from it, every rendered clip is machine-verified against it locally, and every take is exactly reproducible. Target user: a solo creator with one consumer GPU (24 GB class) and an overnight batch workflow. Raccord is NOT a video model, NOT an editor (it exports EDL/OTIO toward NLEs), NOT a prompt tool (prompts are compiler output), and NOT cloud-dependent.

## Where the truth lives (pointer hierarchy)
1. **docs/HANDOFF.md** — read FIRST in every new session; current state, gaps, next steps.
2. **docs/BLUEPRINT.md** — authoritative for all milestones; never modify it as a side effect of implementation work.
3. **docs/milestones/M\<n\>.md** — the spec for the task at hand (created by later prompts; if missing, stop and say so).
4. **docs/PROGRESS.md** — milestone status table; **docs/adr/** — architecture decisions.

## Layer map
Strict downward imports only: cli→api,export,report,ui,world,core; ui→api,report,world,core; api→adapters,orchestrate,repair,report,compile,lint,world,core; report→lint,world,core; repair→lint,world,core; export→world,core; lint→world,core; orchestrate→compile,lint,world,core; compile→world,core; adapters→compile,core; world→core; core→nothing. `src/raccord/api.py` is the ONE public facade (semver-committed, docs/api.md): cli and ui reach compile/lint/orchestrate/adapters/repair only through it. The top-level `comfyui_raccord/` node pack imports ONLY raccord.api.

## INVARIANTS
- I1 Layer imports flow downward only (rule above). No cycles.
- I2 Determinism: identical (world version, shot, backend, attempt) → byte-identical conditioning bundle and identical bundle hash. Property-tested with hypothesis.
- I3 Takes and blobs are immutable; blob store is content-addressed; nothing is ever overwritten or deleted by library code.
- I4 Two clocks: story-order state resolution vs wall-clock versioning; compiler must query world "as of" story position.
- I5 Every external model (generator, embedder, detector, VLM) sits behind a Protocol in the layer's `ports.py`, with a deterministic Fake in tests. Tests require NO GPU and NO network — CI-runnable on CPU.
- I6 Prompts are compiler artifacts; no user-facing prompt editing anywhere.
- I7 All randomness derives from the seed policy; `random`/`np.random` without a derived seed is forbidden in library code.

## Coding standards
- Fully typed; `mypy --strict` must pass. Small, focused modules.
- Google-style docstrings on all public API.
- Heavy ML deps live only in the `[ml]` optional extra and are imported only inside adapter/check implementation modules behind ports (I5).
- Tooling: uv for env/deps, ruff for lint+format, pytest (+hypothesis) for tests.

## Workflow
- Work milestone-by-milestone via the slash commands: /milestone, /checkpoint, /arch-review, /handoff.
- Always leave `scripts/check.sh` green.
- Conventional commits (e.g. `feat(world): M1 event-sourced world store`).
