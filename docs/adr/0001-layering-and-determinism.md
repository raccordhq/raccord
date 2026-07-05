# ADR 0001 — Layering and determinism

- Status: accepted
- Date: 2026-07-05

## Context

Raccord's product promise (docs/BLUEPRINT.md) is that continuity is a
guaranteed, inspectable property: conditioning is compiled deterministically
from a versioned world, every render is machine-verified locally, and every
take reproduces bit-for-bit from its manifest. Those guarantees only hold if
they are structural — enforced by the dependency graph, the type system, and
the test strategy — rather than by convention.

## Decision

The codebase is organized as strict layers with downward-only imports:

```
cli         → any
report      → lint, world, core
lint        → world, core
orchestrate → compile, lint, world, core
compile     → world, core
adapters    → compile, core
world       → core
core        → nothing
```

The following invariants are binding for all library code in this repository:

- I1 Layer imports flow downward only (rule above). No cycles.
- I2 Determinism: identical (world version, shot, backend, attempt) → byte-identical conditioning bundle and identical bundle hash. Property-tested with hypothesis.
- I3 Takes and blobs are immutable; blob store is content-addressed; nothing is ever overwritten or deleted by library code.
- I4 Two clocks: story-order state resolution vs wall-clock versioning; compiler must query world "as of" story position.
- I5 Every external model (generator, embedder, detector, VLM) sits behind a Protocol in the layer's `ports.py`, with a deterministic Fake in tests. Tests require NO GPU and NO network — CI-runnable on CPU.
- I6 Prompts are compiler artifacts; no user-facing prompt editing anywhere.
- I7 All randomness derives from the seed policy; `random`/`np.random` without a derived seed is forbidden in library code.

## Consequences

- Heavy ML dependencies live only in the optional `[ml]` extra and are
  imported only inside adapter/check implementation modules behind ports;
  the core library and the whole test suite run on CPU-only CI.
- Determinism is property-tested (hypothesis), not assumed; any source of
  entropy in library code must be derived from the seed policy.
- The blob store and take records are append-only. Deletion or GC, if ever
  added, is an explicit user-facing tool — never library behavior.
- Violations of I1–I7 are build failures, not style nits; /arch-review audits
  the tree against them.
