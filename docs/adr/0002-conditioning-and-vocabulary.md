# ADR 0002 — Conditioning ownership, vocabularies, and provenance (M2)

- Status: accepted
- Date: 2026-07-05

## Context

M2 built the conditioning compiler and the ComfyUI adapter. An adversarial
review surfaced several places where the initial implementation let
unconstrained inputs or ambiguous records undermine I2 (determinism), I3
(immutability), or I6 (prompts are compiler artifacts). This ADR records the
resulting decisions so M3+ inherits them deliberately.

## Decisions

1. **Closed vocabularies for anything that reaches a prompt (I6).**
   Camera motion is a `Motion` model (`move`/`speed` enums) rendered to
   canonical text by the compiler — the free-text `motion_note` prompt
   side door is gone. Identity-critical descriptor attributes (hair
   length/style, eye color, build, age band, skin tone) are `Literal`
   vocabularies; free-form strings remain only where vocabulary is
   genuinely unbounded (distinguishing marks, materials, lens language),
   and those fields never bypass the identity templates.

2. **Chain provenance is verified at compile time (I2/I3).** The chaining
   branch requires: the shot declares `parent_shot`; `parent_take.shot_id`
   matches it; and `content_id(parent_video)` equals the parent take's
   output blob hash. A declared parent without an accepted take refuses to
   compile rather than silently downgrading to T2V.

3. **Take manifests are lossless.** `model_hashes` is a list of full pins
   ({name, role, entity_id, content_hash, weight}), never a name-keyed
   dict; registry registration enforces one (family, role, name, entity)
   binding and a real sha256 at registration time; one base model per role
   per family.

4. **Backend polling is status-based with wall-clock budgets.**
   `ComfyClient.status` distinguishes queued/running/done/failed;
   `collect` uses an injectable clock/sleep with a timeout sized for
   overnight renders — never a poll counter.

5. **Capability profiles ship as package data in M2.** The registry's
   `capabilities` column stays (blueprint: registry-recorded profiles) but
   is not consumed yet; the M3 device-profile-aware scheduler decides the
   overlay semantics. Until then `compile/data/<family>.json` is
   authoritative.

6. **Row ids in world-scoped hashes.** ULIDs appear in snapshot hashes and
   world versions, pinned by the immutable event log (see core/ids.py).
   They must never feed conditioning *content* or seed derivation beyond
   ids' role as stable identifiers — `derive_seed` uses ids, sorted, plus
   an explicit attempt (I7); nothing else about ids may influence bundles.

## Consequences

- Prompt wording changes are template/data-file changes with version
  bumps, reviewable in git — never user edits (I6 stays structural).
- `raccord rerender` (M3+) can trust manifests: every pinned weight is
  recorded, chain frames trace to verified parent takes.
- Registering a hashless or duplicate model fails fast at the API instead
  of poisoning compiles later.
