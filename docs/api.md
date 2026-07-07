# raccord.api — the supported public surface

`raccord.api` is the ONE public door into raccord (M10). From **v0.2.0** its
functions are semver-committed: breaking changes bump the major/minor
version and are called out in release notes. **Everything outside
`raccord.api` is internal** — layer modules (`raccord.compile`,
`raccord.lint`, `raccord.orchestrate`, …) may change without notice. The
CLI, the web daemon, and the `comfyui_raccord` node pack all route through
this module (architecture-tested), so anything they can do, you can do from
Python.

All functions take a `Project` handle first (from `open_project`). The
handle is immutable and connection-free: SQLite connections are opened per
call, so it is safe to share across threads. Errors are `RaccordError`
(domain refusals; `NotFoundError` subclass for missing ids) — both
re-exported here.

```python
from raccord import api

project = api.open_project("~/films/noir-short")
bundle, contract = api.compile_shot(project, shot_id, attempt=1)
```

## Functions

### `open_project(path, *, backend=None) -> Project`
Open an initialized project (`raccord init` created it). `backend`
(`"fake" | "comfyui"`) overrides the config's `default_backend`; the choice
is validated eagerly — an unknown or unwired backend fails here, not
mid-render. The returned `Project` carries `root`, `config`, `backend`,
and `family`.

```python
project = api.open_project(".", backend="fake")
```

### `compile_shot(project, shot_id, backend=None, attempt=0) -> (ConditioningBundle, ContinuityContract)`
Compile one shot's conditioning exactly as the render pipeline does — same
passes, same seed policy, same registry pins, world resolved AT the shot's
story position (I4). Identical inputs return byte-identical bundles (I2);
the pipeline's first render is `attempt=1`. Chained shots resolve their
chain frame from the parent's latest passing take (and refuse without one —
use `shot_contract` for pre-render inspection).

```python
bundle, contract = api.compile_shot(project, shot, attempt=1)
print(bundle.seed, bundle.identity_blocks)
```

### `shot_contract(project, shot_id) -> ContinuityContract`
The contract preview: obligations compiled at the head world version with
calibrated thresholds — what the next render would be judged against.
Works on unrendered and chained shots.

```python
print(api.shot_contract(project, shot).render_text())
```

### `calibrated_thresholds(project) -> dict[str, float]`
Per-check thresholds after folding the project's accept/override history
over the family defaults (M5) — the base values contract obligations use.

### `world_at(project, story_pos) -> WorldSnapshot`
The bible resolved as of a story position (two clocks, I4): entity states
reflect every world event at or before the position, rules are
active-as-of it.

```python
snapshot = api.world_at(project, "4.2")
elena = next(e for e in snapshot.entities if e.name == "Elena")
print(elena.active_state().name)
```

### `lint_take(project, take_id=None, *, shot_id=None, frames=None, verifier=None) -> Verdict`
Judge a take — or external frames — against its contract. Two modes, one
code path (the pipeline's own checks and verdict fusion):

- **`lint_take(project, take_id)`** re-verifies a stored take's bytes with
  the project's verifier stack against the contract rebuilt exactly as the
  pipeline built it (the take's own world version and threshold snapshot).
  Nothing is persisted — inspection, not a render.
- **`lint_take(project, shot_id=..., frames=...)`** judges pre-decoded
  frames (HxWx3 uint8 RGB numpy arrays; the ComfyUI node path) against the
  shot's current contract. Needs a `FrameVerifier` — pass `verifier`, or
  the backend wiring provides one where the family has a frames-first
  stack (the fake family is bytes-native and ships none).

```python
verdict = api.lint_take(project, take_id)
print(verdict.classification, verdict.diagnosis)
```

### `enqueue_render(project, pattern="*", *, shot_ids=None) -> dict[str, str]`
Plan attempt-1 generate+verify jobs for shots matching a story-position
glob (or an explicit id list). Returns `{shot_id: verify_job_id}` — empty
when nothing matches. Nothing runs until `run_pending`.

### `run_pending(project, *, on_progress=None) -> BatchReport`
Drain the job queue once: generate/verify/repair phases, the escalation
ladder, hard budgets — exactly the batch `raccord render` runs.
`on_progress(kind, payload)` taps the structured progress stream (the
daemon's SSE source). An empty queue returns an all-zero report.

```python
api.enqueue_render(project, "1.*")
report = api.run_pending(project)
print(report.generated, report.verified, report.needs_human)
```

### `enqueue_repair(project, take_id) -> RepairRequest`
Enqueue a ladder-4 targeted repair (+ re-verify) for a stored take, if
eligible — same gates as the scheduler (localized spans, registered
repairer, one repair per kind and attempt). Runs on the next `run_pending`.

### `accept_take(project, take_id, note="") -> VerdictRecord`
Record explicit human acceptance (M5 calibration data). Returns the
verdict it was recorded against.

### `override_take(project, take_id, reason) -> VerdictRecord`
Accept a take DESPITE its verdict (the override-to-accept path); the
reason is mandatory and feeds calibration.

### `rerender_take(project, take_id, backend=None) -> RerenderResult`
Reproduce a take from its manifest: recompile at the pinned world version,
refuse on bundle-hash mismatch (I2), render, and record a NEW take with
`rerender_of` provenance (I3). Returns `(take_id, bundle_hash)`.

### `persist_take(project, shot_id, video_bytes, *, source="external") -> str`
Round-trip an externally-rendered clip into the pipeline as an immutable,
content-addressed take (I3). The manifest records external provenance plus
the world version and threshold snapshot, so `lint_take`, accept/override,
and export treat it like any pipeline take; `rerender_take` refuses it
(there is no bundle to recompile).

### `blob_bytes(project, sha256) -> bytes`
Read one content-addressed blob (reference images, chain frames, take
outputs) by hash.

## Re-exported types

`Project`, `ProjectConfig`, `ConditioningBundle`, `ContinuityContract`,
`Obligation`, `RuleProvenance`, `Verdict`, `VerdictRecord`,
`WorldSnapshot`, `BatchReport`, `RepairRequest`, `RerenderResult`,
`FrameVerifier`, `StoryPos`, `OnProgress`, `RaccordError`,
`NotFoundError`, `BACKENDS` — import these from `raccord.api`, never from
inner layers.
