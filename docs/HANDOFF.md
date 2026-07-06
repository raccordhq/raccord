# Handoff

> Read this first in every new session. Overwritten by /handoff.

## Current milestone + status
M6 done, committed (`aaf5c85`). Working tree clean; check.sh green (ruff,
mypy --strict, 383 CPU-only tests). M7 has no spec yet
(docs/milestones/M7.md) — stop and say so if asked to implement it early.

## Just completed (this session)
- Rules in full (src/raccord/world/rules.py): typed union AxisOfAction /
  PropCustody / LightingContinuity / StyleLock, content-hashed ids
  (`r-<sha[:12]>`); RuleRetired grew optional story_pos and the fold
  resolves rules as-of story position (I4); schema v5 adds
  rules.retired_at + write-once scenes.axis.
- Both-direction lowering (compile/rulelower.py, contract.py, bundle.py):
  obligations carry RuleProvenance and rule-adjusted thresholds (lighting
  tightens color +0.10/+0.05/+0.02 by profile); custody appends
  template-mediated "holding <prop> (…)" to the holder's identity block
  inside the span only (property-tested bundle-hash gating); axis/lighting
  hint tokens join the motion block.
- GeometryScreenGrammarCheck (lint/geometry.py) behind new DepthEstimator /
  PoseEstimator ports: declared axis (convention: entity_a screen-left
  facing right) and established-by-first-pass axis frozen on the scene row
  by persist_verdict at the first "pass"; eyeline notes naming sibling
  takes; depth-layout signatures vs sibling passing takes. Unobservable
  takes surface unchecked, never false-fail.
- PropPresenceCheck custody grew holder adjacency (4 px margin); scene
  obligations dedupe via subject_id "scene:rule_id" (lint/props.py).
- CLI: rule add/list/retire [--at P], timeline [scene], plan --explain.

## Known gaps / TODOs
- No real-ML depth/pose impls behind the new ports (lint/impl_ml.py).
- Geometry/axis obligations unchecked in the synthetic fake-backend
  pipeline, like style (lint/synthetic.py); fixture tests cover them.
- Character-color obligations still unchecked (lint/color.py = locations).
- Scene-scoped StyleLock bounds obligations only; conditioning still
  auto-includes style entities everywhere (compile/passes.py).
- axis_of_action/geometry deliberately NOT ladder-addressable
  (lint/verdict.py LADDER_ADDRESSABLE).
- Established-axis singles: subjects absent from the frozen payload are
  unjudged (lint/geometry.py) — counterpart inference deferred.
- Carried from M5: real HTTP ComfyClient (cli/backends.py), ladder steps
  4–5 (orchestrate/ladder.py), registry capabilities write-only, wardrobe/
  lighting_setup descriptors, EDL/OTIO export (L5), CLI reject path,
  scripts/smoke_ml.py untested without [ml].

## Next milestone: M7 (spec pending)
Blueprint remainders, likely: intra-clip stability check, semantic judge
(escalation-only VLM), ladder steps 4–5 + targeted repair, real
ComfyClient, L5 export (EDL/FCPXML/OTIO). First steps once the spec lands:
read it against BLUEPRINT L4/L5, then plan per /milestone.

## Session decisions not yet in BLUEPRINT/ADRs (ADR candidates)
- Declared-axis orientation is a canonical convention, not stored geometry.
- Scene axis is derived verification state (scenes row), never event-log
  content — snapshot hashes unmoved; write-once, first "pass" wins.
- Custody inside span: visible prop must be adjacent to holder; absence
  complies (presence stays prop_presence's job); outside span = ban.
- Unknown rule kinds keep legacy generic lowering; malformed known kinds
  fail loudly at compile.

Tree is clean and M6 is committed — no /checkpoint needed. Run /clear
before the next milestone prompt.
