# Progress

Milestone status. Index in [MILESTONES.md](MILESTONES.md); detailed specs in docs/milestones/.

| Milestone | Status      | Date | Notes |
|-----------|-------------|------|-------|
| M1        | done        | 2026-07-05 | core domain + event-sourced WorldStore (L1); wardrobe/lighting_setup descriptors deferred |
| M2        | done        | 2026-07-05 | conditioning compiler (6 passes) + ComfyUI/Wan adapter on fakes; see ADR-0002; real HTTP ComfyClient deferred |
| M3        | done        | 2026-07-05 | continuity linter v0: Identity + ColorLighting checks, VerdictEngine, tail-stability FrameScorer, verdicts_feedback (schema v3); real ML behind [ml] (docs/ml-setup.md); multi-agent adversarial review fixed 5 confirmed findings; character-color/prop obligations unchecked until later checks |
| M4        | done        | 2026-07-05 | orchestrator (persistent queue, phase scheduler, ladder 1–2, budgets→needs_human), typer CLI, HTML report; fake backend + synthetic verifier pipeline; tagged v0.1.0 — **Phase 0 complete**; real HTTP ComfyClient still deferred |
| M5        | done        | 2026-07-06 | appearance/style + prop-presence/custody checks (ObjectDetector port), ladder step 3 chain-frame substitution (same-attempt re-enqueue; bundle differs only in chain_frame), calibration v1 (pure fold over feedback history, thresholds pinned per take manifest), real-ML smoke path (scripts/smoke_ml.py: open_clip + OWLv2, excluded from CI); style obligations stay unchecked in the fake pipeline (fixture-covered); multi-agent review aborted on spend limit → inline self-review; 332 CPU-only tests green |
| M6        | done        | 2026-07-06 | rules in full: typed union (world/rules.py, content-hashed ids), story-scoped RuleRetired (fold resolves rules as-of story pos, I4), both-direction lowering (contract obligations with RuleProvenance + rule-adjusted thresholds; custody holding-phrases into holder identity blocks, axis/lighting hints into motion block); GeometryScreenGrammarCheck (DepthEstimator/PoseEstimator ports; declared + established-by-first-pass axis frozen on scene row via schema v5, eyelines vs sibling takes, depth-layout signatures); custody grew holder adjacency; CLI rule add/list/retire, timeline, plan --explain; real-ML depth/pose impls deferred, geometry unchecked in fake pipeline (fixture-covered); 383 CPU-only tests green |
