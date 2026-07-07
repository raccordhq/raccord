# Handoff

> Read this first in every new session. Overwritten by /handoff.

## Current milestone + status
M9 done, committed (`0dc5b16`). check.sh green (ruff, mypy --strict, 513
CPU-only tests + 1 designed skip: hunyuan i2v conformance). Tree clean.
M10 has no spec yet (docs/milestones/M10.md) — stop and say so if asked
to implement it early.

## Just completed (this session)
- Daemon: `raccord serve` (cli/app.py `_daemon_app`) — FastAPI/uvicorn,
  localhost, NO auth (docs/ui.md); JSON API + pages + worker thread in
  ui/server.py, ui/pages.py, ui/facade.py, ui/data.py, ui/events.py.
- API: project / shots (worst-first param) / takes (curves as arrays) /
  world / contracts (M6 provenance); /blobs/<sha> honors HTTP Range
  (206/416, magic-byte content types); /api/events is SSE from a new
  scheduler `on_progress` hook through a replaying EventBus.
- Screens (Jinja2 + vanilla JS + inline SVG, buildless): dashboard
  (worst-first, per-character drift trends, GPU-minutes, render button),
  take room (video, check-curve heatmap with failing spans shaded, canon
  + adjacent-passing panes, accept/override/re-roll/repair), world
  browser, contract preview.
- Shared paths: report/feedback.py (CLI + API accept/override — function
  identity + threshold parity tested); orchestrate/actions.py
  `enqueue_repair_for_take` (ladder-4 gates over stored verdicts, via new
  lint `verdict_from_record`); extractions report/svg.py (+ heatmap),
  report/rows.py, report/worldtext.py; new ui layer — orchestrate ONLY
  via ui/facade.py (tests/test_architecture.py), CLAUDE.md map updated.

## Known gaps / TODOs
- Real HTTP ComfyClient still unwired (cli/backends.py raises for
  comfyui; serve --backend comfyui refuses); ltx2/hunyuan workflow graphs
  unvalidated against real ComfyUI node packs.
- Prop (inpaint) repairer unwired (cli/backends.py: identity+color only);
  judge unwired in SyntheticVerifier (lint/synthetic.py); JudgeConfig not
  threaded from cli/app.py into VerdictEngine.
- UI: no take-reject button (feedback API supports it — dashboard/take
  room only accept/override); daemon embeddings refresh runs per batch in
  the cli factory (cli/app.py `_daemon_app`), synthetic stack only.
- Carried: intra-clip stability check (blueprint L4); character-color
  obligations unchecked (lint/color.py = locations); geometry/axis/style
  unchecked in fake pipeline; wardrobe/lighting_setup descriptors;
  registry capabilities column write-only; scripts/smoke_ml.py untested
  without [ml].

## Next milestone: M10 (spec pending)
Blueprint remainders, likely: real HTTP ComfyClient (render the three
families for real, honoring the reproducibility guard), intra-clip
stability check (also scores chain candidates), ComfyUI node pack or
Python API mirroring the CLI. Read the spec against BLUEPRINT L2–L4.

## Session decisions not yet in BLUEPRINT/ADRs (ADR candidates)
- Daemon trust model: no auth, localhost bind; UI is a local cockpit,
  never a web service (docs/ui.md).
- SSE via plain StreamingResponse (no sse-starlette); EventBus keeps a
  bounded replay (256) so late/reconnecting subscribers see history —
  duplicates tolerated because events drive refreshes, not state.
- UI repair eligibility reads the latest verdict CARRYING CHECKS (the
  budget-exhaustion "fail" row on top never blocks a human repair).
- Worker owns per-thread store/queue; cli injects an orchestrator
  factory; backend wiring never crosses into the ui layer (I1).
