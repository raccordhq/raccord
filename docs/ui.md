# The raccord daemon and web UI (M9)

`raccord serve [--port 8787] [--host 127.0.0.1] [--backend fake]` starts a
single-process local daemon: a JSON API, server-rendered pages, and a
background orchestrator worker thread consuming the project's persistent
job queue. The static HTML report (`raccord report`) remains for headless
runs; this UI supersedes it interactively.

> **No authentication.** The daemon trusts whoever can reach it and binds
> to `127.0.0.1` by default. Do not bind it to a public interface: anyone
> who can reach the port can read the whole project and enqueue GPU work.
> Raccord is local-first; the daemon is a local cockpit, not a web service.

## Screens

- **Dashboard** (`/`) — shots × latest verdict, worst-first; identity
  drift trend per character across story order; attempts and GPU-minutes;
  per-shot render button. Live-refreshes on worker `batch_done` events.
- **Take room** (`/takes/<id>`) — the take's video (streamed from the CAS
  with HTTP Range support), a check-curve heatmap strip aligned to the
  timeline with failing spans shaded, side-by-side canonical references
  and adjacent PASSING takes, and the four actions: accept, override,
  re-roll, repair.
- **World browser** (`/world`) — entities, states, reference packs, rules,
  and the continuity timeline (state switches, rule spans, retirements).
- **Contract preview** (`/shots/<id>/contract`) — the shot's compiled
  obligations with rule provenance and calibrated thresholds, BEFORE
  rendering.

The frontend is deliberately buildless: Jinja2-served pages, vanilla JS
`fetch`/`EventSource`, and inline SVG charts from `raccord.report.svg`.
No node toolchain, no bundler. SSE uses plain `StreamingResponse` (no
`sse-starlette` dependency).

## API

Read-mostly:

| Endpoint | Returns |
|---|---|
| `GET /api/project` | project id, family, rollup counts |
| `GET /api/shots?order=worst\|story` | verdict summaries per shot |
| `GET /api/takes/<id>` | manifest, verdicts, score curves as arrays |
| `GET /api/world` | entities/states/packs/rules/timeline |
| `GET /api/contracts/<shot>` | obligations with M6 rule provenance |
| `GET /blobs/<sha256>` | CAS bytes; honors `Range` (206/416) |
| `GET /api/events` | SSE stream of worker progress events |

The ONLY mutations:

| Endpoint | Effect |
|---|---|
| `POST /api/takes/<id>/accept` `{note}` | records human acceptance (M5 calibration) |
| `POST /api/takes/<id>/override` `{reason}` | accepts DESPITE the verdict |
| `POST /api/shots/<id>/render` | enqueues generate+verify (ladder/budgets apply) |
| `POST /api/takes/<id>/repair` | enqueues a ladder-4 repair, if eligible |

Accept/override run through `raccord.report.feedback` — the exact code
path of `raccord take accept|override`, so threshold calibration cannot
diverge between surfaces. Errors map to 404 (unknown id) or 409 (refused
action, e.g. an ineligible repair) with a human-readable `detail`.

## Layering

`ui → report, orchestrate, compile, lint, world, core`, and orchestrate is
reachable ONLY through `raccord/ui/facade.py` (architecture-tested). The
cli layer wires the concrete backend into the facade's orchestrator
factory; the worker thread owns its own SQLite connections.
