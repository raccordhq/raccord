<div align="center">

# Raccord

**The script supervisor for AI video.**

Define your world once. Render locally. Every frame verified.

[Docs](docs/) · [Blueprint](docs/BLUEPRINT.md) · [ComfyUI nodes](docs/comfyui-nodes.md) · [Python API](docs/api.md)

</div>

---

Raccord is a **local-first continuity engine for generative video**. You describe a
fictional world once as structured data — characters, props, locations, and the
events that change them. From that world Raccord deterministically compiles the
conditioning for every shot, drives your local video model, and then
machine-verifies every rendered clip against the world: catching identity drift,
wardrobe mutation, vanishing props, and lighting jumps, then auto-repairing or
flagging them before you ever watch the footage.

It is built for a solo creator with **one consumer GPU (24 GB class)** and an
overnight batch workflow.

Raccord is **not** a video model, **not** an editor (it exports EDL/OTIO toward
your NLE), **not** a prompt tool (prompts are compiler output), and **not**
cloud-dependent — your footage never leaves your machine.

## What it does

- **World as data** — entities with descriptors, reference images, and named
  states; state changes recorded as events at story positions. Event-sourced and
  replayable.
- **Deterministic compiler** — identical `(world version, shot, backend, attempt)`
  produces a byte-identical conditioning bundle and hash. Prompts are build
  artifacts, never hand-edited.
- **Local rendering** — drives Wan, LTX-2 and Hunyuan through adapters or ComfyUI.
- **Seven verification checks** — identity, appearance, prop, color, geometry,
  stability, and an optional semantic judge, each scored per-frame-window against
  the world.
- **Auto-repair** — failing takes climb a bounded escalation ladder
  (re-roll → re-seed → flag) with derived seeds, so repairs are reproducible.
- **Immutable, reproducible takes** — content-addressed store; every take carries
  a manifest that re-renders it bit-for-bit.
- **Exports** — OTIO, EDL and FCPXML toward your editor, verdicts as markers.

## Install

```bash
pip install raccord              # CLI + daemon (CPU)
pip install "raccord[ml]"        # + verification/render models (needs a GPU)
```

Or from source with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/raccordhq/raccord
cd raccord
uv sync --extra ml
uv run raccord --version
```

## Quickstart

```bash
raccord init rain-city && cd rain-city

raccord entity add character elena \
    --desc "courier, olive field jacket, black bob" \
    --ref refs/elena/*.png

raccord shot add 1.1 --scene "alley establish" --entities elena --frames 96

raccord render 1.1        # compile → render locally → verify → verdict
raccord report 1 --html   # continuity report for the scene
```

Queue a whole scene and sleep: `raccord render 1.*`. You wake to a report —
*31 passed, 6 auto-repaired, 3 need eyes.*

## Architecture

Strict downward-only imports; `src/raccord/api.py` is the **one** public,
semver-committed facade (see [docs/api.md](docs/api.md)):

```
cli → api, export, report, ui, world, core
ui  → api, report, world, core
api → adapters, orchestrate, repair, report, compile, lint, world, core
report → lint, world, core        repair → lint, world, core
export → world, core              lint   → world, core
orchestrate → compile, lint, world, core
compile → world, core             adapters → compile, core
world  → core                     core → (nothing)
```

The top-level `comfyui_raccord/` node pack imports **only** `raccord.api`.

### Invariants

- **I1** Layer imports flow downward only; no cycles.
- **I2** Determinism: identical inputs → byte-identical bundle + hash (property-tested).
- **I3** Takes and blobs are immutable; the store is content-addressed.
- **I4** Two clocks: story-order state resolution vs wall-clock versioning.
- **I5** Every external model sits behind a `Protocol` with a deterministic fake — tests need no GPU and no network.
- **I6** Prompts are compiler artifacts; no user-facing prompt editing.
- **I7** All randomness derives from the seed policy.

## Documentation

| | |
|---|---|
| [docs/BLUEPRINT.md](docs/BLUEPRINT.md) | Authoritative milestone spec |
| [docs/api.md](docs/api.md) | `raccord.api` public facade |
| [docs/comfyui-nodes.md](docs/comfyui-nodes.md) | ComfyUI node pack reference |
| [docs/ml-setup.md](docs/ml-setup.md) | ML dependencies & VRAM guidance |
| [docs/adr/](docs/adr/) | Architecture decision records |
| [docs/PROGRESS.md](docs/PROGRESS.md) | Milestone status |

## Development

Uses [uv](https://docs.astral.sh/uv/), [ruff](https://docs.astral.sh/ruff/), and
pytest (+hypothesis). Every check runs on CPU with no network.

```bash
uv sync
./scripts/check.sh     # ruff + mypy --strict + pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full workflow.

## License

[MIT](LICENSE) © Raccord contributors. The core is free and open source, forever.
