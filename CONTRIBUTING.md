# Contributing to Raccord

Thanks for helping build Raccord. This guide covers the local setup and the
conventions the codebase holds itself to.

## Setup

Raccord uses [uv](https://docs.astral.sh/uv/) for environments and dependencies.

```bash
git clone https://github.com/raccordhq/raccord
cd raccord
uv sync              # base + dev tools
uv sync --extra ml   # add ML deps if you touch adapters/checks (needs a GPU)
```

## The one command

Keep this green before every commit:

```bash
./scripts/check.sh
```

It runs `ruff` (lint + format), `mypy --strict`, and the full `pytest`
(+hypothesis) suite. **Tests must pass on CPU with no network** — that is a hard
rule (invariant I5), which is why every external model sits behind a `Protocol`
with a deterministic fake.

## Coding standards

- Fully typed; `mypy --strict` must pass. Small, focused modules.
- Google-style docstrings on all public API.
- Heavy ML dependencies live only in the `[ml]` optional extra and are imported
  **only** inside adapter/check implementation modules behind ports.
- Never call `random` / `np.random` without a seed derived from the seed policy
  (invariant I7).

## Architecture rules

Imports flow **downward only** through the layer map (see the README and
`docs/BLUEPRINT.md`). `src/raccord/api.py` is the single public facade — the CLI,
UI and ComfyUI node pack reach the inner layers only through it. Please don't add
cross-layer or upward imports; CI enforces the boundaries.

The invariants **I1–I7** in the README are load-bearing. If a change appears to
require breaking one, open an issue first — it usually means the design needs a
conversation, not an exception.

## Commits & PRs

- [Conventional Commits](https://www.conventionalcommits.org/): e.g.
  `feat(world): event-sourced world store`, `fix(lint): off-by-one in prop span`.
- One logical change per PR; keep `scripts/check.sh` green.
- New behavior ships with tests. Determinism-sensitive code should have a
  hypothesis property test where practical.

## Reporting bugs

Open an issue with the smallest reproducer you can, the `raccord --version`, and
the relevant take manifest (`raccord take show <id>`) when a verdict is involved —
manifests make continuity bugs reproducible.
