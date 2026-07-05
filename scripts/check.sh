#!/usr/bin/env bash
# Full verification suite. Must stay green at all times (see CLAUDE.md).
set -euo pipefail
cd "$(dirname "$0")/.."

uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
uv run pytest -q
