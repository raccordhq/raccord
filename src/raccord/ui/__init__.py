"""L5 interactive UI (M9): local daemon serving the dashboard, take room,
world browser and contract preview over the project store.

The static HTML report (:mod:`raccord.report`) remains for headless runs;
this package supersedes it interactively. Layering: ``ui`` sits above
``report`` and may import ``orchestrate`` ONLY through
:mod:`raccord.ui.facade` (asserted in tests/test_architecture.py).
"""
