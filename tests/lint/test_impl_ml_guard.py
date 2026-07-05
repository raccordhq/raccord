"""The [ml] import guard: helpful failure without the extra installed (I5)."""

import importlib
import importlib.util

import pytest

from raccord.core.errors import RaccordError


def test_impl_ml_without_extra_raises_with_install_hint() -> None:
    if importlib.util.find_spec("insightface") is not None:
        pytest.skip("[ml] extra installed; the guard is not observable here")
    with pytest.raises(RaccordError, match=r"\[ml\]"):
        importlib.import_module("raccord.lint.impl_ml")
