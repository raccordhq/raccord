"""Reproducibility guard: bundles lower only against pinned models (M8, I2).

Bundles compiled through the CLI reference registered models by
construction (pass 4 reads the registry), so this guard protects the other
paths: rerendering a take whose manifest predates a registry change, and
direct API misuse. ``PinnedModel`` is structural so the guard needs no
world-layer import (I1): the CLI passes the store's registry rows, tests
pass anything with the same fields.
"""

from collections.abc import Sequence
from typing import Protocol

from raccord.compile.models import ConditioningBundle
from raccord.core.errors import ModelHashMismatchError, UnpinnedModelError


class PinnedModel(Protocol):
    """One pinned model as the guard sees it (subset of a registry row)."""

    @property
    def role(self) -> str:
        """Model role: checkpoint | lora | vae | text_encoder | embedding."""
        ...

    @property
    def name(self) -> str:
        """Display name the bundle pins the model under."""
        ...

    @property
    def content_hash(self) -> str:
        """Hex sha256 of the weight file."""
        ...


def validate_pins(bundle: ConditioningBundle, pinned: Sequence[PinnedModel]) -> None:
    """Refuse a bundle referencing unpinned or hash-mismatched models.

    Args:
        bundle: The bundle about to be lowered.
        pinned: The registry rows of the bundle's model family.

    Raises:
        UnpinnedModelError: If a bundle pin names a (role, name) the
            registry does not record.
        ModelHashMismatchError: If the registry records the model at a
            different content hash — the weight file changed since the
            bundle was compiled, so lowering would silently break
            reproducibility (I2).
    """
    by_key: dict[tuple[str, str], set[str]] = {}
    for row in pinned:
        by_key.setdefault((row.role, row.name), set()).add(row.content_hash)
    for pin in bundle.adapters:
        hashes = by_key.get((pin.role, pin.name))
        if hashes is None:
            raise UnpinnedModelError(
                f"{pin.role} {pin.name!r} is not pinned in the model registry for "
                f"family {bundle.model_family!r}; pin it with "
                f"'raccord model scan <weights-dir> --family {bundle.model_family}'"
            )
        if pin.content_hash not in hashes:
            recorded = ", ".join(sorted(hashes))
            raise ModelHashMismatchError(
                f"{pin.role} {pin.name!r}: bundle pins {pin.content_hash}, registry "
                f"records {recorded}; the weight file changed since this bundle was "
                "compiled — recompile against the current registry, or restore the "
                "original weights and re-run 'raccord model verify' (I2)"
            )
