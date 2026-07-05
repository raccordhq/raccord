"""Per-model-family defaults and family-scoped packaged resources."""

import json
import re
from importlib import resources

from raccord.compile.models import FamilyDefaults
from raccord.core.errors import UnknownModelFamilyError

_FAMILY_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_CACHE: dict[str, FamilyDefaults] = {}


def read_family_text(relative_dir: str, family: str, suffix: str) -> str:
    """Read a family-scoped packaged file (data file, identity template).

    Raises:
        UnknownModelFamilyError: If the family name is malformed or no file
            exists for it.
    """
    if not _FAMILY_RE.match(family):
        raise UnknownModelFamilyError(f"invalid family name: {family!r}")
    node = resources.files("raccord.compile")
    for part in relative_dir.split("/"):
        node = node / part
    try:
        return (node / f"{family}{suffix}").read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise UnknownModelFamilyError(family) from exc


def load_family_defaults(family: str) -> FamilyDefaults:
    """Load the shipped defaults for a model family (cached).

    Raises:
        UnknownModelFamilyError: If no data file exists for ``family``.
    """
    if family not in _CACHE:
        defaults = FamilyDefaults.model_validate(
            json.loads(read_family_text("data", family, ".json"))
        )
        if defaults.family != family:
            raise UnknownModelFamilyError(
                f"data file for {family!r} declares family {defaults.family!r}"
            )
        _CACHE[family] = defaults
    return _CACHE[family]
