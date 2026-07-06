"""Pass 2: identity blocks — descriptors rendered through per-family templates.

Prompts are compiler artifacts (I6): canonical wording lives in
``templates/identity/<family>.j2``, attribute order follows descriptor schema
declaration order, and nothing here is user-editable at run time.
"""

import jinja2

from raccord.compile.defaults import read_family_text
from raccord.compile.models import ResolvedEntity
from raccord.core.errors import RaccordError

_RENDERABLE_KINDS = frozenset({"character", "prop", "location", "style"})


def _promoted(segments: list[tuple[str, str]], promote: str) -> str:
    """Join labelled segments, moving the promoted one first (stable order).

    An empty or unknown ``promote`` key keeps the declaration order, so
    unhardened rendering stays byte-identical (I2).
    """
    order = sorted(range(len(segments)), key=lambda i: (0 if segments[i][0] == promote else 1, i))
    return "; ".join(segments[i][1] for i in order)


_ENV = jinja2.Environment(
    undefined=jinja2.StrictUndefined,
    autoescape=False,
    keep_trailing_newline=False,
)
_ENV.filters["promoted"] = _promoted
_CACHE: dict[str, jinja2.Template] = {}


def build_identity_block(
    resolved: ResolvedEntity,
    family: str,
    promote: str | None = None,
    carrying: tuple[str, ...] = (),
) -> str:
    """Render one entity's canonical identity text for a model family.

    Args:
        resolved: The entity with its story-position-active state.
        family: Model family selecting the template.
        promote: Hardening hint (ladder step 2): move this attribute segment
            to the front of the block. ``None``/unknown keys are a no-op.
        carrying: Custody phrases (M6): canonical "holding ..." context
            appended when an active PropCustody span places a prop with
            this entity. Empty for everyone else — rendering stays
            byte-identical to pre-M6 output then (I2).

    Raises:
        UnknownModelFamilyError: If no identity template exists for family.
        RaccordError: If the entity kind has no template section yet.
    """
    entity = resolved.entity
    if entity.kind not in _RENDERABLE_KINDS:
        raise RaccordError(f"no identity template section for kind {entity.kind!r}")
    return (
        _template(family)
        .render(
            name=entity.name,
            kind=entity.kind,
            state_name=resolved.state.name,
            d=entity.descriptor,
            promote=promote or "",
            carrying=carrying,
        )
        .strip()
    )


def _template(family: str) -> jinja2.Template:
    if family not in _CACHE:
        source = read_family_text("templates/identity", family, ".j2")
        _CACHE[family] = _ENV.from_string(source)
    return _CACHE[family]
