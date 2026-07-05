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

_ENV = jinja2.Environment(
    undefined=jinja2.StrictUndefined,
    autoescape=False,
    keep_trailing_newline=False,
)
_CACHE: dict[str, jinja2.Template] = {}


def build_identity_block(resolved: ResolvedEntity, family: str) -> str:
    """Render one entity's canonical identity text for a model family.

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
        )
        .strip()
    )


def _template(family: str) -> jinja2.Template:
    if family not in _CACHE:
        source = read_family_text("templates/identity", family, ".j2")
        _CACHE[family] = _ENV.from_string(source)
    return _CACHE[family]
