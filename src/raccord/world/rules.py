"""Typed continuity rules — declarative constraints over the world (M6).

Rules travel through the event log as ``(kind, params)`` pairs (the
``RuleAdded`` payload); this module is their typed face. A rule id is a
content hash over exactly that payload, so the same declaration always gets
the same id, duplicates are detectable at insert time, and ids stay stable
across projects that declare the same constraint.

Rules compile in BOTH directions (blueprint): into conditioning hints and
into linter obligations. The lowering itself lives in the compile layer;
this module only defines what a rule *is*.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, model_validator

from raccord.core.errors import RaccordError
from raccord.core.hashing import content_hash
from raccord.core.storypos import StoryPos

RULE_ID_HEX_CHARS = 12
"""Hex digits of the content hash kept in a rule id (``r-<hash prefix>``)."""

ToleranceProfile = Literal["strict", "normal", "loose"]

StyleScope = Literal["project", "scene"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class LineBetween(_Frozen):
    """Declared axis anchor: the line of action between two subjects.

    Declaring the pair also orients the camera side canonically:
    ``entity_a`` holds screen-left facing right, ``entity_b`` screen-right
    facing left. Declare the pair in the other order to shoot from the
    other side of the line.
    """

    mode: Literal["line_between"] = "line_between"
    entity_a: str
    entity_b: str


class EstablishedByFirstPass(_Frozen):
    """Axis anchor inferred from the scene's first PASSING take, then frozen."""

    mode: Literal["established_by_first_pass"] = "established_by_first_pass"


AxisAnchor = Annotated[LineBetween | EstablishedByFirstPass, Field(discriminator="mode")]


class AxisOfAction(_Frozen):
    """Screen-grammar constraint: takes of ``scene`` must not cross the axis."""

    kind: Literal["axis_of_action"] = "axis_of_action"
    scene: int
    anchor: AxisAnchor


class PropCustody(_Frozen):
    """The prop belongs with ``holder_entity`` inside ``span``.

    Inside the span the prop, when visible, must appear with/on the holder;
    outside the span — in the span's scene — the prop must not appear at
    all. Spans live inside one scene: custody across scenes is two rules.

    ``condition`` (M7) is an optional free-text semantic obligation on the
    prop while in custody ("jacket visibly torn") — verified by the VLM
    judge, since no structured check can serve it.
    """

    kind: Literal["prop_custody"] = "prop_custody"
    prop_entity: str
    holder_entity: str
    span: tuple[StoryPos, StoryPos]
    condition: str | None = None

    @model_validator(mode="after")
    def _span_ordered_within_one_scene(self) -> "PropCustody":
        span_from, span_to = self.span
        if span_to < span_from:
            raise ValueError(f"custody span runs backwards: {span_from} > {span_to}")
        if span_from.scene != span_to.scene:
            raise ValueError(
                f"custody span {span_from}–{span_to} crosses scenes; declare one rule per scene"
            )
        return self

    @property
    def scene(self) -> int:
        """The scene the span (and the outside-span exclusion) lives in."""
        return self.span[0].scene

    def contains(self, pos: StoryPos) -> bool:
        """Whether ``pos`` sits inside the custody span (inclusive)."""
        return self.span[0] <= pos <= self.span[1]


class LightingContinuity(_Frozen):
    """Tightens color/lighting verification within ``scene``."""

    kind: Literal["lighting_continuity"] = "lighting_continuity"
    scene: int
    tolerance_profile: ToleranceProfile


class StyleLock(_Frozen):
    """Style obligations for ``style_entity`` everywhere in ``scope``."""

    kind: Literal["style_lock"] = "style_lock"
    style_entity: str
    scope: StyleScope
    scene: int | None = None

    @model_validator(mode="after")
    def _scene_iff_scene_scoped(self) -> "StyleLock":
        if self.scope == "scene" and self.scene is None:
            raise ValueError("scene-scoped style lock needs a scene number")
        if self.scope == "project" and self.scene is not None:
            raise ValueError("project-scoped style lock must not name a scene")
        return self


Rule = Annotated[
    AxisOfAction | PropCustody | LightingContinuity | StyleLock,
    Field(discriminator="kind"),
]

RULE_ADAPTER: TypeAdapter[Rule] = TypeAdapter(Rule)

RULE_KINDS = frozenset({"axis_of_action", "prop_custody", "lighting_continuity", "style_lock"})
"""Kinds the typed union covers; other kinds are opaque to the compiler."""


def rule_params(rule: Rule) -> dict[str, JsonValue]:
    """The rule's ``RuleAdded`` params payload (everything but ``kind``)."""
    dumped: dict[str, JsonValue] = rule.model_dump(mode="json")
    del dumped["kind"]
    # id stability across M7: a custody rule without a semantic condition
    # must hash exactly as it did before the field existed
    if "condition" in dumped and dumped["condition"] is None:
        del dumped["condition"]
    return dumped


def rule_id_for(rule: Rule) -> str:
    """Content-hashed rule id: ``r-`` + hash prefix over ``(kind, params)``."""
    digest = content_hash({"kind": rule.kind, "params": rule_params(rule)})
    return f"r-{digest[:RULE_ID_HEX_CHARS]}"


def parse_rule(kind: str, params: dict[str, JsonValue]) -> Rule:
    """Reconstruct a typed rule from its stored ``(kind, params)`` payload.

    Raises:
        RaccordError: If the kind is unknown or the params do not validate —
            a malformed rule must fail loudly, never lower approximately.
    """
    try:
        return RULE_ADAPTER.validate_python({"kind": kind, **params})
    except ValueError as exc:
        raise RaccordError(f"malformed {kind!r} rule: {exc}") from exc
