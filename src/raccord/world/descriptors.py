"""Typed entity descriptors — the structured-attribute representation.

One frozen pydantic model per entity kind. M1 defines the four kinds the spec
schemas: character, prop, location, style; ``wardrobe`` and
``lighting_setup`` exist in the DB schema and get typed descriptors in a
later milestone. Descriptors are value objects: editing means replacing the
whole descriptor via ``WorldStore.update_descriptor``.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

HexColor = Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Hair(_Frozen):
    """Hair attributes of a character."""

    color_hex: HexColor
    length: str
    style: str


class CharacterDescriptor(_Frozen):
    """Structured attributes of a character."""

    kind: Literal["character"] = "character"
    hair: Hair
    eyes: str
    build: str
    age_band: str
    skin_tone: str
    distinguishing_marks: tuple[str, ...] = ()


class PropDescriptor(_Frozen):
    """Structured attributes of a prop."""

    kind: Literal["prop"] = "prop"
    category: str
    materials: tuple[str, ...]
    color_hex: HexColor
    distinguishing: tuple[str, ...] = ()


class LocationDescriptor(_Frozen):
    """Structured attributes of a location."""

    kind: Literal["location"] = "location"
    palette: tuple[HexColor, ...]
    lighting_default: str


class StyleDescriptor(_Frozen):
    """Structured attributes of a project-wide visual style."""

    kind: Literal["style"] = "style"
    medium: str
    palette: tuple[HexColor, ...]
    grain: str
    lens_language: str


Descriptor = Annotated[
    CharacterDescriptor | PropDescriptor | LocationDescriptor | StyleDescriptor,
    Field(discriminator="kind"),
]
