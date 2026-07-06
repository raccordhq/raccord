"""Typed world events — the append-only source of truth for the world bible.

Events never carry wall-clock time; the log's ``wallclock`` column records it
separately, so folded snapshots (and their hashes) depend only on content.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter

from raccord.core.storypos import StoryPos
from raccord.world.descriptors import Descriptor

ReferenceRole = Literal["front", "three_quarter", "profile", "full_body", "detail"]


class _Event(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class EntityCreated(_Event):
    """A new entity entered the world bible."""

    type: Literal["entity_created"] = "entity_created"
    entity_id: str
    name: str
    descriptor: Descriptor


class DescriptorUpdated(_Event):
    """An entity's descriptor was replaced."""

    type: Literal["descriptor_updated"] = "descriptor_updated"
    entity_id: str
    descriptor: Descriptor


class StateAdded(_Event):
    """A new state was added to an entity's state machine."""

    type: Literal["state_added"] = "state_added"
    entity_id: str
    state_id: str
    name: str


class ReferenceAdded(_Event):
    """A reference image joined a state's pack."""

    type: Literal["reference_added"] = "reference_added"
    entity_id: str
    state_id: str
    blob_ref: str
    role: ReferenceRole
    note: str = ""


class StateSwitchedAt(_Event):
    """From ``story_pos`` on (story order, I4), the entity is in ``state_id``."""

    type: Literal["state_switched_at"] = "state_switched_at"
    story_pos: StoryPos
    entity_id: str
    state_id: str


class RuleAdded(_Event):
    """A declarative continuity rule became active."""

    type: Literal["rule_added"] = "rule_added"
    rule_id: str
    kind: str
    params: dict[str, JsonValue] = {}


class RuleRetired(_Event):
    """A rule stopped applying.

    With a ``story_pos`` the retirement is story-scoped (M6): the rule
    stays active for positions before it and stops at/after it. Without
    one (also every pre-M6 payload), the rule retires everywhere.
    """

    type: Literal["rule_retired"] = "rule_retired"
    rule_id: str
    story_pos: StoryPos | None = None


WorldEvent = Annotated[
    EntityCreated
    | DescriptorUpdated
    | StateAdded
    | ReferenceAdded
    | StateSwitchedAt
    | RuleAdded
    | RuleRetired,
    Field(discriminator="type"),
]

WORLD_EVENT_ADAPTER: TypeAdapter[WorldEvent] = TypeAdapter(WorldEvent)
