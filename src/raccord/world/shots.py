"""Shot intent: what a shot wants on screen, never prompt text (I6).

Shots are script-side records, not world-bible events: the event-sourced
world log tracks the bible; shots live in their own table and reference the
world only through entity ids plus a story position (I4 resolves states).

Motion is a closed vocabulary, like framing: the user picks intent enums and
the compiler owns the wording that reaches any backend (I6). Free-text
motion would be a prompt-editing side door.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from raccord.core.storypos import StoryPos

Framing = Literal["close", "medium", "wide"]

MotionMove = Literal[
    "static",
    "push_in",
    "pull_out",
    "pan_left",
    "pan_right",
    "tilt_up",
    "tilt_down",
    "track_left",
    "track_right",
    "orbit",
    "handheld",
]

MotionSpeed = Literal["slow", "medium", "fast"]


class Motion(BaseModel):
    """Camera motion intent as a closed vocabulary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    move: MotionMove = "static"
    speed: MotionSpeed = "medium"


class Shot(BaseModel):
    """Intent for one shot: entities present, framing, motion, story position."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    shot_id: str
    story_pos: StoryPos
    entities: tuple[str, ...]
    framing: Framing
    motion: Motion = Motion()
    parent_shot: str | None = None
