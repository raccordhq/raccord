"""Story positions — the story clock of the two-clocks rule (I4)."""

import re
from dataclasses import dataclass

from raccord.core.errors import StoryPosError

_STORY_POS_RE = re.compile(r"(\d+)\.(\d+)(?:\.(\d+))?")


@dataclass(frozen=True, order=True, slots=True)
class StoryPos:
    """A totally ordered position in story time.

    Formats as ``"4.2"`` (``sub == 0``) or ``"4.2.1"``. Ordering is
    lexicographic over ``(scene, shot, sub)``, which is exactly story order.
    """

    scene: int
    shot: int
    sub: int = 0

    def __post_init__(self) -> None:
        for name in ("scene", "shot", "sub"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise StoryPosError(f"{name} must be a non-negative int, got {value!r}")

    @classmethod
    def parse(cls, text: str) -> "StoryPos":
        """Parse ``"4.2"`` or ``"4.2.1"``; surrounding whitespace is rejected.

        Raises:
            StoryPosError: If ``text`` is not a valid story position.
        """
        match = _STORY_POS_RE.fullmatch(text)
        if match is None:
            raise StoryPosError(f"invalid story position: {text!r}")
        scene, shot, sub = match.group(1), match.group(2), match.group(3)
        return cls(int(scene), int(shot), int(sub) if sub is not None else 0)

    def __str__(self) -> str:
        base = f"{self.scene}.{self.shot}"
        return f"{base}.{self.sub}" if self.sub else base
