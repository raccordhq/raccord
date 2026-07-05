"""StoryPos: parse/format round-trips and total ordering."""

import pytest

from raccord.core.errors import StoryPosError
from raccord.core.storypos import StoryPos


def test_parse_two_components() -> None:
    assert StoryPos.parse("4.2") == StoryPos(4, 2, 0)


def test_parse_three_components() -> None:
    assert StoryPos.parse("4.2.1") == StoryPos(4, 2, 1)


@pytest.mark.parametrize("text", ["4.2", "4.2.1", "0.0", "12.34.56"])
def test_str_round_trips(text: str) -> None:
    assert str(StoryPos.parse(text)) == text


def test_sub_zero_formats_short() -> None:
    assert str(StoryPos(4, 2, 0)) == "4.2"


@pytest.mark.parametrize(
    "bad",
    ["", "4", "4.", ".2", "a.b", "4.2.1.1", "-1.2", "4.2.x", "4.2\n", " 4.2", "4.2 ", "4 .2"],
)
def test_parse_rejects_garbage(bad: str) -> None:
    with pytest.raises(StoryPosError):
        StoryPos.parse(bad)


def test_negative_components_rejected() -> None:
    with pytest.raises(StoryPosError):
        StoryPos(-1, 2)


def test_total_order() -> None:
    ordered = [
        StoryPos.parse("1.1"),
        StoryPos.parse("4.2"),
        StoryPos.parse("4.2.1"),
        StoryPos.parse("4.3"),
        StoryPos.parse("5.1"),
    ]
    assert ordered == sorted(reversed(ordered))
    assert StoryPos.parse("4.2") <= StoryPos.parse("4.2")


def test_hashable_value_object() -> None:
    assert {StoryPos(4, 2), StoryPos.parse("4.2")} == {StoryPos(4, 2)}
