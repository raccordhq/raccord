"""Parse the marker-delimited response returned by the translation pass."""

from __future__ import annotations

import re

# A marker line, tolerating the decoration models add around it: quote markers,
# hashes, and bold/italic wrappers. The backreference means an emphasis run is
# only stripped when it genuinely brackets the marker, so a translation that
# legitimately starts with "*" is left alone.
_MARKER_RE = re.compile(
    r"^[ \t>#]*(?P<emph>\*{1,2}|_{1,2})?\[+\s*(?P<index>\d{1,4})\s*\]+(?P=emph)?"
    r"[ \t:.\-–—]*(?P<rest>.*)$"
)
_ECHOED_HINT_RE = re.compile(r"^\((?:[^()]|\([^()]*\))*\)\s*")


def parse_segments(response: str, expected: int) -> list[str] | None:
    """Extract ``expected`` translated segments from a model response.

    Args:
        response: Raw model output.
        expected: Number of segments the batch asked for.

    Returns:
        The segment texts in order, or ``None`` if the response did not contain
        exactly one non-empty entry for each marker ``1..expected``. Returning
        ``None`` signals the caller to retry or fall back to one segment per
        request.
    """
    if expected <= 0:
        return []

    found: dict[int, list[str]] = {}
    current: int | None = None
    duplicated = False

    for line in response.replace("\r\n", "\n").split("\n"):
        match = _MARKER_RE.match(line)
        if match:
            index = int(match.group("index"))
            if index in found:
                duplicated = True
            found[index] = []
            current = index
            remainder = _ECHOED_HINT_RE.sub("", match.group("rest").strip())
            if remainder:
                found[index].append(remainder)
            continue
        if current is not None:
            found[current].append(line)

    if duplicated:
        return None
    if set(found) != set(range(1, expected + 1)):
        return None

    out: list[str] = []
    for index in range(1, expected + 1):
        text = "\n".join(found[index])
        text = text.strip("\n").rstrip()
        if not text.strip():
            return None
        out.append(text)
    return out


def clean_single(response: str) -> str:
    """Clean the response of a single-segment request.

    Strips a leading marker, code fences and surrounding whitespace, which is
    all the stray formatting a model tends to add when asked for one segment.

    Args:
        response: Raw model output.

    Returns:
        The cleaned translation.
    """
    text = response.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        if len(lines) >= 2:
            lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            text = "\n".join(lines).strip()
    lines = text.split("\n")
    if lines:
        match = _MARKER_RE.match(lines[0])
        if match:
            remainder = _ECHOED_HINT_RE.sub("", match.group("rest").strip())
            lines = ([remainder] if remainder else []) + lines[1:]
            text = "\n".join(lines).strip()
    return text
