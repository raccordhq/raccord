"""Terminology sheet that keeps a long translation self-consistent.

A book is translated in hundreds of independent requests. Without a shared
glossary the same character can pick up three different names across the same
chapter. The survey pass builds this sheet once; every later request carries it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
_FENCE_RE = re.compile(r"^\s*```[a-zA-Z]*\s*|\s*```\s*$")
MAX_TERMS = 60
"""Upper bound on glossary entries, to keep the per-request prompt small."""


@dataclass(frozen=True, slots=True)
class Term:
    """A single fixed rendering.

    Attributes:
        source: The term as it appears in the source text.
        target: The rendering to use everywhere in the translation.
        note: Optional short justification, shown in the job report.
    """

    source: str
    target: str
    note: str = ""


@dataclass(frozen=True, slots=True)
class Survey:
    """What the survey pass learned about the book.

    Attributes:
        source_language: The detected language of the source text.
        register: One-line description of tone and narrative voice.
        terms: Fixed terminology for the whole translation.
    """

    source_language: str = ""
    register: str = ""
    terms: tuple[Term, ...] = field(default_factory=tuple)

    def render(self) -> str:
        """Render the glossary as prompt-ready lines.

        Returns:
            One ``source → target`` line per term, or an empty string when the
            survey found no terminology worth fixing.
        """
        lines = []
        for term in self.terms:
            line = f"- {term.source} → {term.target}"
            if term.note:
                line += f"  ({term.note})"
            lines.append(line)
        return "\n".join(lines)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view, for the job report.

        Returns:
            A plain dictionary.
        """
        return {
            "source_language": self.source_language,
            "register": self.register,
            "terms": [{"source": t.source, "target": t.target, "note": t.note} for t in self.terms],
        }


def parse_survey(response: str) -> Survey:
    """Parse the survey pass response into a :class:`Survey`.

    The parser is forgiving: code fences, leading prose and trailing commentary
    are tolerated, and a response that cannot be parsed at all yields an empty
    survey rather than failing the translation.

    Args:
        response: Raw model output.

    Returns:
        The parsed survey.
    """
    text = _FENCE_RE.sub("", response.strip())
    match = _JSON_OBJECT_RE.search(text)
    if match is None:
        return Survey()
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return Survey()
    if not isinstance(payload, dict):
        return Survey()

    terms: list[Term] = []
    seen: set[str] = set()
    raw_terms = payload.get("terms")
    if isinstance(raw_terms, list):
        for entry in raw_terms:
            if not isinstance(entry, dict):
                continue
            source = str(entry.get("source", "")).strip()
            target = str(entry.get("target", "")).strip()
            if not source or not target or source.lower() in seen:
                continue
            seen.add(source.lower())
            terms.append(Term(source, target, str(entry.get("note", "")).strip()))
            if len(terms) >= MAX_TERMS:
                break

    return Survey(
        source_language=str(payload.get("source_language", "")).strip(),
        register=" ".join(str(payload.get("register", "")).split()),
        terms=tuple(terms),
    )
