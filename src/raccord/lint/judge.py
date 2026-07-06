"""SemanticJudgeCheck: rationed VLM arbitration inside verdict fusion (M7).

Invocation rules (blueprint: the judge is escalation-only). Fusion consults
the judge ONLY for (a) obligations marked ``semantic: true`` — free-text
conditions no structured check can serve — and (b) obligations the
structured checks leave undecidable (score inside the dead-band around the
threshold). A hard per-shot call cap rations the model: questions past the
cap stay undecidable. The judge ARBITRATES, never gates alone — fusion caps
judge-dependent passes at ``pass_with_warnings`` and records every
consultation in verdict provenance.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from raccord.lint.models import (
    CheckResult,
    JudgeAnswer,
    JudgeDecision,
    ObligationView,
    subject_label,
)
from raccord.lint.ports import VLMJudge

SEMANTIC_CHECK_ID = "semantic"

DEFAULT_MAX_JUDGE_CALLS = 4
"""Shipped per-shot rationing default; project config overrides it."""

DEFAULT_SAMPLE_COUNT = 5
"""Frames sampled per question — a handful, evenly spaced, deterministic."""

ANSWER_SCHEMA: dict[str, JsonValue] = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": ["yes", "no", "unsure"]}},
    "required": ["answer"],
    "additionalProperties": False,
}
"""The constrained-JSON reply format every question demands."""

_ANSWER_TO_VERDICT: dict[str, JudgeAnswer] = {
    "yes": "pass",
    "no": "fail",
    "unsure": "undecidable",
}


def _validated(raw: JsonValue) -> JudgeAnswer | None:
    """The reply's verdict answer, or ``None`` on a schema violation."""
    if isinstance(raw, dict):
        answer = raw.get("answer")
        if isinstance(answer, str) and answer in _ANSWER_TO_VERDICT:
            return _ANSWER_TO_VERDICT[answer]
    return None


class SemanticJudgeCheck:
    """Arbitrates undecidable obligations through a :class:`VLMJudge` port.

    One instance judges ONE take — the call counter is the per-shot ration.
    Wire a fresh instance per verification.
    """

    def __init__(
        self,
        judge: VLMJudge,
        frames: Sequence[NDArray[np.uint8]],
        *,
        max_calls: int = DEFAULT_MAX_JUDGE_CALLS,
        sample_count: int = DEFAULT_SAMPLE_COUNT,
    ) -> None:
        """Bind the judge to one take's frames and its per-shot call budget.

        Args:
            judge: The VLM port (real behind ``[ml]``, Fake in tests).
            frames: The take's decoded frames; questions sample from them.
            max_calls: Hard cap on questions for this shot; the N+1th
                question is never asked and stays undecidable.
            sample_count: How many evenly-spaced frames ride per question.
        """
        self._judge = judge
        self._frames = list(frames)
        self._max_calls = max_calls
        self._sample_count = max(1, sample_count)
        self._calls = 0

    def arbitrate(self, obligation: ObligationView, result: CheckResult | None) -> JudgeDecision:
        """Answer one obligation; past the cap the answer stays undecidable.

        A schema-violating reply is retried once, then the question is
        undecidable — a judge that cannot follow the format must not gate.
        A retry counts as the same question: rationing counts questions,
        not port round-trips.
        """
        question = self._question(obligation, result)
        key = f"{obligation.check_id}:{obligation.subject_id}"
        if self._calls >= self._max_calls:
            return JudgeDecision(
                obligation=key,
                question=question,
                answer="undecidable",
                model_id=self._judge.model_id,
            )
        self._calls += 1
        frames = self._sampled()
        for _ in range(2):
            answer = _validated(self._judge.ask(frames, question, ANSWER_SCHEMA))
            if answer is not None:
                return JudgeDecision(
                    obligation=key,
                    question=question,
                    answer=answer,
                    model_id=self._judge.model_id,
                )
        return JudgeDecision(
            obligation=key,
            question=question,
            answer="undecidable",
            model_id=self._judge.model_id,
        )

    def _question(self, obligation: ObligationView, result: CheckResult | None) -> str:
        condition = obligation.params.get("condition")
        if isinstance(condition, str) and condition:
            return (
                f'Is this visibly true across the sampled frames: "{condition}"? '
                "Answer yes, no, or unsure."
            )
        hint = ""
        if result is not None:
            hint = f" (score {result.score:.2f} vs threshold {obligation.threshold:.2f})"
        return (
            f"Structured checks are undecided{hint}: does {subject_label(obligation)} "
            f"stay visually consistent with its canonical {obligation.check_id}? "
            "Answer yes, no, or unsure."
        )

    def _sampled(self) -> list[NDArray[np.uint8]]:
        total = len(self._frames)
        if total <= self._sample_count:
            return list(self._frames)
        step = (total - 1) / (self._sample_count - 1)
        indices = sorted({round(index * step) for index in range(self._sample_count)})
        return [self._frames[index] for index in indices]
