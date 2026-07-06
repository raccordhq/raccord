"""L4 ContinuityLinter: pluggable check suite + VerdictEngine. Check
implementations wrap external models behind ports (I5).

Imports: world, core. Contracts compiled by L2 are consumed structurally
(``ContractView``); real ML lives only in :mod:`raccord.lint.impl_ml`
behind the ``[ml]`` extra.
"""

from raccord.lint.appearance import AppearanceStyleCheck
from raccord.lint.color import ColorLightingCheck
from raccord.lint.features import ColorSignatureEmbedder
from raccord.lint.identity import IdentityCheck
from raccord.lint.index import StoreIndex
from raccord.lint.judge import SemanticJudgeCheck
from raccord.lint.models import (
    Box,
    Check,
    CheckResult,
    ColorStats,
    ContractView,
    JudgeDecision,
    ObligationView,
    Verdict,
    WorldIndex,
)
from raccord.lint.props import PropPresenceCheck
from raccord.lint.scoring import TailStabilityScorer, tail_stability_scores
from raccord.lint.verdict import VerdictConfig, VerdictEngine, persist_verdict

__all__ = [
    "AppearanceStyleCheck",
    "Box",
    "Check",
    "CheckResult",
    "ColorLightingCheck",
    "ColorSignatureEmbedder",
    "ColorStats",
    "ContractView",
    "IdentityCheck",
    "JudgeDecision",
    "ObligationView",
    "PropPresenceCheck",
    "SemanticJudgeCheck",
    "StoreIndex",
    "TailStabilityScorer",
    "Verdict",
    "VerdictConfig",
    "VerdictEngine",
    "WorldIndex",
    "persist_verdict",
    "tail_stability_scores",
]
