"""Targeted repair passes (escalation ladder step 4, M7).

A repairer takes a failing take and produces a NEW immutable take draft with
the failing spans fixed — face restore/identity swap for identity faults,
localized inpaint for prop faults, scene-referred color match for tonal
faults. Repaired takes are re-verified exactly like any take.

Imports: lint, world, core. The orchestrator consumes repairers through its
own structural port (I1); real ML sits behind the port families in
:mod:`raccord.repair.ports` (I5).
"""

from raccord.repair.ports import REPAIR_KINDS, RepairedDraft, Repairer, RepairKind
from raccord.repair.synthetic import SyntheticColorRepairer, SyntheticIdentityRepairer

__all__ = [
    "REPAIR_KINDS",
    "RepairKind",
    "RepairedDraft",
    "Repairer",
    "SyntheticColorRepairer",
    "SyntheticIdentityRepairer",
]
