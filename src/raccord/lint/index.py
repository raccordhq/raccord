"""World access for checks: canonical vectors, kinds, sibling color stats.

:class:`StoreIndex` is the production implementation of the
:class:`raccord.lint.models.WorldIndex` protocol, backed by the project's
:class:`raccord.world.store.WorldStore` (lint→world is a legal edge, I1).
"""

import numpy as np
from numpy.typing import NDArray

from raccord.core.errors import NotFoundError, RaccordError
from raccord.lint.models import ColorStats
from raccord.world.ports import EmbeddingKind
from raccord.world.store import WorldStore

COLOR_SUMMARY_KEY = "color_summary"
"""Key in persisted verdict ``scores`` holding a take's mean color features.

Written by the verdict engine when the color check ran; read back here to
build running sibling statistics without re-decoding sibling videos.
"""


class StoreIndex:
    """WorldIndex implementation over the project's WorldStore."""

    def __init__(self, store: WorldStore) -> None:
        self._store = store

    def canonical_vector(self, state_id: str, kind: EmbeddingKind) -> NDArray[np.float32]:
        """The canonical embedding of an entity state.

        Raises:
            NotFoundError: If no embedding of that kind is stored (run
                ``compute_embeddings`` first).
            RaccordError: If the stored embedding is stale — verifying a
                take against outdated canon would produce lying verdicts,
                so the sync invariant is enforced here.
        """
        rows = self._store.embeddings_for_state(state_id)
        if kind not in rows:
            raise NotFoundError(
                f"no {kind} embedding for state {state_id!r}; run compute_embeddings"
            )
        row = rows[kind]
        if row.stale:
            raise RaccordError(
                f"{kind} embedding for state {state_id!r} is stale; refusing to verify "
                "against outdated canon (recompute embeddings first)"
            )
        return row.vector

    def entity_kind(self, entity_id: str) -> str:
        """The entity's kind; see :meth:`raccord.world.store.WorldStore.entity_kind`."""
        return self._store.entity_kind(entity_id)

    def sibling_color_stats(self, scene: int, exclude_shot_id: str) -> ColorStats | None:
        """Mean color features over passing sibling takes in ``scene``.

        Aggregates the ``COLOR_SUMMARY_KEY`` vectors persisted with sibling
        verdicts; passing takes without a summary contribute nothing.
        Returns ``None`` when no sibling has one yet (first take in a scene
        is compared against location canon only).
        """
        vectors = []
        for verdict in self._store.passing_scene_verdicts(scene, exclude_shot_id):
            summary = verdict.scores.get(COLOR_SUMMARY_KEY)
            if isinstance(summary, list) and summary:
                vectors.append(np.asarray(summary, dtype=np.float32))
        if not vectors:
            return None
        return ColorStats(mean=np.stack(vectors).mean(axis=0), count=len(vectors))
