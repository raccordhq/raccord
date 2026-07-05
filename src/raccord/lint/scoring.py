"""Intra-clip tail scoring: embedding velocity → chain-frame scores.

:class:`TailStabilityScorer` fulfils the M2 ``compile.ports.FrameScorer``
Protocol *structurally* — lint never imports compile (I1). The M4
orchestrator (and the integration tests today) decodes a parent take's
trailing frames, builds a scorer from them, and hands it to
``compile.chain_policy``, which then prefers a calm frame near the end of
the clip over a blindly-taken last frame that may be mid-morph.
"""

from collections.abc import Callable, Sequence
from typing import Self

import numpy as np
from numpy.typing import NDArray

from raccord.core.errors import RaccordError
from raccord.lint.features import color_features, color_similarity

FrameEmbedding = Callable[[NDArray[np.uint8]], NDArray[np.float32]]


def tail_stability_scores(
    frames: Sequence[NDArray[np.uint8]],
    embed: FrameEmbedding = color_features,
) -> NDArray[np.float32]:
    """Score each tail frame by local embedding stability; higher is calmer.

    A frame's score is the mean similarity of its embedding to its
    immediate neighbors (embedding velocity, inverted): identical
    neighbors score 1.0, a frame mid-morph scores low. A single-frame tail
    is trivially stable. ``embed`` defaults to the pure-numpy color
    features; a real appearance embedder can slot in behind the same shape.

    Raises:
        RaccordError: If ``frames`` is empty.
    """
    if not frames:
        raise RaccordError("cannot score an empty tail")
    features = [embed(frame) for frame in frames]
    count = len(frames)
    scores = np.ones(count, dtype=np.float32)
    for idx in range(count):
        neighbors = []
        if idx > 0:
            neighbors.append(color_similarity(features[idx], features[idx - 1]))
        if idx < count - 1:
            neighbors.append(color_similarity(features[idx], features[idx + 1]))
        if neighbors:
            scores[idx] = float(np.mean(neighbors))
    return scores


class TailStabilityScorer:
    """FrameScorer over one parent take's tail (precomputed, byte-keyed).

    ``chain_policy`` hands frames back as encoded bytes; stability needs
    neighbor context, so scores are precomputed over the ordered tail and
    served by exact byte lookup. Identical encoded frames collapse to one
    entry (the later frame's score) — identical pixels are equally calm.
    """

    def __init__(self, scores_by_frame: dict[bytes, float]) -> None:
        """Prefer :meth:`from_tail`; this takes an explicit score table."""
        self._scores = dict(scores_by_frame)

    @classmethod
    def from_tail(
        cls,
        tail: Sequence[tuple[bytes, NDArray[np.uint8]]],
        embed: FrameEmbedding = color_features,
    ) -> Self:
        """Build from (encoded bytes, decoded frame) pairs, oldest first.

        Raises:
            RaccordError: If ``tail`` is empty.
        """
        scores = tail_stability_scores([decoded for _, decoded in tail], embed)
        return cls(
            {encoded: float(score) for (encoded, _), score in zip(tail, scores, strict=True)}
        )

    def score_frame(self, frame_png: bytes) -> float:
        """Stability score of one tail frame.

        Raises:
            RaccordError: If the frame was not part of the scored tail —
                scoring unknown frames would silently return garbage.
        """
        try:
            return self._scores[frame_png]
        except KeyError:
            raise RaccordError("frame was not part of the scored tail") from None
