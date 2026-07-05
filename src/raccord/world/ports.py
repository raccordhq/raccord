"""Ports: Protocols for external models used by the world layer (I5).

Real implementations live in impl modules behind these Protocols (M2+ under
adapters/lint) and are the only places allowed to import heavy ML libraries.
Tests use deterministic Fakes; nothing in world/ touches GPU or network.
"""

from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

EmbeddingKind = Literal["identity", "appearance", "color_signature"]

EMBEDDING_KINDS: tuple[EmbeddingKind, ...] = ("identity", "appearance", "color_signature")


class Embedder(Protocol):
    """Computes an embedding vector for a single reference image."""

    @property
    def model_id(self) -> str:
        """Stable identifier of the embedding model (recorded as provenance)."""
        ...

    def embed_image(self, png_bytes: bytes) -> NDArray[np.float32]:
        """Embed one image (raw PNG bytes) into a 1-D float32 vector."""
        ...
