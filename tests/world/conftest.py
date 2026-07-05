"""World-layer fixtures."""

import pytest

from raccord.world.ports import EMBEDDING_KINDS, Embedder, EmbeddingKind
from tests.world.fakes import FakeEmbedder


@pytest.fixture()
def embedders() -> dict[EmbeddingKind, Embedder]:
    """One deterministic fake per embedding kind, distinctly seeded."""
    return {kind: FakeEmbedder(model_id=f"fake-{kind}-v1") for kind in EMBEDDING_KINDS}
