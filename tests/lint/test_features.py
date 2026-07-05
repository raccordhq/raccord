"""Pure-numpy color features: histograms, gray-world white point, similarity."""

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from raccord.lint.features import (
    COLOR_FEATURE_DIM,
    ColorSignatureEmbedder,
    color_features,
    color_similarity,
    gray_world_white_point,
)


def _solid(rgb: tuple[int, int, int], size: tuple[int, int] = (24, 32)) -> np.ndarray:
    frame = np.zeros((*size, 3), dtype=np.uint8)
    frame[:, :] = rgb
    return frame


def test_features_shape_and_normalization() -> None:
    features = color_features(_solid((10, 200, 30)))
    assert features.shape == (COLOR_FEATURE_DIM,)
    assert features.dtype == np.float32
    # the three 8-bin channel histograms each sum to 1
    histograms = features[:24].reshape(3, 8)
    np.testing.assert_allclose(histograms.sum(axis=1), 1.0, rtol=1e-6)


def test_gray_world_white_point_neutral_and_tinted() -> None:
    neutral = gray_world_white_point(_solid((128, 128, 128)))
    np.testing.assert_allclose(neutral, [1.0, 1.0, 1.0], atol=1e-6)
    warm = gray_world_white_point(_solid((200, 100, 50)))
    assert warm[0] > 1.0 > warm[2]  # red-heavy illuminant estimate


def test_similarity_identical_is_one_and_disjoint_is_low() -> None:
    red = color_features(_solid((220, 30, 30)))
    same = color_features(_solid((220, 30, 30)))
    blue = color_features(_solid((30, 30, 220)))
    assert color_similarity(red, same) == 1.0
    assert color_similarity(red, blue) < 0.5


def test_similarity_orders_by_closeness() -> None:
    base = color_features(_solid((200, 150, 100)))
    near = color_features(_solid((190, 145, 105)))
    far = color_features(_solid((40, 60, 200)))
    assert color_similarity(base, near) > color_similarity(base, far)


def test_color_signature_embedder_matches_the_check_side_features() -> None:
    """The production reference-pack embedder and the check share one space."""
    from io import BytesIO

    from PIL import Image

    frame = _solid((60, 120, 180))
    buffer = BytesIO()
    Image.fromarray(frame, mode="RGB").save(buffer, format="PNG")

    embedder = ColorSignatureEmbedder()
    np.testing.assert_allclose(
        embedder.embed_image(buffer.getvalue()), color_features(frame), atol=1e-6
    )
    assert embedder.model_id  # provenance recorded with embeddings


@given(
    rgb_a=st.tuples(*[st.integers(0, 255)] * 3),
    rgb_b=st.tuples(*[st.integers(0, 255)] * 3),
)
def test_similarity_is_bounded_symmetric_deterministic(
    rgb_a: tuple[int, int, int], rgb_b: tuple[int, int, int]
) -> None:
    a = color_features(_solid(rgb_a))
    b = color_features(_solid(rgb_b))
    forward = color_similarity(a, b)
    assert 0.0 <= forward <= 1.0
    assert forward == color_similarity(b, a)
    assert forward == color_similarity(a, b)  # pure function, no hidden state (I7)
