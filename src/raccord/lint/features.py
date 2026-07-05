"""Pure-numpy color/lighting features: histograms + gray-world white point.

This is the canonical color-signature computation, shared by the color
check (applied to take frames) and :class:`ColorSignatureEmbedder` (the
production reference-pack embedder for ``world.compute_embeddings``) —
frame features and canon live in the same space by construction. No ML
dependencies; runs on CPU in CI by design (I5).
"""

from io import BytesIO

import numpy as np
from numpy.typing import NDArray
from PIL import Image

HISTOGRAM_BINS = 8

COLOR_FEATURE_DIM = 3 * HISTOGRAM_BINS + 3
"""Three per-channel histograms followed by the 3-vector white point."""

_HISTOGRAM_PART = 3 * HISTOGRAM_BINS

# Weighting of the two feature families in the similarity score. Palette
# (histograms) dominates; the white point captures illuminant tint shifts
# too small to move histogram bins. Per-project calibration lands in M5.
_TV_WEIGHT = 0.7
_WHITE_POINT_WEIGHT = 0.3


def channel_histograms(frame: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Per-channel ``HISTOGRAM_BINS``-bin histograms, each L1-normalized."""
    pixels = frame.reshape(-1, 3)
    parts = []
    for channel in range(3):
        hist, _ = np.histogram(pixels[:, channel], bins=HISTOGRAM_BINS, range=(0.0, 256.0))
        total = hist.sum()
        parts.append(hist / total if total else hist.astype(np.float64))
    return np.concatenate(parts).astype(np.float32)


def gray_world_white_point(frame: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Gray-world illuminant estimate: per-channel mean over the global mean.

    A neutral frame maps to ``[1, 1, 1]``; a warm cast raises the red
    component. Invariant to uniform brightness scaling.
    """
    means = frame.reshape(-1, 3).astype(np.float64).mean(axis=0)
    overall = means.mean()
    if overall == 0.0:
        return np.ones(3, dtype=np.float32)
    return (means / overall).astype(np.float32)


def color_features(frame: NDArray[np.uint8]) -> NDArray[np.float32]:
    """The full color feature vector of one frame (``COLOR_FEATURE_DIM``,)."""
    return np.concatenate([channel_histograms(frame), gray_world_white_point(frame)])


def color_similarity(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    """Similarity of two color feature vectors in ``[0, 1]``; 1 = identical.

    Combines histogram total-variation distance (mean over channels) with
    the white-point L1 gap, clamped into the unit interval. Symmetric and
    pure — identical inputs score exactly 1.0.
    """
    hist_a = a[:_HISTOGRAM_PART].reshape(3, HISTOGRAM_BINS)
    hist_b = b[:_HISTOGRAM_PART].reshape(3, HISTOGRAM_BINS)
    total_variation = float(0.5 * np.abs(hist_a - hist_b).sum(axis=1).mean())
    white_point_gap = min(float(np.abs(a[_HISTOGRAM_PART:] - b[_HISTOGRAM_PART:]).mean()), 1.0)
    score = 1.0 - (_TV_WEIGHT * total_variation + _WHITE_POINT_WEIGHT * white_point_gap)
    return float(np.clip(score, 0.0, 1.0))


class ColorSignatureEmbedder:
    """Production ``color_signature`` embedder for reference packs.

    Decodes a reference image (any PIL-readable format) and returns its
    :func:`color_features` — the exact function the color check applies to
    take frames. Fulfils :class:`raccord.world.ports.Embedder`; needs
    nothing from the ``[ml]`` extra.
    """

    @property
    def model_id(self) -> str:
        """Provenance identifier recorded alongside embeddings."""
        return f"raccord-color-features-v1-bins{HISTOGRAM_BINS}"

    def embed_image(self, png_bytes: bytes) -> NDArray[np.float32]:
        """Color feature vector of one reference image."""
        image = Image.open(BytesIO(png_bytes)).convert("RGB")
        return color_features(np.asarray(image, dtype=np.uint8))
