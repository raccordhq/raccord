"""Deterministic fakes and builders for world-layer tests (I5: no GPU/network)."""

import hashlib

import numpy as np
from numpy.typing import NDArray

from raccord.world.descriptors import (
    CharacterDescriptor,
    Hair,
    LocationDescriptor,
    PropDescriptor,
    StyleDescriptor,
)


class FakeEmbedder:
    """Embedder fake: vector deterministically derived from sha256 of input.

    The model id participates in the hash, so differently named fakes
    produce different vectors for the same image — like real per-kind models.
    """

    def __init__(self, model_id: str = "fake-embedder-v1", dim: int = 16) -> None:
        if not 1 <= dim <= 32:
            raise ValueError("dim must be within the sha256 digest (1..32)")
        self._model_id = model_id
        self._dim = dim

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed_image(self, png_bytes: bytes) -> NDArray[np.float32]:
        digest = hashlib.sha256(self._model_id.encode("utf-8") + png_bytes).digest()
        raw = np.frombuffer(digest[: self._dim], dtype=np.uint8)
        return (raw.astype(np.float32) / 255.0).copy()


def character_descriptor(hair_color: str = "#8b4513") -> CharacterDescriptor:
    return CharacterDescriptor(
        hair=Hair(color_hex=hair_color, length="long", style="wavy"),
        eyes="green",
        build="slim",
        age_band="30s",
        skin_tone="olive",
        distinguishing_marks=("scar over left eyebrow",),
    )


def prop_descriptor(category: str = "weapon") -> PropDescriptor:
    return PropDescriptor(
        category=category,
        materials=("steel", "leather"),
        color_hex="#4a4a4a",
        distinguishing=("nicked crossguard",),
    )


def location_descriptor() -> LocationDescriptor:
    return LocationDescriptor(
        palette=("#1f2833", "#c5c6c7"),
        lighting_default="overcast noon",
    )


def style_descriptor() -> StyleDescriptor:
    return StyleDescriptor(
        medium="35mm film",
        palette=("#0b0c10", "#66fcf1"),
        grain="fine",
        lens_language="anamorphic wides",
    )
