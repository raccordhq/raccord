"""Annotated evidence frames: failing frames rendered to PNG with boxes."""

from collections.abc import Sequence
from io import BytesIO

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from raccord.lint.models import Box


def annotate_frame(frame: NDArray[np.uint8], boxes: Sequence[Box]) -> bytes:
    """Render a frame to PNG bytes with red outlines around ``boxes``.

    Deterministic for identical inputs: PIL's PNG encoder embeds no
    timestamps or entropy (I2-friendly evidence blobs).
    """
    image = Image.fromarray(frame, mode="RGB")
    draw = ImageDraw.Draw(image)
    for box in boxes:
        draw.rectangle((box.x0, box.y0, box.x1 - 1, box.y1 - 1), outline=(255, 0, 0), width=1)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def encode_png(image: NDArray[np.uint8]) -> bytes:
    """Encode an HxWx3 uint8 RGB array to PNG bytes, deterministically.

    The bridge from lint-side numpy frames/crops to the world ``Embedder``
    port, which consumes image bytes (M5 appearance/style embeddings).
    """
    buffer = BytesIO()
    Image.fromarray(image, mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()
