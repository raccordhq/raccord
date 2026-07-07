"""Type conversions, localized here (M10): torch/PIL <-> numpy frames.

ComfyUI's IMAGE convention is a float32 torch tensor shaped ``[B, H, W, C]``
in ``[0, 1]``; raccord's lint checks consume ``HxWx3`` uint8 RGB numpy
frames. Everything torch-shaped is handled by duck-typing (``.detach()``,
``.numpy()``), so this module imports cleanly — and unit-tests — without
torch installed (M10 acceptance 2); torch and imageio imports are guarded
inside the only functions that truly need them.
"""

from collections.abc import Sequence
from io import BytesIO

import numpy as np
from numpy.typing import NDArray
from PIL import Image


def image_batch_to_frames(batch: object) -> list[NDArray[np.uint8]]:
    """An IMAGE batch (torch tensor or numpy, float 0..1 or uint8) → uint8 frames.

    Raises:
        ValueError: If the batch is not ``[B, H, W, C]``-shaped (a single
            ``[H, W, C]`` frame is promoted to a one-frame batch).
    """
    array = _to_numpy(batch)
    if array.ndim == 3:
        array = array[None, ...]
    if array.ndim != 4:
        raise ValueError(f"expected a BxHxWxC image batch, got shape {array.shape}")
    if array.dtype == np.uint8:
        return [np.ascontiguousarray(frame) for frame in array]
    scaled = np.round(np.clip(array.astype(np.float32), 0.0, 1.0) * 255.0)
    return [frame.astype(np.uint8) for frame in scaled]


def frames_to_image_batch(frames: Sequence[NDArray[np.uint8]]) -> object:
    """uint8 frames → IMAGE batch: a torch tensor under ComfyUI, numpy without.

    Raises:
        ValueError: If ``frames`` is empty.
    """
    if not len(frames):
        raise ValueError("no frames to batch")
    stacked = np.stack([np.asarray(f, dtype=np.uint8) for f in frames]).astype(np.float32) / 255.0
    try:
        import torch  # guarded: present under ComfyUI, absent in CPU-only CI
    except ImportError:
        return stacked
    return torch.from_numpy(stacked)


def image_bytes_to_frame(data: bytes) -> NDArray[np.uint8] | None:
    """Decode image bytes (reference blobs) to one uint8 frame; None if undecodable.

    Real reference packs are PNG/JPEG; the fake family's synthetic clip
    bytes are not decodable images — callers treat ``None`` as "no image".
    """
    try:
        with Image.open(BytesIO(data)) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8)
    except (OSError, ValueError):
        return None


def frames_to_video_bytes(frames: Sequence[NDArray[np.uint8]], fps: float = 16.0) -> bytes:
    """Encode frames to MP4 bytes for RaccordPersistTake.

    Raises:
        RuntimeError: When imageio (the ``[ml]`` extra) is not installed —
            pass a rendered video file path to the node instead.
    """
    try:
        import imageio.v3 as iio  # guarded: [ml] extra, absent in CPU-only CI
    except ImportError as exc:  # pragma: no cover - CI never has imageio
        raise RuntimeError(
            "encoding frames to video needs imageio (install raccord's [ml] extra); "
            "alternatively wire a video file path into RaccordPersistTake"
        ) from exc
    buffer = BytesIO()  # pragma: no cover - CI never has imageio
    iio.imwrite(buffer, np.stack(frames), extension=".mp4", fps=fps)  # pragma: no cover
    return buffer.getvalue()  # pragma: no cover


def _to_numpy(batch: object) -> NDArray[np.float32] | NDArray[np.uint8]:
    if isinstance(batch, np.ndarray):
        return batch
    detach = getattr(batch, "detach", None)
    if callable(detach):  # torch tensor, duck-typed so torch is never imported
        return np.asarray(detach().cpu().numpy())
    return np.asarray(batch)
