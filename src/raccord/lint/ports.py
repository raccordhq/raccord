"""Ports: Protocols for the linter's external machinery (I5).

Video decoding and face models are heavy dependencies; the linter only sees
these Protocols. Real implementations live in :mod:`raccord.lint.impl_ml`
behind the ``[ml]`` extra; tests use deterministic Fakes driven by fixture
metadata (no GPU, no network).
"""

from collections.abc import Iterator, Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from raccord.lint.models import Box, Pose


class VideoReader(Protocol):
    """Decodes a rendered clip into frames."""

    def frames(self, video_bytes: bytes) -> Iterator[NDArray[np.uint8]]:
        """Yield frames as HxWx3 uint8 RGB arrays, in playback order."""
        ...

    def fps(self, video_bytes: bytes) -> float:
        """Frames per second of the clip."""
        ...

    def frame_count(self, video_bytes: bytes) -> int:
        """Total number of frames in the clip."""
        ...


class FaceDetector(Protocol):
    """Detects faces in one frame."""

    def detect(self, frame: NDArray[np.uint8]) -> tuple[Box, ...]:
        """Face boxes in a deterministic order (left-to-right, top-to-bottom)."""
        ...


class ObjectDetector(Protocol):
    """Open-vocabulary object detection in one frame (Grounding-DINO/OWLv2-class)."""

    def detect(self, frame: NDArray[np.uint8], labels: Sequence[str]) -> tuple[Box, ...]:
        """Boxes matching any queried label, deterministic order (left-to-right, top-to-bottom).

        Query one label at a time when the caller needs to know which label a
        box belongs to; the return order promise makes per-label calls stable.
        """
        ...


class DepthEstimator(Protocol):
    """Monocular depth estimation for one frame (MiDaS/DepthAnything-class, M6)."""

    def depth_map(self, frame: NDArray[np.uint8]) -> NDArray[np.float32]:
        """Low-resolution depth map: HxW floats, monotone with distance.

        Resolution may differ from the frame's; the geometry check reduces
        the map to a coarse layout signature, so only relative structure
        matters.
        """
        ...


class PoseEstimator(Protocol):
    """Subject pose estimation within a located box (M6)."""

    def pose(self, frame: NDArray[np.uint8], box: Box) -> Pose:
        """Keypoints plus facing vector for the subject inside ``box``.

        ``facing`` is a 2D screen-space direction: a negative x component
        faces screen-left, positive faces screen-right.
        """
        ...


class FaceEmbedder(Protocol):
    """Embeds one face crop into an identity vector."""

    @property
    def model_id(self) -> str:
        """Stable identifier of the embedding model (recorded as provenance)."""
        ...

    def embed(self, crop: NDArray[np.uint8]) -> NDArray[np.float32]:
        """Identity vector for a face crop (HxWx3 uint8 RGB)."""
        ...
