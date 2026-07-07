"""Ports: Protocols for the linter's external machinery (I5).

Video decoding and face models are heavy dependencies; the linter only sees
these Protocols. Real implementations live in :mod:`raccord.lint.impl_ml`
behind the ``[ml]`` extra; tests use deterministic Fakes driven by fixture
metadata (no GPU, no network).
"""

from collections.abc import Iterator, Mapping, Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from raccord.lint.models import Box, ContractView, Pose, Verdict


class FrameVerifier(Protocol):
    """Judges already-decoded frames against a contract (M10).

    The frames-first sibling of :class:`raccord.orchestrate.ports.Verifier`:
    the pipeline verifies stored take bytes, while external frames (the
    ComfyUI node path) arrive pre-decoded. A stack that implements both
    should route its bytes path through ``verify_frames`` so the two entry
    points share one code path.
    """

    def verify_frames(self, frames: Sequence[NDArray[np.uint8]], contract: ContractView) -> Verdict:
        """Run the check suite over the frames and fuse a verdict."""
        ...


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


class VLMJudge(Protocol):
    """Small local VLM answering constrained-JSON questions (M7).

    Escalation-only per blueprint: verdict fusion consults it through
    :class:`raccord.lint.judge.SemanticJudgeCheck`, never as a first-line
    check. The port returns the raw reply; the caller validates it against
    the schema and retries once before giving up as undecidable.
    """

    @property
    def model_id(self) -> str:
        """Stable identifier recorded in verdict provenance."""
        ...

    def ask(
        self,
        frames: Sequence[NDArray[np.uint8]],
        question: str,
        json_schema: Mapping[str, JsonValue],
    ) -> JsonValue:
        """One constrained-JSON answer about the sampled frames."""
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
