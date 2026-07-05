"""Real ML implementations of the lint ports (``[ml]`` extra; never in CI).

SCRFD detection + ArcFace identity embeddings via insightface, video
decoding via imageio/ffmpeg. Importing this module without the extra
installed raises :class:`raccord.core.errors.RaccordError` with install
instructions — see ``docs/ml-setup.md``. No test imports this module (I5);
CI runs entirely on the deterministic fakes.
"""

from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray

from raccord.core.errors import RaccordError
from raccord.lint.models import Box

try:
    import imageio.v3 as iio
    from insightface.app import FaceAnalysis
except ImportError as exc:  # pragma: no cover - exercised only without [ml]
    raise RaccordError(
        "raccord.lint.impl_ml requires the [ml] extra (uv sync --extra ml); see docs/ml-setup.md"
    ) from exc

_VIDEO_EXTENSION = ".mp4"


class ImageIoVideoReader:
    """VideoReader over imageio/ffmpeg (fulfils :class:`raccord.lint.ports.VideoReader`)."""

    def frames(self, video_bytes: bytes) -> Iterator[NDArray[np.uint8]]:
        """Decode frames as HxWx3 uint8 RGB, in playback order."""
        for frame in iio.imiter(video_bytes, extension=_VIDEO_EXTENSION):
            yield np.asarray(frame, dtype=np.uint8)

    def fps(self, video_bytes: bytes) -> float:
        """Frames per second from container metadata."""
        return float(iio.immeta(video_bytes, extension=_VIDEO_EXTENSION)["fps"])

    def frame_count(self, video_bytes: bytes) -> int:
        """Total decoded frame count (a full decode pass; used rarely)."""
        return sum(1 for _ in self.frames(video_bytes))


def _face_analysis(det_size: tuple[int, int]) -> "FaceAnalysis":
    app = FaceAnalysis(allowed_modules=["detection", "recognition"])
    app.prepare(ctx_id=0, det_size=det_size)
    return app


def _to_bgr(frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """insightface follows the OpenCV BGR convention; the ports carry RGB."""
    return np.ascontiguousarray(np.asarray(frame)[:, :, ::-1])


class InsightFaceDetector:
    """SCRFD face detector (fulfils :class:`raccord.lint.ports.FaceDetector`).

    Model weights download to ``~/.insightface`` on first use; pass a
    prepared ``FaceAnalysis`` to share one instance with the embedder.
    """

    def __init__(
        self, app: "FaceAnalysis | None" = None, det_size: tuple[int, int] = (640, 640)
    ) -> None:
        """Wrap (or lazily create) an insightface FaceAnalysis app."""
        self._app = app if app is not None else _face_analysis(det_size)

    def detect(self, frame: NDArray[np.uint8]) -> tuple[Box, ...]:
        """Face boxes clamped to the frame, sorted left-to-right, top-to-bottom."""
        height, width = frame.shape[:2]
        boxes = []
        for face in self._app.get(_to_bgr(frame)):
            x0, y0, x1, y1 = (int(round(float(v))) for v in face.bbox)
            x0, y0 = max(x0, 0), max(y0, 0)
            x1, y1 = min(x1, width), min(y1, height)
            if x1 > x0 and y1 > y0:
                boxes.append(Box(x0, y0, x1, y1))
        return tuple(sorted(boxes, key=lambda box: (box.x0, box.y0)))


class ArcFaceEmbedder:
    """ArcFace identity embedder (fulfils :class:`raccord.lint.ports.FaceEmbedder`).

    Embeds the largest face found in the crop; the crop should be a
    detector box, so it contains exactly one face.
    """

    def __init__(
        self, app: "FaceAnalysis | None" = None, det_size: tuple[int, int] = (640, 640)
    ) -> None:
        """Wrap (or lazily create) an insightface FaceAnalysis app."""
        self._app = app if app is not None else _face_analysis(det_size)

    @property
    def model_id(self) -> str:
        """Provenance identifier recorded alongside embeddings."""
        return "insightface-arcface-buffalo_l"

    def embed(self, crop: NDArray[np.uint8]) -> NDArray[np.float32]:
        """L2-normalized identity vector of the crop's largest face.

        Raises:
            RaccordError: If no face is found in the crop — callers pass
                detector boxes, so this signals a detector/embedder mismatch.
        """
        faces = self._app.get(_to_bgr(crop))
        if not faces:
            raise RaccordError(
                "no face found in crop; expected a detector box (SCRFD re-detects "
                "inside the crop — pad tight boxes with margin if this recurs)"
            )
        largest = max(faces, key=lambda face: float(face.bbox[2] - face.bbox[0]))
        return np.asarray(largest.normed_embedding, dtype=np.float32)
