"""Real ML implementations of the lint ports (``[ml]`` extra; never in CI).

SCRFD detection + ArcFace identity embeddings via insightface, video
decoding via imageio/ffmpeg, appearance/style embeddings via open_clip (M5),
open-vocabulary object detection via OWLv2/transformers (M5). Importing this
module without the extra installed raises
:class:`raccord.core.errors.RaccordError` with install instructions — see
``docs/ml-setup.md``. No test imports this module (I5); CI runs entirely on
the deterministic fakes.
"""

from collections.abc import Iterator, Sequence
from io import BytesIO

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from raccord.core.errors import RaccordError
from raccord.lint.models import Box

try:
    import imageio.v3 as iio
    import open_clip
    import torch
    from insightface.app import FaceAnalysis
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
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


class OpenClipAppearanceEmbedder:
    """CLIP/SigLIP-class appearance embedder (M5).

    Fulfils :class:`raccord.world.ports.Embedder`: one model embeds both
    reference-pack images (``world.compute_embeddings``) and check-time
    subject crops / full frames, so canon and observation share one space.
    """

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: str = "cpu",
    ) -> None:
        """Load the open_clip image tower (weights download on first use)."""
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self._model = model.eval().to(device)
        self._preprocess = preprocess
        self._device = device
        self._model_id = f"open-clip-{model_name}-{pretrained}"

    @property
    def model_id(self) -> str:
        """Provenance identifier recorded alongside embeddings."""
        return self._model_id

    def embed_image(self, png_bytes: bytes) -> NDArray[np.float32]:
        """L2-normalized image embedding of one image's bytes."""
        image = Image.open(BytesIO(png_bytes)).convert("RGB")
        tensor = self._preprocess(image).unsqueeze(0).to(self._device)
        with torch.no_grad():
            features = self._model.encode_image(tensor)
        vector = np.asarray(features[0].cpu().numpy(), dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        return (vector / norm).astype(np.float32) if norm > 0.0 else vector


class OwlV2ObjectDetector:
    """OWLv2 open-vocabulary object detector (M5).

    Fulfils :class:`raccord.lint.ports.ObjectDetector`: boxes matching the
    queried labels, clamped to the frame and sorted left-to-right,
    top-to-bottom.
    """

    def __init__(
        self,
        model_name: str = "google/owlv2-base-patch16-ensemble",
        device: str = "cpu",
        score_threshold: float = 0.2,
    ) -> None:
        """Load the OWLv2 processor + model (weights download on first use)."""
        self._processor = Owlv2Processor.from_pretrained(model_name)
        self._model = Owlv2ForObjectDetection.from_pretrained(model_name).eval().to(device)
        self._device = device
        self._score_threshold = score_threshold

    def detect(self, frame: NDArray[np.uint8], labels: Sequence[str]) -> tuple[Box, ...]:
        """Boxes matching any queried label, in deterministic order."""
        if not labels:
            return ()
        image = Image.fromarray(frame, mode="RGB")
        inputs = self._processor(text=[list(labels)], images=image, return_tensors="pt").to(
            self._device
        )
        with torch.no_grad():
            outputs = self._model(**inputs)
        target_sizes = torch.tensor([[frame.shape[0], frame.shape[1]]])
        (result,) = self._processor.post_process_object_detection(
            outputs, threshold=self._score_threshold, target_sizes=target_sizes
        )
        height, width = frame.shape[:2]
        boxes = []
        for raw in result["boxes"]:
            x0, y0, x1, y1 = (int(round(float(v))) for v in raw.tolist())
            x0, y0 = max(x0, 0), max(y0, 0)
            x1, y1 = min(x1, width), min(y1, height)
            if x1 > x0 and y1 > y0:
                boxes.append(Box(x0, y0, x1, y1))
        return tuple(sorted(boxes, key=lambda box: (box.x0, box.y0)))
