# Real ML setup for the continuity linter (`[ml]` extra)

The linter's real models live behind ports (I5): nothing in the library, the
tests, or CI needs them. Install the extra only on the machine that verifies
renders.

## Install

```bash
uv sync --extra ml
```

This pulls:

| Package | Role |
|---------|------|
| `insightface` | SCRFD face detection + ArcFace identity embeddings (`buffalo_l` pack) |
| `onnxruntime` | Inference runtime for insightface. Swap in `onnxruntime-gpu` manually for CUDA |
| `imageio[ffmpeg]` | Video decoding for `ImageIoVideoReader` |

On first use insightface downloads its model pack (~300 MB) to
`~/.insightface/models/`. That is a one-time network fetch at setup time —
verification itself runs fully local afterwards.

## Wiring

```python
from raccord.lint.impl_ml import ArcFaceEmbedder, ImageIoVideoReader, InsightFaceDetector

reader = ImageIoVideoReader()
detector = InsightFaceDetector()          # shares weights if you pass one FaceAnalysis
embedder = ArcFaceEmbedder()
```

These fulfil the `VideoReader` / `FaceDetector` / `FaceEmbedder` protocols in
`raccord.lint.ports` and drop into `IdentityCheck(detector, embedder)`
directly. Frames are RGB at the ports; the wrappers convert to BGR for
insightface internally. Note that `ArcFaceEmbedder` re-detects inside the
crop to find alignment keypoints — pad tight detector boxes with some margin
if embedding raises "no face found in crop".

The color check needs nothing from this extra: both the per-frame features
and the reference-pack canon (`raccord.lint.features.ColorSignatureEmbedder`,
for `world.compute_embeddings`) are pure numpy + PIL.

## VRAM expectations

- SCRFD (det) + ArcFace (recognition): **~1–2 GB** VRAM at 640×640 detection
  size; comfortably inside the blueprint's 4–6 GB verifier-stack budget.
- CPU-only works (`onnxruntime` default wheel); expect a few frames/second —
  fine for overnight batch verification, slow for interactive use.
- The generator must be unloaded before the verifier stack loads on a single
  24 GB-class GPU; that phase scheduling is the M4 orchestrator's job.

## Rules that keep CI green

- Importing `raccord.lint.impl_ml` without the extra raises `RaccordError`
  with install instructions — nothing else in the package imports it.
- No test may import it (I5); tests run on the deterministic fakes in
  `tests/lint/fakes.py`. The architecture test
  (`tests/test_architecture.py`) enforces that heavy ML imports appear only
  in impl modules under `adapters/` and `lint/`.
