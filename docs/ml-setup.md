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
| `torch` + `open-clip-torch` | Appearance/style embeddings for `OpenClipAppearanceEmbedder` (M5) |
| `transformers` | OWLv2 open-vocabulary prop detection for `OwlV2ObjectDetector` (M5) |

On first use insightface downloads its model pack (~300 MB) to
`~/.insightface/models/`; open_clip and OWLv2 weights land in the Hugging
Face cache (~2 GB combined). These are one-time network fetches at setup
time — verification itself runs fully local afterwards.

## Wiring

```python
from raccord.lint.impl_ml import (
    ArcFaceEmbedder,
    ImageIoVideoReader,
    InsightFaceDetector,
    OpenClipAppearanceEmbedder,
    OwlV2ObjectDetector,
)

reader = ImageIoVideoReader()
detector = InsightFaceDetector()          # shares weights if you pass one FaceAnalysis
embedder = ArcFaceEmbedder()
appearance = OpenClipAppearanceEmbedder() # world Embedder: packs AND crops, one space
objects = OwlV2ObjectDetector()           # lint ObjectDetector: detect(frame, labels)
```

These fulfil the `VideoReader` / `FaceDetector` / `FaceEmbedder` /
`ObjectDetector` protocols in `raccord.lint.ports` (plus the world `Embedder`
port) and drop into `IdentityCheck(detector, embedder)`,
`AppearanceStyleCheck(objects, appearance)`, and
`PropPresenceCheck(objects)` directly. Frames are RGB at the ports; the
wrappers convert to BGR for insightface internally. Note that
`ArcFaceEmbedder` re-detects inside the crop to find alignment keypoints —
pad tight detector boxes with some margin if embedding raises "no face found
in crop". The appearance embedder must be the SAME model that computed the
entity/style `appearance` embeddings via `world.compute_embeddings`, or
canon and crops live in different spaces.

## Smoke test (M5)

`scripts/smoke_ml.py` runs the identity + appearance + prop real
implementations over one of your clips against a folder of reference images
and prints a mini-report — the quickest way to confirm the real stack works
on your machine before an overnight batch:

```bash
uv run python scripts/smoke_ml.py clip.mp4 refs/ --label "woman in red coat"
uv run python scripts/smoke_ml.py clip.mp4 refs/ --label sword --kind prop
```

It is excluded from CI (no GPU/network there); expect the first run to
download model weights.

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
