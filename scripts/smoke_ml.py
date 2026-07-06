"""Real-ML smoke path (M5): run identity + appearance + prop checks on a real clip.

Usage (requires the ``[ml]`` extra: ``uv sync --extra ml``)::

    uv run python scripts/smoke_ml.py clip.mp4 refs/ --label "woman in red coat"
    uv run python scripts/smoke_ml.py clip.mp4 refs/ --label sword --kind prop

``refs/`` is a folder of canonical reference images of the subject (the
entity's reference pack). The script builds identity + appearance canon from
the pack, runs the real implementations (SCRFD/ArcFace, open_clip, OWLv2)
over the clip against a minimal single-subject contract, and prints a
mini-report. Model weights download on first use; everything runs locally
afterwards. Excluded from CI — no test imports this file (I5).
"""

import argparse
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from raccord.compile.defaults import load_family_defaults
from raccord.core.errors import NotFoundError, RaccordError
from raccord.core.storypos import StoryPos
from raccord.lint.appearance import AppearanceStyleCheck
from raccord.lint.identity import IdentityCheck
from raccord.lint.models import ColorStats, Verdict
from raccord.lint.props import PropPresenceCheck
from raccord.lint.verdict import VerdictEngine

_REF_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass(frozen=True)
class _Obligation:
    check_id: str
    subject_kind: str
    subject_id: str
    params: Mapping[str, JsonValue]
    threshold: float
    semantic: bool = False


@dataclass(frozen=True)
class _Contract:
    shot_id: str
    story_pos: StoryPos
    obligations: tuple[_Obligation, ...]


@dataclass
class _PackIndex:
    """WorldIndex over a reference folder: canon = mean embedding of the pack."""

    kind: str
    vectors: dict[str, NDArray[np.float32]] = field(default_factory=dict)

    def canonical_vector(self, state_id: str, kind: str) -> NDArray[np.float32]:
        try:
            return self.vectors[kind]
        except KeyError as exc:
            raise NotFoundError(f"no {kind!r} canon computed from the reference pack") from exc

    def entity_kind(self, entity_id: str) -> str:
        del entity_id
        return self.kind

    def sibling_color_stats(self, scene: int, exclude_shot_id: str) -> ColorStats | None:
        del scene, exclude_shot_id
        return None


def _mean_unit(vectors: Sequence[NDArray[np.float32]]) -> NDArray[np.float32]:
    mean = np.stack(vectors).mean(axis=0).astype(np.float32)
    norm = float(np.linalg.norm(mean))
    return mean / norm if norm > 0.0 else mean


def _report(verdict: Verdict) -> str:
    lines = [f"classification: {verdict.classification}"]
    for result in verdict.per_check:
        spans = ", ".join(f"{start}-{end}" for start, end in result.failing_spans) or "none"
        lines.append(
            f"  [{result.check_id}] score={result.score:.3f} failing_spans={spans}"
            f"\n    {result.diagnosis}"
        )
    if verdict.unchecked:
        lines.append(f"  unchecked: {', '.join(verdict.unchecked)}")
    lines.append(f"diagnosis: {verdict.diagnosis}")
    return "\n".join(lines)


def main() -> int:
    """Run the smoke path; returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Rendered clip (mp4)")
    parser.add_argument("refs", type=Path, help="Folder of reference images (the pack)")
    parser.add_argument("--label", required=True, help="Open-vocab detector query for the subject")
    parser.add_argument(
        "--kind", choices=("character", "prop"), default="character", help="Subject entity kind"
    )
    parser.add_argument("--device", default="cpu", help="torch device for open_clip/OWLv2")
    args = parser.parse_args()

    # imported here so the [ml] guard prints its install hint instead of a stack of import errors
    from raccord.lint.impl_ml import (
        ArcFaceEmbedder,
        ImageIoVideoReader,
        InsightFaceDetector,
        OpenClipAppearanceEmbedder,
        OwlV2ObjectDetector,
    )

    ref_paths = sorted(
        p for p in args.refs.iterdir() if p.suffix.lower() in _REF_SUFFIXES and p.is_file()
    )
    if not ref_paths:
        raise RaccordError(f"no reference images ({sorted(_REF_SUFFIXES)}) in {args.refs}")
    print(f"reading {args.video} against {len(ref_paths)} reference image(s)...")

    face_detector = InsightFaceDetector()
    face_embedder = ArcFaceEmbedder()
    appearance_embedder = OpenClipAppearanceEmbedder(device=args.device)
    object_detector = OwlV2ObjectDetector(device=args.device)

    import imageio.v3 as iio

    index = _PackIndex(kind=args.kind)
    index.vectors["appearance"] = _mean_unit(
        [appearance_embedder.embed_image(path.read_bytes()) for path in ref_paths]
    )
    if args.kind == "character":
        identity_vectors = []
        for path in ref_paths:
            image = np.asarray(iio.imread(path), dtype=np.uint8)
            identity_vectors.append(face_embedder.embed(image))
        index.vectors["identity"] = _mean_unit(identity_vectors)

    thresholds = load_family_defaults("wan2.x").thresholds
    subject = "smoke-entity/smoke-state"
    params: dict[str, JsonValue] = {
        "entity": args.label,
        "state": "default",
        "label": args.label,
    }
    obligations = [
        _Obligation("appearance", "entity_state", subject, params, thresholds["appearance"])
    ]
    if args.kind == "character":
        obligations.insert(
            0, _Obligation("identity", "entity_state", subject, params, thresholds["identity"])
        )
    else:
        obligations.append(
            _Obligation(
                "prop_presence", "entity_state", subject, params, thresholds["prop_presence"]
            )
        )
    contract = _Contract("smoke-shot", StoryPos(1, 1), tuple(obligations))

    frames = list(ImageIoVideoReader().frames(args.video.read_bytes()))
    print(f"decoded {len(frames)} frame(s); running checks (first run downloads weights)...")

    results = [
        *IdentityCheck(face_detector, face_embedder).run(frames, contract, index),
        *AppearanceStyleCheck(object_detector, appearance_embedder).run(frames, contract, index),
        *PropPresenceCheck(object_detector).run(frames, contract, index),
    ]
    verdict = VerdictEngine().fuse(results, contract)
    print(_report(verdict))
    return 0


if __name__ == "__main__":
    sys.exit(main())
