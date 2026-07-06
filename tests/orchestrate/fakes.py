"""Orchestrator test fakes: backend wrappers over the src fake pipeline."""

import math

from raccord.adapters.fake_backend import FakeBackend
from raccord.compile.models import CapabilityProfile, ConditioningBundle
from raccord.core.clips import (
    SyntheticClip,
    SyntheticFace,
    SyntheticFrame,
    decode_clip,
    encode_clip,
    unit_hash_vector,
)
from raccord.core.errors import RaccordError
from raccord.orchestrate.ports import RenderResult

DRIFT_FRAMES = 6
"""Frames drifted at the clip tail: 6 of 32 = 18.75% — repairable territory."""

DRIFT_ANGLE = math.radians(75)  # cos 75° ≈ 0.26: far below the 0.62 threshold


class AdapterRenderBackend:
    """RenderBackend over a BackendAdapter (mirrors the CLI's wiring)."""

    def __init__(self, adapter: FakeBackend) -> None:
        self._adapter = adapter

    def capabilities(self) -> CapabilityProfile:
        return self._adapter.capabilities()

    def render(self, bundle: ConditioningBundle) -> RenderResult:
        job = self._adapter.lower(bundle)
        draft = self._adapter.collect(self._adapter.submit(job))
        gpu = draft.runtime_stats.get("gpu_seconds", 0.0)
        assert isinstance(gpu, int | float)
        return RenderResult(
            video_bytes=draft.video_bytes,
            gpu_seconds=float(gpu),
            backend_graph_hash=draft.backend_graph_hash,
            template_id=job.template_id,
            template_version=job.template_version,
        )


def _rotate(vector: tuple[float, ...], angle: float) -> tuple[float, ...]:
    """Rotate a unit vector toward a fixed orthogonal direction."""
    other = unit_hash_vector(b"drift-ortho-direction", dim=len(vector))
    dot = sum(a * b for a, b in zip(vector, other, strict=True))
    ortho = [b - dot * a for a, b in zip(vector, other, strict=True)]
    norm = math.sqrt(sum(v * v for v in ortho))
    ortho = [v / norm for v in ortho]
    return tuple(
        math.cos(angle) * a + math.sin(angle) * o for a, o in zip(vector, ortho, strict=True)
    )


def drift_result(result: RenderResult, drift_frames: int = DRIFT_FRAMES) -> RenderResult:
    """Rotate the face identities of a render's tail frames past threshold."""
    clip = decode_clip(result.video_bytes)
    drift_from = len(clip.frames) - drift_frames
    frames = []
    for idx, frame in enumerate(clip.frames):
        if idx < drift_from:
            frames.append(frame)
            continue
        frames.append(
            SyntheticFrame(
                base_color=frame.base_color,
                faces=tuple(
                    SyntheticFace(
                        f.x0,
                        f.y0,
                        f.x1,
                        f.y1,
                        _rotate(f.vector, DRIFT_ANGLE),
                        appearance=f.appearance,
                    )
                    for f in frame.faces
                ),
            )
        )
    drifted = encode_clip(SyntheticClip(fps=clip.fps, frames=tuple(frames)))
    return RenderResult(
        video_bytes=drifted,
        gpu_seconds=result.gpu_seconds,
        backend_graph_hash=result.backend_graph_hash,
        template_id=result.template_id,
        template_version=result.template_version,
    )


class DriftingBackend(AdapterRenderBackend):
    """Fake backend that persistently drifts identities at the clip tail.

    Every attempt drifts (the fault never self-heals), so the ladder runs
    its full course: re-seed, harden, exhaust. ``drift_frames`` sizes the
    fault relative to the M7 repair gate (20% of 32 frames) and the
    repairable ceiling (25%): 5 is repair-localized, 7 is repairable but
    too widespread to patch.
    """

    def __init__(self, adapter: FakeBackend, drift_frames: int = DRIFT_FRAMES) -> None:
        super().__init__(adapter)
        self._drift_frames = drift_frames

    def render(self, bundle: ConditioningBundle) -> RenderResult:
        return drift_result(super().render(bundle), self._drift_frames)


class FlakyFirstRenderBackend(AdapterRenderBackend):
    """Drifts only the very first render — the normal drift-recovery path.

    The parent's attempt 1 comes back repairable; its re-seed (and anything
    chained downstream) renders clean.
    """

    def __init__(self, adapter: FakeBackend) -> None:
        super().__init__(adapter)
        self._calls = 0

    def render(self, bundle: ConditioningBundle) -> RenderResult:
        self._calls += 1
        result = super().render(bundle)
        return drift_result(result) if self._calls == 1 else result


CHAIN_GOOD = (40, 80, 120)
CHAIN_BAD = (200, 40, 40)


def flicker_tail(result: RenderResult) -> RenderResult:
    """Alternate the last 8 frames' base colors: verdict-clean, tail-unstable.

    Faces are untouched (identity and appearance stay canonical, so the
    verdict passes); only the background alternates, so every tail
    candidate's stability score is the low cross-color similarity — 'the
    parent tail scored poorly' without any check failing.
    """
    clip = decode_clip(result.video_bytes)
    frames = list(clip.frames)
    for offset in range(8):
        idx = len(frames) - 8 + offset
        color = CHAIN_GOOD if offset % 2 == 0 else CHAIN_BAD
        frames[idx] = SyntheticFrame(base_color=color, faces=frames[idx].faces)
    flickered = encode_clip(SyntheticClip(fps=clip.fps, frames=tuple(frames)))
    return RenderResult(
        video_bytes=flickered,
        gpu_seconds=result.gpu_seconds,
        backend_graph_hash=result.backend_graph_hash,
        template_id=result.template_id,
        template_version=result.template_version,
    )


class ChainSeamBackend(AdapterRenderBackend):
    """Parent tails flicker; children drift on the first-chosen chain frame.

    The first chain frame the compiler picks (rank 0) is remembered as the
    bad seam: every child render chained on that exact frame drifts, any
    other chain frame renders clean — the fault shape M5's ladder step 3
    (chain-frame substitution) exists to fix.
    """

    def __init__(self, adapter: FakeBackend, parent_pos: str) -> None:
        super().__init__(adapter)
        self._parent_pos = parent_pos
        self._seam_blob: str | None = None

    def render(self, bundle: ConditioningBundle) -> RenderResult:
        result = super().render(bundle)
        if str(bundle.story_pos) == self._parent_pos:
            return flicker_tail(result)
        if bundle.chain_frame is None:
            return result
        blob = bundle.chain_frame.blob.sha256
        if self._seam_blob is None:
            self._seam_blob = blob
        return drift_result(result) if blob == self._seam_blob else result


class ColorFaultBackend(AdapterRenderBackend):
    """Uniform scene tone with a persistent, localized tonal excursion (M7).

    Every render comes back with base colors forced to the scene canon,
    except a fixed span shifted off-tone — the localized color fault the
    ladder's repair-first path exists to fix without a re-roll. Faces are
    untouched, so identity and appearance stay canonical.
    """

    def __init__(
        self,
        adapter: FakeBackend,
        canon: tuple[int, int, int],
        shifted: tuple[int, int, int],
        span: tuple[int, int],
    ) -> None:
        super().__init__(adapter)
        self._canon = canon
        self._shifted = shifted
        self._span = span

    def render(self, bundle: ConditioningBundle) -> RenderResult:
        result = super().render(bundle)
        clip = decode_clip(result.video_bytes)
        start, end = self._span
        frames = tuple(
            SyntheticFrame(
                base_color=self._shifted if start <= idx < end else self._canon,
                faces=frame.faces,
            )
            for idx, frame in enumerate(clip.frames)
        )
        recolored = encode_clip(SyntheticClip(fps=clip.fps, frames=frames))
        return RenderResult(
            video_bytes=recolored,
            gpu_seconds=result.gpu_seconds,
            backend_graph_hash=result.backend_graph_hash,
            template_id=result.template_id,
            template_version=result.template_version,
        )


class ExplodingBackend(AdapterRenderBackend):
    """Raises a domain error for one story position; renders the rest."""

    def __init__(self, adapter: FakeBackend, fail_pos: str) -> None:
        super().__init__(adapter)
        self._fail_pos = fail_pos

    def render(self, bundle: ConditioningBundle) -> RenderResult:
        if str(bundle.story_pos) == self._fail_pos:
            raise RaccordError(f"backend exploded on {self._fail_pos}")
        return super().render(bundle)
