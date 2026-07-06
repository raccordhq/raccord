"""Deterministic fake render backend: bundles → synthetic clips (no GPU).

Fulfils the :class:`raccord.adapters.ports.BackendAdapter` protocol for the
``fake`` model family. Identity fidelity works like a real model's: each
selected reference blob paints one face whose identity vector is the
unit-hash of the blob bytes — the same function lint's synthetic reference
embedder applies to packs, so a state whose selected references equal its
pack verifies at cosine 1.0. Fidelity degrades honestly when the reference
budget truncates a pack, exactly like a real backend under-conditioning.

The whole clip derives from the bundle alone (plus blob content), so
identical bundles produce byte-identical "videos" (I2).
"""

from collections.abc import Sequence
from typing import Protocol

from raccord.adapters.ports import Job, JobHandle, TakeDraft
from raccord.adapters.registry import PinnedModel, validate_pins
from raccord.compile.bundle import bundle_hash
from raccord.compile.defaults import load_family_defaults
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
from raccord.core.hashing import content_hash, sha256_hex
from raccord.core.ids import BlobRef

FAKE_FAMILY = "fake"
FAKE_TEMPLATE_ID = "fake-synthetic"
FAKE_CHECKPOINT_NAME = "fake-checkpoint"
FAKE_CHECKPOINT_HASH = sha256_hex(b"raccord-fake-checkpoint-v1")

_FPS = 16.0
_FACE_SLOTS = ((2, 8, 15, 40), (17, 8, 30, 40), (32, 8, 45, 40), (47, 8, 60, 40))
_DEFAULT_GPU_SECONDS = 30.0


class BlobReader(Protocol):
    """Read access to the content-addressed blob store (structural, I1)."""

    def get(self, ref: BlobRef) -> bytes:
        """Bytes of one blob."""
        ...


class FakeBackend:
    """Render backend that fabricates deterministic synthetic clips."""

    def __init__(
        self,
        blobs: BlobReader,
        gpu_seconds_per_take: float = _DEFAULT_GPU_SECONDS,
        *,
        pinned: Sequence[PinnedModel] | None = None,
    ):
        """Wire the backend to the project's blob store.

        Args:
            blobs: Blob reader for reference images and chain frames.
            gpu_seconds_per_take: Simulated cost reported per collect.
            pinned: Registry rows to validate bundles against (M8, I2).
                ``None`` skips the guard so tests and fixtures can build
                backends without a registry; the CLI always wires the
                project registry in.
        """
        self._blobs = blobs
        self._gpu_seconds = gpu_seconds_per_take
        self._pinned = tuple(pinned) if pinned is not None else None
        self._submitted: dict[str, Job] = {}

    def capabilities(self) -> CapabilityProfile:
        """The fake family's capability profile (from its data file)."""
        return load_family_defaults(FAKE_FAMILY).capabilities

    def lower(self, bundle: ConditioningBundle) -> Job:
        """Deterministically lower a bundle to a synthetic-clip job.

        Raises:
            UnpinnedModelError: If pins were given and the bundle
                references an unregistered model (I2).
            ModelHashMismatchError: If pins were given and a referenced
                model's registered hash differs (I2).
        """
        if self._pinned is not None:
            validate_pins(bundle, self._pinned)
        clip = self._clip_for(bundle)
        graph = {"backend": FAKE_FAMILY, "clip": encode_clip(clip).decode("utf-8")}
        return Job(
            graph=graph,
            graph_hash=content_hash(graph),
            bundle_hash=bundle_hash(bundle),
            template_id=FAKE_TEMPLATE_ID,
            template_version=1,
        )

    def submit(self, job: Job) -> JobHandle:
        """Queue the job in-process; the handle's id is the graph hash."""
        self._submitted[job.graph_hash] = job
        return JobHandle(
            job_id=job.graph_hash,
            graph_hash=job.graph_hash,
            template_id=job.template_id,
            template_version=job.template_version,
        )

    def collect(self, handle: JobHandle) -> TakeDraft:
        """Return the fabricated clip with simulated runtime stats.

        Raises:
            RaccordError: If the handle was never submitted here.
        """
        job = self._submitted.get(handle.job_id)
        if job is None:
            raise RaccordError(f"unknown fake job {handle.job_id!r}")
        clip_text = job.graph["clip"]
        assert isinstance(clip_text, str)
        return TakeDraft(
            video_bytes=clip_text.encode("utf-8"),
            runtime_stats={"gpu_seconds": self._gpu_seconds, "backend": FAKE_FAMILY},
            backend_graph_hash=handle.graph_hash,
        )

    def _clip_for(self, bundle: ConditioningBundle) -> SyntheticClip:
        if len(bundle.references) > len(_FACE_SLOTS):
            raise RaccordError(
                f"fake backend supports at most {len(_FACE_SLOTS)} references; "
                f"bundle carries {len(bundle.references)}"
            )
        faces = tuple(
            SyntheticFace(
                *_FACE_SLOTS[i],
                vector=unit_hash_vector(self._blobs.get(ref)),
                # same salt the synthetic 'appearance' reference embedder uses,
                # so canon and painted look agree by construction (M5)
                appearance=unit_hash_vector(b"appearance:" + self._blobs.get(ref)),
            )
            for i, ref in enumerate(bundle.references)
        )
        seed = bundle.seed
        base = (seed % 199, (seed >> 8) % 199, (seed >> 16) % 199)
        body = SyntheticFrame(base_color=base, faces=faces)
        count = bundle.sampler_params.frames
        frames: list[SyntheticFrame] = []
        if bundle.chain_frame is not None:
            chained = decode_clip(self._blobs.get(bundle.chain_frame.blob))
            if not chained.frames:
                raise RaccordError("chain frame blob decodes to an empty clip")
            frames.append(chained.frames[0])
        while len(frames) < count:
            frames.append(body)
        return SyntheticClip(fps=_FPS, frames=tuple(frames))


class SyntheticFrameExtractor:
    """M2 FrameExtractor over synthetic clips (chain-frame decoding).

    Each extracted "frame" is a one-frame synthetic clip — self-describing
    bytes the fake backend and the lint synthetic stack both understand.
    """

    def extract_last_frames(self, video_bytes: bytes, count: int) -> list[bytes]:
        """The trailing ``count`` frames, oldest first."""
        clip = decode_clip(video_bytes)
        return [
            encode_clip(SyntheticClip(fps=clip.fps, frames=(frame,)))
            for frame in clip.frames[-count:]
        ]
