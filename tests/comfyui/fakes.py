"""Fixture-driven verifier and backend for testing nodes through the facade.

The verifier implements BOTH the orchestrate ``Verifier`` protocol (bytes)
and the lint ``FrameVerifier`` protocol (frames), with the bytes door
decoding and falling through to the frames door — so the M10 acceptance-4
"single code path" claim is literal: the pipeline run and the node lint
execute the same ``verify_frames`` on the same instance.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from raccord.compile.defaults import load_family_defaults
from raccord.compile.models import CapabilityProfile, ConditioningBundle
from raccord.lint.color import ColorLightingCheck
from raccord.lint.identity import IdentityCheck
from raccord.lint.index import StoreIndex
from raccord.lint.models import ContractView, Verdict
from raccord.lint.verdict import VerdictEngine
from raccord.orchestrate.ports import RenderResult
from raccord.world.store import WorldStore
from tests.lint.fakes import FakeFaceDetector, FakeFaceEmbedder
from tests.lint.fixtures import FixtureVideo


class FixtureVerifier:
    """One code path, two doors: verify(bytes) delegates to verify_frames."""

    def __init__(self, store: WorldStore) -> None:
        self._store = store
        self.frames_calls = 0

    def verify(self, video_bytes: bytes, contract: ContractView) -> Verdict:
        """The pipeline door: decode fixture bytes, fall through to frames."""
        return self.verify_frames(FixtureVideo.from_bytes(video_bytes).render(), contract)

    def verify_frames(self, frames: Sequence[NDArray[np.uint8]], contract: ContractView) -> Verdict:
        """The node door: the same checks and fusion the pipeline runs."""
        self.frames_calls += 1
        index = StoreIndex(self._store)
        identity = IdentityCheck(
            FakeFaceDetector(), FakeFaceEmbedder(), evidence_store=self._store.blobs
        )
        color = ColorLightingCheck(evidence_store=self._store.blobs)
        results = [
            *identity.run(list(frames), contract, index),
            *color.run(list(frames), contract, index),
        ]
        return VerdictEngine().fuse(results, contract)


class FixtureRenderBackend:
    """Render backend that returns fixed fixture-video bytes."""

    def __init__(self, video: FixtureVideo) -> None:
        self._video = video

    def capabilities(self) -> CapabilityProfile:
        return load_family_defaults("fake").capabilities

    def render(self, bundle: ConditioningBundle) -> RenderResult:
        del bundle
        return RenderResult(
            video_bytes=self._video.video_bytes,
            gpu_seconds=1.0,
            backend_graph_hash="fixture-graph",
            template_id="fixture",
            template_version=1,
        )
