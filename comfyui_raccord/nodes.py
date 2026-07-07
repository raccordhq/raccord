"""ComfyUI custom nodes: thin wrappers over :mod:`raccord.api`.

"Raccord-as-nodes is an on-ramp, Raccord-as-pipeline is the destination"
(blueprint interfaces): every node body is one facade call plus type
conversion — compile a shot's conditioning into your own sampler graph,
preview its contract, verify frames inside your own workflow, and
round-trip results back into the pipeline. Zero engine logic lives here
(asserted in tests/test_architecture.py: this package may import only
``raccord.api``).

No ComfyUI internals are imported anywhere — node registration is pure
convention (``NODE_CLASS_MAPPINGS`` in the package ``__init__``) — so the
package imports and unit-tests without ComfyUI or torch installed.
"""

import json
import math
from pathlib import Path

from comfyui_raccord import convert
from raccord import api

_CATEGORY = "raccord"

_InputSpec = dict[str, dict[str, tuple[object, ...]]]


class RaccordProject:
    """Open a raccord project by path → opaque project handle."""

    RETURN_TYPES = ("RACCORD_PROJECT",)
    RETURN_NAMES = ("project",)
    FUNCTION = "open"
    CATEGORY = _CATEGORY

    @classmethod
    def INPUT_TYPES(cls) -> _InputSpec:
        """ComfyUI input declaration."""
        return {"required": {"path": ("STRING", {"default": "."})}}

    def open(self, path: str) -> tuple[api.Project]:
        """Open the project (validates the directory and backend early)."""
        return (api.open_project(path),)


class RaccordCompileShot:
    """Compile a shot's conditioning — outputs wire into your sampler graph.

    Prompts are compiler output (I6): the positive/negative texts are for
    wiring and inspection, never for editing. ``attempt`` feeds the seed
    policy; the pipeline's first render is attempt 1. ``backend`` overrides
    the project's (per-family workflow routing arrives with the real
    ComfyUI HTTP backend — the tracked M2 gap).
    """

    RETURN_TYPES = ("STRING", "STRING", "IMAGE", "STRING", "INT", "IMAGE")
    RETURN_NAMES = ("positive", "negative", "references", "lora_specs", "seed", "chain_image")
    FUNCTION = "compile"
    CATEGORY = _CATEGORY

    @classmethod
    def INPUT_TYPES(cls) -> _InputSpec:
        """ComfyUI input declaration."""
        return {
            "required": {
                "project": ("RACCORD_PROJECT", {}),
                "shot_id": ("STRING", {"default": ""}),
            },
            "optional": {
                "backend": ("STRING", {"default": ""}),
                "attempt": ("INT", {"default": 0, "min": 0}),
            },
        }

    def compile(
        self, project: api.Project, shot_id: str, backend: str = "", attempt: int = 0
    ) -> tuple[str, str, object, str, int, object]:
        """Compile deterministically; identical inputs → identical outputs (I2)."""
        bundle, _ = api.compile_shot(project, shot_id, backend or None, attempt)
        positive = "\n".join((*bundle.identity_blocks, bundle.motion_block))
        reference_frames = [
            frame
            for ref in bundle.references
            if (frame := convert.image_bytes_to_frame(api.blob_bytes(project, ref.sha256)))
            is not None
        ]
        references = convert.frames_to_image_batch(reference_frames) if reference_frames else None
        lora_specs = json.dumps(
            [
                {
                    "name": pin.name,
                    "role": pin.role,
                    "content_hash": pin.content_hash,
                    "weight": pin.weight,
                }
                for pin in bundle.adapters
            ],
            sort_keys=True,
        )
        chain_image: object = None
        if bundle.chain_frame is not None:
            frame = convert.image_bytes_to_frame(
                api.blob_bytes(project, bundle.chain_frame.blob.sha256)
            )
            if frame is not None:
                chain_image = convert.frames_to_image_batch([frame])
        return positive, bundle.negative_block, references, lora_specs, bundle.seed, chain_image


class RaccordContract:
    """A shot's continuity contract, human-readable, BEFORE rendering."""

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("contract",)
    FUNCTION = "preview"
    CATEGORY = _CATEGORY

    @classmethod
    def INPUT_TYPES(cls) -> _InputSpec:
        """ComfyUI input declaration."""
        return {
            "required": {
                "project": ("RACCORD_PROJECT", {}),
                "shot_id": ("STRING", {"default": ""}),
            }
        }

    def preview(self, project: api.Project, shot_id: str) -> tuple[str]:
        """Render the compiled obligations as text."""
        return (api.shot_contract(project, shot_id).render_text(),)


class RaccordLint:
    """Verify IMAGE frames against a shot's contract, inside your workflow.

    ``score`` is the worst per-check score (the binding constraint); 0.0
    when no structured check produced a score. ``verifier`` is a test seam:
    ComfyUI never wires it, unit tests inject a fixture-driven
    FrameVerifier — the verdict itself always comes from raccord's own
    check suite and fusion (single code path).
    """

    RETURN_TYPES = ("STRING", "FLOAT", "STRING")
    RETURN_NAMES = ("classification", "score", "diagnosis")
    FUNCTION = "lint"
    CATEGORY = _CATEGORY

    @classmethod
    def INPUT_TYPES(cls) -> _InputSpec:
        """ComfyUI input declaration."""
        return {
            "required": {
                "project": ("RACCORD_PROJECT", {}),
                "shot_id": ("STRING", {"default": ""}),
                "frames": ("IMAGE", {}),
            }
        }

    def lint(
        self,
        project: api.Project,
        shot_id: str,
        frames: object,
        verifier: api.FrameVerifier | None = None,
    ) -> tuple[str, float, str]:
        """Judge the frames; returns (classification, worst score, diagnosis)."""
        verdict = api.lint_take(
            project,
            shot_id=shot_id,
            frames=convert.image_batch_to_frames(frames),
            verifier=verifier,
        )
        scores = [result.score for result in verdict.per_check if not math.isnan(result.score)]
        return verdict.classification, min(scores) if scores else 0.0, verdict.diagnosis


class RaccordPersistTake:
    """Round-trip an external render back into the pipeline as a take.

    Wire either a rendered video file path (preferred; any format) or IMAGE
    frames (encoded to MP4, which needs raccord's ``[ml]`` extra). The take
    is immutable and content-addressed (I3) and verifies, accepts, and
    exports like any pipeline take.
    """

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("take_id",)
    FUNCTION = "persist"
    CATEGORY = _CATEGORY
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> _InputSpec:
        """ComfyUI input declaration."""
        return {
            "required": {
                "project": ("RACCORD_PROJECT", {}),
                "shot_id": ("STRING", {"default": ""}),
            },
            "optional": {
                "video_path": ("STRING", {"default": ""}),
                "frames": ("IMAGE", {}),
                "source": ("STRING", {"default": "comfyui"}),
            },
        }

    def persist(
        self,
        project: api.Project,
        shot_id: str,
        video_path: str = "",
        frames: object = None,
        source: str = "comfyui",
    ) -> tuple[str]:
        """Record the clip as a new take; returns its id.

        Raises:
            RaccordError: When neither a video path nor frames are wired.
        """
        if video_path:
            video_bytes = Path(video_path).read_bytes()
        elif frames is not None:
            video_bytes = convert.frames_to_video_bytes(convert.image_batch_to_frames(frames))
        else:
            raise api.RaccordError("RaccordPersistTake needs a video_path or frames input")
        return (api.persist_take(project, shot_id, video_bytes, source=source),)
