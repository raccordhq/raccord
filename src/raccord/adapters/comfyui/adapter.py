"""ComfyUI backend adapter: lower bundles into parameterized workflow graphs.

Graph templates are JSON files with ``$PLACEHOLDER`` string fields; lowering
means loading the template, injecting bundle values structurally (a
placeholder is replaced by a JSON value, never string-spliced), and hashing
the result. All HTTP lives behind the ComfyClient port (I5) — this module
never touches the network.
"""

import json
import time
from collections.abc import Callable, Mapping, Sequence
from importlib import resources

from pydantic import JsonValue

from raccord.adapters.ports import ComfyClient, Job, JobHandle, TakeDraft
from raccord.adapters.registry import PinnedModel, validate_pins
from raccord.compile.bundle import bundle_hash
from raccord.compile.defaults import load_family_defaults
from raccord.compile.models import CapabilityProfile, ConditioningBundle
from raccord.core.errors import MissingModelError, RaccordError, UnknownModelFamilyError
from raccord.core.hashing import content_hash

_TEMPLATE_CACHE: dict[str, dict[str, JsonValue]] = {}


class ComfyUIAdapter:
    """BackendAdapter for ComfyUI, parameterized by model family (M8).

    One adapter class serves every family; which workflow templates it
    lowers into is family data (``t2v_template`` / ``i2v_template`` in
    ``data/<family>.json``), never a branch on the family name.

    Args:
        client: The ComfyUI seam (real HTTP impl later; fakes in tests).
        family: Model family this instance speaks (default: Wan 2.x).
        pinned: The family's model-registry rows; ``lower`` refuses bundles
            referencing models absent from this set (I2). Defaults to
            nothing pinned, which refuses every bundle — callers must pass
            their registry.
        poll_interval_s: Delay between status polls while collecting.
        timeout_s: Wall-clock budget for one render (overnight-batch scale).
        sleep: Injectable sleep (tests pass a no-op).
        clock: Injectable monotonic clock (tests drive it manually).

    Raises:
        UnknownModelFamilyError: If the family has no defaults data file or
            ships no ComfyUI t2v workflow template.
    """

    def __init__(
        self,
        client: ComfyClient,
        *,
        family: str = "wan2.x",
        pinned: Sequence[PinnedModel] = (),
        poll_interval_s: float = 2.0,
        timeout_s: float = 6 * 3600.0,
        sleep: Callable[[float], None] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._client = client
        self._family = family
        self._pinned = tuple(pinned)
        self._defaults = load_family_defaults(family)
        if self._defaults.t2v_template is None:
            raise UnknownModelFamilyError(
                f"family {family!r} ships no ComfyUI t2v workflow template"
            )
        self._poll_interval_s = poll_interval_s
        self._timeout_s = timeout_s
        self._sleep = sleep if sleep is not None else time.sleep
        self._clock = clock if clock is not None else time.monotonic

    def capabilities(self) -> CapabilityProfile:
        """The family's capability profile from its defaults data file."""
        return self._defaults.capabilities

    def lower(self, bundle: ConditioningBundle) -> Job:
        """Deterministically lower a bundle to a ComfyUI workflow graph.

        I2V template when the bundle carries a chain frame, T2V otherwise.

        Raises:
            RaccordError: If the bundle targets a different model family,
                carries a chain frame for an I2V-incapable family, or the
                template contains a placeholder the bundle cannot fill.
            UnpinnedModelError: If the bundle references a model absent
                from the pinned registry rows (I2).
            ModelHashMismatchError: If the registry records a referenced
                model at a different content hash (I2).
        """
        if bundle.model_family != self._family:
            raise RaccordError(
                f"adapter speaks {self._family!r}, bundle is for {bundle.model_family!r}"
            )
        validate_pins(bundle, self._pinned)
        if bundle.chain_frame is not None:
            template_id = self._defaults.i2v_template
            if template_id is None:
                raise RaccordError(
                    f"family {self._family!r} does not support I2V, yet the bundle carries "
                    "a chain frame; the compiler should have refused this shot"
                )
        else:
            template_id = self._defaults.t2v_template
            assert template_id is not None  # constructor guarantees
        template = _load_template(template_id)
        meta = template["_meta"]
        assert isinstance(meta, dict)
        if meta.get("family") != self._family:
            raise RaccordError(
                f"template {template_id!r} declares family {meta.get('family')!r}, "
                f"adapter speaks {self._family!r}"
            )
        mapping = _placeholder_mapping(bundle)
        graph: dict[str, JsonValue] = {
            "_meta": meta,
            "nodes": _inject(template["nodes"], mapping),
        }
        return Job(
            graph=graph,
            graph_hash=content_hash(graph),
            bundle_hash=bundle_hash(bundle),
            template_id=str(meta["template_id"]),
            template_version=int(str(meta["version"])),
        )

    def submit(self, job: Job) -> JobHandle:
        """Queue the lowered graph on the ComfyUI server."""
        job_id = self._client.queue_prompt(job.graph)
        return JobHandle(
            job_id=job_id,
            graph_hash=job.graph_hash,
            template_id=job.template_id,
            template_version=job.template_version,
        )

    def collect(self, handle: JobHandle) -> TakeDraft:
        """Poll until the job finishes, then fetch the rendered output.

        Raises:
            RaccordError: If the backend reports failure, or the job does
                not finish within the adapter's wall-clock timeout.
        """
        started = self._clock()
        polls = 0
        while True:
            status = self._client.status(handle.job_id)
            if status == "done":
                break
            if status == "failed":
                raise RaccordError(f"backend job {handle.job_id!r} failed")
            polls += 1
            if self._clock() - started > self._timeout_s:
                raise RaccordError(
                    f"job {handle.job_id!r} did not finish within {self._timeout_s:.0f}s"
                )
            self._sleep(self._poll_interval_s)
        return TakeDraft(
            video_bytes=self._client.fetch_output(handle.job_id),
            runtime_stats={"polls": polls},
            backend_graph_hash=handle.graph_hash,
        )


def _load_template(template_id: str) -> dict[str, JsonValue]:
    if template_id not in _TEMPLATE_CACHE:
        text = (
            resources.files("raccord.adapters.comfyui") / "templates" / f"{template_id}.json"
        ).read_text(encoding="utf-8")
        loaded = json.loads(text)
        assert isinstance(loaded, dict)
        _TEMPLATE_CACHE[template_id] = loaded
    return _TEMPLATE_CACHE[template_id]


def _placeholder_mapping(bundle: ConditioningBundle) -> dict[str, JsonValue]:
    checkpoint = None
    for pin in bundle.adapters:
        if pin.role == "checkpoint":
            checkpoint = pin
            break
    if checkpoint is None:
        raise MissingModelError("bundle carries no pinned checkpoint")
    loras: list[JsonValue] = [
        # role rides along so the backend node can dispatch loras vs
        # textual-inversion embeddings — they load through different paths
        {"name": pin.name, "role": pin.role, "content_hash": pin.content_hash, "weight": pin.weight}
        for pin in bundle.adapters
        if pin.role in ("lora", "embedding")
    ]
    prompt_parts = list(bundle.identity_blocks)
    if bundle.motion_block:
        prompt_parts.append(bundle.motion_block)
    sampler = bundle.sampler_params
    mapping: dict[str, JsonValue] = {
        "$PROMPT": "\n".join(prompt_parts),
        "$NEGATIVE": bundle.negative_block,
        "$SEED": bundle.seed,
        "$STEPS": sampler.steps,
        "$CFG": sampler.cfg,
        "$SAMPLER": sampler.sampler_name,
        "$SCHEDULER": sampler.scheduler,
        "$WIDTH": sampler.width,
        "$HEIGHT": sampler.height,
        "$FRAMES": sampler.frames,
        "$MODEL_NAME": checkpoint.name,
        "$MODEL_HASH": checkpoint.content_hash,
        "$REFERENCES": [ref.sha256 for ref in bundle.references],
        "$LORAS": loras,
    }
    if bundle.chain_frame is not None:
        mapping["$CHAIN_IMAGE"] = bundle.chain_frame.blob.sha256
    return mapping


def _inject(node: JsonValue, mapping: Mapping[str, JsonValue]) -> JsonValue:
    """Replace ``$PLACEHOLDER`` string values structurally, depth-first.

    Raises:
        RaccordError: If the template names a placeholder the bundle cannot
            fill — silent partial injection would break reproducibility.
    """
    if isinstance(node, str) and node.startswith("$"):
        if node not in mapping:
            raise RaccordError(f"unbound template placeholder: {node}")
        return mapping[node]
    if isinstance(node, list):
        return [_inject(item, mapping) for item in node]
    if isinstance(node, dict):
        return {key: _inject(value, mapping) for key, value in node.items()}
    return node
