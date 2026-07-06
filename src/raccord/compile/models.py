"""Value objects of the conditioning compiler (L2)."""

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, JsonValue

from raccord.core.ids import BlobRef
from raccord.core.storypos import StoryPos
from raccord.world.view import EntitySnapshot, StateSnapshot, WorldVersion


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class CapabilityProfile(_Frozen):
    """What a model family/backend accepts; consumed by compiler and adapters."""

    reference_budget: int
    supports_i2v: bool
    max_frames: int
    native_res: tuple[int, int]


class SamplerParams(_Frozen):
    """Sampler settings recorded in the bundle and the take manifest."""

    steps: int
    cfg: float
    sampler_name: str
    scheduler: str
    width: int
    height: int
    frames: int


class AdapterPin(_Frozen):
    """A model pinned by content hash and weight (I2 reproducibility)."""

    name: str
    role: str
    content_hash: str
    weight: float
    entity_id: str | None = None


class ChainFrame(_Frozen):
    """The chain frame chosen from the parent shot's take (pass 5)."""

    blob: BlobRef
    source_take_id: str
    frame_offset_from_end: int
    scored: bool


class ConditioningBundle(_Frozen):
    """Deterministic conditioning for one render attempt (I2, I6).

    Identical (world version, shot, backend family, attempt) inputs compile
    to a byte-identical bundle; the bundle hash anchors reproducibility.
    """

    model_family: str
    story_pos: StoryPos
    world_version: WorldVersion
    identity_blocks: tuple[str, ...]
    motion_block: str
    negative_block: str
    references: tuple[BlobRef, ...]
    adapters: tuple[AdapterPin, ...]
    chain_frame: ChainFrame | None
    seed: int
    sampler_params: SamplerParams


class FamilyDefaults(_Frozen):
    """Per-model-family defaults shipped as a data file (data/<family>.json).

    ``t2v_template`` / ``i2v_template`` name the family's ComfyUI workflow
    templates (M8); routing is data, never a family branch in code. ``None``
    means the family ships no such template — ``i2v_template: null`` marks
    an I2V-incapable family, and must agree with
    ``capabilities.supports_i2v``.
    """

    family: str
    template_version: int
    capabilities: CapabilityProfile
    sampler: SamplerParams
    negative_block: str
    thresholds: dict[str, float]
    t2v_template: str | None = None
    i2v_template: str | None = None


@dataclass(frozen=True, slots=True)
class ResolvedEntity:
    """An entity paired with its story-position-active state (pass 1, I4)."""

    entity: EntitySnapshot
    state: StateSnapshot


class Hardening(_Frozen):
    """Fault-directed conditioning hint (escalation ladder step 2, M4).

    Promotes ``attribute`` to the front of the subject's identity block and
    prefers ``detail``-role references for the subject's state. Unknown
    attribute names are a documented no-op — the ladder (orchestrate) owns
    the attribute vocabulary, the compiler just applies the hint.
    """

    entity_id: str
    state_id: str
    attribute: str


class RuleProvenance(_Frozen):
    """Which world rule an obligation (or threshold adjustment) came from (M6)."""

    rule_id: str
    rule_type: str


class Obligation(_Frozen):
    """One verifiable obligation in a continuity contract.

    ``provenance`` names the world rule the obligation was lowered from
    (M6); entity-derived obligations carry none. ``semantic`` (M7) marks a
    free-text obligation only the VLM judge can answer (its ``params``
    carry the ``condition`` text); structured checks never serve it.
    """

    check_id: str
    subject_kind: str  # "entity_state" | "scene" | "style"
    subject_id: str
    params: dict[str, JsonValue]
    threshold: float
    provenance: RuleProvenance | None = None
    semantic: bool = False


class ContinuityContract(_Frozen):
    """Per-shot compiled list of verifiable obligations; human-readable."""

    shot_id: str
    story_pos: StoryPos
    obligations: tuple[Obligation, ...]

    def render_text(self) -> str:
        """Readable rendering: one line per obligation, rule provenance shown."""
        lines = [f"Continuity contract — shot {self.shot_id} @ {self.story_pos}"]
        for ob in self.obligations:
            params = ", ".join(f"{key}={value}" for key, value in sorted(ob.params.items()))
            suffix = f" ({params})" if params else ""
            if ob.provenance is not None:
                suffix += f" — from {ob.provenance.rule_type} {ob.provenance.rule_id}"
            lines.append(
                f"  [{ob.check_id}] {ob.subject_kind} {ob.subject_id} "
                f"score >= {ob.threshold:.2f}{suffix}"
            )
        return "\n".join(lines)
