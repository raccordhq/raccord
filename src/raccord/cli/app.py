"""The raccord CLI (typer): plan, render, verify, report, reproduce.

Prompts never appear here (I6) — users manipulate structured world data and
shot intents; conditioning is compiled. Every command takes ``--project``
(default: the current directory).
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from fnmatch import fnmatch
from pathlib import Path
from typing import cast, get_args

import typer
from pydantic import TypeAdapter, ValidationError

from raccord.cli.backends import BackendWiring, wire_backend
from raccord.cli.config import (
    BudgetsConfig,
    DeviceProfileConfig,
    ProjectConfig,
    config_path,
    load_config,
    write_config,
)
from raccord.compile.bundle import bundle_hash, compile_bundle
from raccord.compile.calibration import project_thresholds
from raccord.compile.contract import build_contract
from raccord.compile.defaults import load_family_defaults
from raccord.compile.models import ConditioningBundle, Hardening
from raccord.core.errors import RaccordError
from raccord.core.hashing import sha256_file
from raccord.core.ids import new_ulid
from raccord.core.storypos import StoryPos
from raccord.export import DEFAULT_RATE, export_takes
from raccord.lint.synthetic import synthetic_embedders
from raccord.orchestrate.ladder import RepairPolicy
from raccord.orchestrate.queue import JobQueue
from raccord.orchestrate.scheduler import Budgets, DeviceProfile, Orchestrator
from raccord.report.build import build_report
from raccord.world.descriptors import Descriptor
from raccord.world.events import ReferenceRole, RuleAdded, RuleRetired, StateSwitchedAt
from raccord.world.rules import (
    RULE_KINDS,
    AxisOfAction,
    EstablishedByFirstPass,
    LightingContinuity,
    LineBetween,
    PropCustody,
    Rule,
    StyleLock,
    parse_rule,
)
from raccord.world.shots import Framing
from raccord.world.store import RuleRow, TakeRecord, VerdictRecord, WorldStore
from raccord.world.view import WorldVersion

app = typer.Typer(no_args_is_help=True, help="Raccord: local-first continuity engine.")
entity_app = typer.Typer(no_args_is_help=True, help="Manage entities.")
state_app = typer.Typer(no_args_is_help=True, help="Manage entity states.")
ref_app = typer.Typer(no_args_is_help=True, help="Manage reference packs.")
event_app = typer.Typer(no_args_is_help=True, help="Record story-time world events.")
shot_app = typer.Typer(no_args_is_help=True, help="Manage shots.")
take_app = typer.Typer(no_args_is_help=True, help="Accept or override takes.")
rule_app = typer.Typer(no_args_is_help=True, help="Manage continuity rules (M6).")
model_app = typer.Typer(no_args_is_help=True, help="Pin and verify model weights (M8).")
entity_app.add_typer(state_app, name="state")
entity_app.add_typer(ref_app, name="ref")
app.add_typer(entity_app, name="entity")
app.add_typer(event_app, name="event")
app.add_typer(shot_app, name="shot")
app.add_typer(take_app, name="take")
app.add_typer(rule_app, name="rule")
app.add_typer(model_app, name="model")

_DESCRIPTOR = TypeAdapter[Descriptor](Descriptor)

_PROJECT_OPTION = typer.Option(Path("."), "--project", "-p", help="Project directory.")

_EXPORT_DIR_OPTION = typer.Option(..., "--dir", "-d", help="Output directory.")


@contextmanager
def _guard() -> Iterator[None]:
    try:
        yield
    except (RaccordError, ValidationError) as exc:
        typer.secho(f"error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def init(directory: Path) -> None:
    """Initialize a raccord project (world store + config)."""
    with _guard():
        if config_path(directory).exists():
            raise RaccordError(f"{directory} is already a raccord project")
        directory.mkdir(parents=True, exist_ok=True)
        with WorldStore(directory):
            pass  # creates .raccord/world.db at the latest schema
        config = ProjectConfig(project_id=new_ulid())
        write_config(directory, config)
    typer.echo(f"initialized raccord project {config.project_id} at {directory}")


@entity_app.command("add")
def entity_add(
    name: str,
    kind: str = typer.Option(..., help="character | prop | location | style"),
    descriptor: str = typer.Option(..., help="Descriptor JSON for the kind."),
    project: Path = _PROJECT_OPTION,
) -> None:
    """Create an entity from a typed descriptor."""
    with _guard():
        payload = json.loads(descriptor)
        if not isinstance(payload, dict):
            raise RaccordError("descriptor must be a JSON object")
        payload.setdefault("kind", kind)
        if payload["kind"] != kind:
            raise RaccordError(f"--kind {kind!r} contradicts descriptor kind {payload['kind']!r}")
        parsed = _DESCRIPTOR.validate_python(payload)
        with WorldStore(project) as store:
            entity_id = store.create_entity(name, parsed)
    typer.echo(entity_id)


@state_app.command("add")
def state_add(entity: str, name: str, project: Path = _PROJECT_OPTION) -> None:
    """Add a state to an entity's state machine."""
    with _guard(), WorldStore(project) as store:
        state_id = store.add_state(store.entity_id(entity), name)
    typer.echo(state_id)


@ref_app.command("add")
def ref_add(
    entity: str,
    state: str,
    image: Path,
    role: str = typer.Option("front", help="front | three_quarter | profile | full_body | detail"),
    note: str = typer.Option("", help="Curator note."),
    project: Path = _PROJECT_OPTION,
) -> None:
    """Add a reference image to a state's pack (content-addressed)."""
    with _guard():
        if role not in get_args(ReferenceRole):
            raise RaccordError(f"unknown role {role!r}; expected one of {get_args(ReferenceRole)}")
        with WorldStore(project) as store:
            entity_id = store.entity_id(entity)
            state_id = store.state_id(entity_id, state)
            ref = store.add_reference(
                entity_id, state_id, image.read_bytes(), cast(ReferenceRole, role), note
            )
    typer.echo(ref.sha256)


@event_app.command("add")
def event_add(story_pos: str, entity: str, state: str, project: Path = _PROJECT_OPTION) -> None:
    """Switch an entity's state at a story position (two clocks, I4)."""
    with _guard(), WorldStore(project) as store:
        entity_id = store.entity_id(entity)
        store.switch_state_at(story_pos, entity_id, store.state_id(entity_id, state))
    typer.echo(f"{entity} -> {state} at {story_pos}")


@shot_app.command("add")
def shot_add(
    story_pos: str,
    entities: str = typer.Option(..., help="Comma-separated entity names."),
    framing: str = typer.Option("medium", help="close | medium | wide"),
    parent: str | None = typer.Option(None, help="Parent shot id (chaining)."),
    project: Path = _PROJECT_OPTION,
) -> None:
    """Add a shot (intent only, never prompt text — I6)."""
    with _guard():
        if framing not in get_args(Framing):
            raise RaccordError(f"unknown framing {framing!r}; expected {get_args(Framing)}")
        with WorldStore(project) as store:
            ids = [store.entity_id(name.strip()) for name in entities.split(",") if name.strip()]
            shot_id = store.add_shot(story_pos, ids, cast(Framing, framing), parent_shot=parent)
    typer.echo(shot_id)


@app.command()
def plan(
    pattern: str = typer.Argument("*"),
    explain: bool = typer.Option(
        False, "--explain", help="Per-obligation provenance: which rule, which threshold."
    ),
    project: Path = _PROJECT_OPTION,
) -> None:
    """Print the continuity contracts of matching shots (before rendering)."""
    with _guard(), WorldStore(project) as store:
        config = load_config(project)
        defaults = load_family_defaults(_family_for(config.default_backend))
        thresholds = project_thresholds(defaults.thresholds, store)
        shots = [s for s in store.list_shots() if fnmatch(str(s.story_pos), pattern)]
        if not shots:
            typer.echo(f"no shots match {pattern!r}")
            return
        world = store.world()
        for shot in shots:
            contract = build_contract(
                shot, world.at(shot.story_pos), defaults, thresholds=thresholds
            )
            typer.echo(contract.render_text())
            if explain:
                typer.echo("  provenance:")
                for ob in contract.obligations:
                    source = (
                        f"{ob.provenance.rule_type} {ob.provenance.rule_id}"
                        if ob.provenance is not None
                        else "entity data"
                    )
                    base = thresholds.get(ob.check_id)
                    note = ""
                    if base is not None and ob.threshold != base:
                        note = f" (threshold {ob.threshold:.2f}; calibrated base {base:.2f})"
                    typer.echo(
                        f"    [{ob.check_id}] {ob.subject_kind} {ob.subject_id} <- {source}{note}"
                    )
            typer.echo("")


@rule_app.command("add")
def rule_add(
    kind: str = typer.Argument(..., help="axis-of-action | prop-custody | lighting | style-lock"),
    scene: int | None = typer.Option(None, help="Scene number (axis, lighting, style-lock)."),
    between: str | None = typer.Option(
        None, help="Axis anchor: comma-separated pair 'A,B' (A screen-left facing right)."
    ),
    established: bool = typer.Option(
        False, "--established", help="Axis anchor: established by the first passing take."
    ),
    prop: str | None = typer.Option(None, help="Custody: the prop entity name."),
    holder: str | None = typer.Option(None, help="Custody: the holder entity name."),
    span_from: str | None = typer.Option(None, "--from", help="Custody span start (e.g. 4.1)."),
    span_to: str | None = typer.Option(None, "--to", help="Custody span end (e.g. 4.5)."),
    profile: str = typer.Option("normal", help="Lighting tolerance: strict | normal | loose."),
    style: str | None = typer.Option(None, help="Style lock: the style entity name."),
    scope: str = typer.Option("project", help="Style lock scope: project | scene."),
    project: Path = _PROJECT_OPTION,
) -> None:
    """Add a typed continuity rule; prints its content-hashed id."""
    with _guard(), WorldStore(project) as store:
        rule = _build_rule(
            store,
            kind,
            scene=scene,
            between=between,
            established=established,
            prop=prop,
            holder=holder,
            span_from=span_from,
            span_to=span_to,
            profile=profile,
            style=style,
            scope=scope,
        )
        rule_id = store.add_typed_rule(rule)
    typer.echo(rule_id)


@rule_app.command("list")
def rule_list(project: Path = _PROJECT_OPTION) -> None:
    """List every rule with its status (active / retired [at position])."""
    with _guard(), WorldStore(project) as store:
        rows = store.list_rules()
        if not rows:
            typer.echo("no rules")
            return
        names = _entity_names(store)
        for row in rows:
            if row.retired_at is not None:
                status = f"retired at {row.retired_at}"
            elif row.retired:
                status = "retired"
            else:
                status = "active"
            typer.echo(f"{row.rule_id}  {_describe_rule(row, names)}  [{status}]")


@rule_app.command("retire")
def rule_retire(
    rule_id: str,
    at: str | None = typer.Option(
        None, "--at", help="Story position P: shots before P keep the rule (I4)."
    ),
    project: Path = _PROJECT_OPTION,
) -> None:
    """Retire a rule, everywhere or from a story position on."""
    with _guard(), WorldStore(project) as store:
        store.retire_rule(rule_id, story_pos=at)
    typer.echo(f"retired {rule_id}" + (f" at {at}" if at else ""))


@app.command()
def timeline(
    scene: int | None = typer.Argument(None, help="Only this scene's entries."),
    project: Path = _PROJECT_OPTION,
) -> None:
    """The continuity timeline: state switches, rule spans, retirements."""
    with _guard(), WorldStore(project) as store:
        entries = _timeline_entries(store)
        if scene is not None:
            entries = [entry for entry in entries if entry[0].scene == scene]
        if not entries:
            typer.echo("no timeline entries")
            return
        for pos, _order, text in sorted(entries, key=lambda entry: (entry[0], entry[1])):
            typer.echo(f"{pos!s:<8} {text}")


def _entity_names(store: WorldStore) -> dict[str, str]:
    return {e.entity_id: e.name for e in store.world().at("0.0").entities}


def _build_rule(
    store: WorldStore,
    kind: str,
    *,
    scene: int | None,
    between: str | None,
    established: bool,
    prop: str | None,
    holder: str | None,
    span_from: str | None,
    span_to: str | None,
    profile: str,
    style: str | None,
    scope: str,
) -> Rule:
    normalized = kind.replace("-", "_")
    if normalized == "axis_of_action":
        if scene is None:
            raise RaccordError("axis-of-action needs --scene")
        if between is not None:
            names = [name.strip() for name in between.split(",") if name.strip()]
            if len(names) != 2:
                raise RaccordError("--between takes exactly two entity names: 'A,B'")
            anchor: LineBetween | EstablishedByFirstPass = LineBetween(
                entity_a=store.entity_id(names[0]), entity_b=store.entity_id(names[1])
            )
        elif established:
            anchor = EstablishedByFirstPass()
        else:
            raise RaccordError("axis-of-action needs --between 'A,B' or --established")
        return AxisOfAction(scene=scene, anchor=anchor)
    if normalized == "prop_custody":
        if prop is None or holder is None or span_from is None or span_to is None:
            raise RaccordError("prop-custody needs --prop, --holder, --from, and --to")
        return PropCustody(
            prop_entity=store.entity_id(prop),
            holder_entity=store.entity_id(holder),
            span=(StoryPos.parse(span_from), StoryPos.parse(span_to)),
        )
    if normalized in ("lighting", "lighting_continuity"):
        if scene is None:
            raise RaccordError("lighting needs --scene")
        return LightingContinuity.model_validate({"scene": scene, "tolerance_profile": profile})
    if normalized == "style_lock":
        if style is None:
            raise RaccordError("style-lock needs --style")
        return StyleLock.model_validate(
            {"style_entity": store.entity_id(style), "scope": scope, "scene": scene}
        )
    raise RaccordError(
        f"unknown rule type {kind!r}; expected axis-of-action | prop-custody | "
        "lighting | style-lock"
    )


def _describe_rule(row: RuleRow, names: dict[str, str]) -> str:
    if row.kind not in RULE_KINDS:
        return f"{row.kind} {json.dumps(row.params, sort_keys=True)}"
    rule = parse_rule(row.kind, row.params)
    if isinstance(rule, PropCustody):
        prop = names.get(rule.prop_entity, rule.prop_entity)
        holder = names.get(rule.holder_entity, rule.holder_entity)
        return f"PropCustody: {prop} with {holder} {rule.span[0]}–{rule.span[1]}"
    if isinstance(rule, AxisOfAction):
        if isinstance(rule.anchor, LineBetween):
            pair = (
                f"{names.get(rule.anchor.entity_a, rule.anchor.entity_a)}"
                f"-{names.get(rule.anchor.entity_b, rule.anchor.entity_b)}"
            )
            anchor = f"line {pair}"
        else:
            anchor = "established by first pass"
        return f"AxisOfAction: scene {rule.scene}, {anchor}"
    if isinstance(rule, LightingContinuity):
        return f"LightingContinuity: scene {rule.scene}, {rule.tolerance_profile}"
    style_name = names.get(rule.style_entity, rule.style_entity)
    where = "project-wide" if rule.scope == "project" else f"scene {rule.scene}"
    return f"StyleLock: {style_name}, {where}"


def _timeline_entries(store: WorldStore) -> list[tuple[StoryPos, int, str]]:
    names = _entity_names(store)
    snapshot = store.world().at("0.0")
    state_names = {s.state_id: s.name for e in snapshot.entities for s in e.states}
    entries: list[tuple[StoryPos, int, str]] = []
    for order, event in enumerate(store.events()):
        if isinstance(event, StateSwitchedAt):
            entity = names.get(event.entity_id, event.entity_id)
            state = state_names.get(event.state_id, event.state_id)
            entries.append((event.story_pos, order, f"{entity} -> {state} (state switch)"))
        elif isinstance(event, RuleAdded) and event.kind in RULE_KINDS:
            rule = parse_rule(event.kind, dict(event.params))
            if isinstance(rule, PropCustody):
                prop = names.get(rule.prop_entity, rule.prop_entity)
                holder = names.get(rule.holder_entity, rule.holder_entity)
                text = (
                    f"{rule.span[0]}–{rule.span[1]}  PropCustody {event.rule_id}: "
                    f"{prop} with {holder}"
                )
                entries.append((rule.span[0], order, text))
            elif isinstance(rule, AxisOfAction):
                if isinstance(rule.anchor, LineBetween):
                    pair = (
                        f"{names.get(rule.anchor.entity_a, rule.anchor.entity_a)}"
                        f"-{names.get(rule.anchor.entity_b, rule.anchor.entity_b)}"
                    )
                    anchor = f"line {pair}"
                else:
                    anchor = "established by first pass"
                entries.append(
                    (StoryPos(rule.scene, 0), order, f"AxisOfAction {event.rule_id}: {anchor}")
                )
            elif isinstance(rule, LightingContinuity):
                entries.append(
                    (
                        StoryPos(rule.scene, 0),
                        order,
                        f"LightingContinuity {event.rule_id}: {rule.tolerance_profile}",
                    )
                )
            elif isinstance(rule, StyleLock):
                pos = StoryPos(rule.scene, 0) if rule.scene is not None else StoryPos(0, 0)
                style_name = names.get(rule.style_entity, rule.style_entity)
                where = "project-wide" if rule.scope == "project" else f"scene {rule.scene}"
                entries.append((pos, order, f"StyleLock {event.rule_id}: {style_name}, {where}"))
        elif isinstance(event, RuleRetired):
            pos = event.story_pos if event.story_pos is not None else StoryPos(0, 0)
            suffix = "" if event.story_pos is not None else " (everywhere)"
            entries.append((pos, order, f"rule {event.rule_id} retired{suffix}"))
    return entries


MODEL_ROLES = ("checkpoint", "lora", "vae", "text_encoder")

_WEIGHT_SUFFIXES = frozenset({".safetensors", ".ckpt", ".pt", ".pth", ".gguf", ".onnx", ".bin"})

# ComfyUI-style weights layout: the subdirectory names a file's role
_ROLE_BY_DIR = {
    "checkpoints": "checkpoint",
    "diffusion_models": "checkpoint",
    "unet": "checkpoint",
    "loras": "lora",
    "vae": "vae",
    "text_encoders": "text_encoder",
    "clip": "text_encoder",
}


def _infer_role(root: Path, file: Path) -> str:
    for parent in file.parents:
        if parent == root:
            break
        mapped = _ROLE_BY_DIR.get(parent.name.lower())
        if mapped is not None:
            return mapped
    raise RaccordError(
        f"cannot infer a role for {file.name} from its directory layout; use "
        "ComfyUI-style subdirectories (checkpoints/, loras/, vae/, text_encoders/) "
        "or pass --role explicitly"
    )


@model_app.command("scan")
def model_scan(
    directory: Path,
    family: str = typer.Option(..., help="Model family to pin under (e.g. wan2.x)."),
    role: str | None = typer.Option(
        None, help="checkpoint | lora | vae | text_encoder (default: infer from subdirectory)."
    ),
    project: Path = _PROJECT_OPTION,
) -> None:
    """Pin every weight file under DIRECTORY by content hash (I2).

    Already-pinned files are reported unchanged; a pinned file whose bytes
    changed is flagged as drift and NEVER silently re-pinned.
    """
    with _guard():
        if role is not None and role not in MODEL_ROLES:
            raise RaccordError(f"unknown role {role!r}; expected one of {list(MODEL_ROLES)}")
        if not directory.is_dir():
            raise RaccordError(f"{directory} is not a directory")
        files = sorted(
            path
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() in _WEIGHT_SUFFIXES
        )
        if not files:
            typer.echo(f"no weight files found under {directory}")
            return
        pinned = unchanged = 0
        drifted: list[str] = []
        with WorldStore(project) as store:
            existing = {
                (row.role, row.name): row
                for row in store.registry_rows(family)
                if row.entity_id is None
            }
            for file in files:
                file_role = role if role is not None else _infer_role(directory, file)
                digest = sha256_file(file)
                current = existing.get((file_role, file.name))
                if current is None:
                    store.register_model(
                        family, file_role, file.name, digest, source_path=str(file.resolve())
                    )
                    pinned += 1
                    typer.echo(f"pinned     {file_role:<13} {file.name}  {digest[:12]}")
                elif current.content_hash == digest:
                    unchanged += 1
                    typer.echo(f"unchanged  {file_role:<13} {file.name}")
                else:
                    drifted.append(file.name)
                    typer.echo(
                        f"drift      {file_role:<13} {file.name}: registry pins "
                        f"{current.content_hash[:12]}, file now hashes {digest[:12]}"
                    )
        typer.echo(f"pinned {pinned}, unchanged {unchanged}, drift {len(drifted)}")
        if drifted:
            raise RaccordError(
                f"{len(drifted)} weight file(s) drifted from their pinned hashes; a pin is "
                "never silently replaced (I2) — restore the files or investigate tampering"
            )


@model_app.command("list")
def model_list(project: Path = _PROJECT_OPTION) -> None:
    """List every pinned model: family, role, name, hash, source path."""
    with _guard(), WorldStore(project) as store:
        rows = store.all_registry_rows()
        if not rows:
            typer.echo("no models registered")
            return
        for row in rows:
            source = row.source_path if row.source_path is not None else "-"
            typer.echo(
                f"{row.family:<10} {row.role:<13} {row.name:<36} {row.content_hash[:12]}  {source}"
            )


@model_app.command("verify")
def model_verify(project: Path = _PROJECT_OPTION) -> None:
    """Re-hash every pinned weight file and flag drift (I2)."""
    with _guard(), WorldStore(project) as store:
        rows = store.all_registry_rows()
        if not rows:
            typer.echo("no models registered")
            return
        drift: list[str] = []
        missing: list[str] = []
        for row in rows:
            label = f"{row.family}/{row.role}/{row.name}"
            if row.source_path is None:
                typer.echo(f"unverifiable  {label} (registered without a source path)")
                continue
            path = Path(row.source_path)
            if not path.is_file():
                missing.append(label)
                typer.echo(f"missing       {label}: {row.source_path}")
                continue
            digest = sha256_file(path)
            if digest == row.content_hash:
                typer.echo(f"ok            {label}")
            else:
                drift.append(label)
                typer.echo(
                    f"drift         {label}: pinned {row.content_hash[:12]}, file now {digest[:12]}"
                )
        if drift or missing:
            raise RaccordError(f"model verify failed: {len(drift)} drifted, {len(missing)} missing")


@app.command()
def render(
    pattern: str = typer.Argument("*"),
    backend: str = typer.Option("fake", help="fake | comfyui"),
    project: Path = _PROJECT_OPTION,
) -> None:
    """Render matching shots and verify every take (batch, ladder, budgets)."""
    with _guard(), WorldStore(project) as store, JobQueue(project) as queue:
        config = load_config(project)
        wiring = wire_backend(backend, store)
        refreshed = _refresh_embeddings(store)
        if refreshed:
            typer.echo(f"computed embeddings for {refreshed} state(s)")
        shots = [s for s in store.list_shots() if fnmatch(str(s.story_pos), pattern)]
        if not shots:
            typer.echo(f"no shots match {pattern!r}")
            return
        orchestrator = _orchestrator(store, queue, wiring, config)
        orchestrator.plan_shots([s.shot_id for s in shots])
        batch = orchestrator.run_batch()
        typer.echo(
            f"rendered {batch.generated}, verified {batch.verified}, "
            f"ladder retries {batch.ladder_retries}, needs_human {len(batch.needs_human)}"
        )
        for shot in shots:
            takes = store.takes_for_shot(shot.shot_id)
            verdicts = store.verdicts_for_take(takes[-1].take_id) if takes else ()
            classification = verdicts[-1].classification if verdicts else "unrendered"
            typer.echo(f"  {shot.story_pos}: {classification}")


@app.command()
def report(project: Path = _PROJECT_OPTION) -> None:
    """Write the HTML continuity dashboard to <project>/report/."""
    with _guard(), WorldStore(project) as store:
        index = build_report(store, Path(project) / "report")
    typer.echo(str(index))


@app.command()
def export(
    pattern: str = typer.Argument("*"),
    fmt: str = typer.Option("otio", "--format", "-f", help="otio | edl | fcpxml"),
    out: Path = _EXPORT_DIR_OPTION,
    fps: float = typer.Option(
        DEFAULT_RATE, help="Timeline frame rate (EDL requires an SMPTE rate)."
    ),
    project: Path = _PROJECT_OPTION,
) -> None:
    """Export accepted takes (story order) as media files + an NLE timeline.

    Shots without an accepted take become labeled gaps in the timeline and
    are listed in the export report (M8).
    """
    with _guard(), WorldStore(project) as store:
        result = export_takes(store, pattern, fmt, out, rate=fps)
        typer.echo(f"exported {len(result.clips)} clip(s) to {result.timeline_path}")
        for clip in result.clips:
            typer.echo(f"  {clip.story_pos}: media/{clip.media_name}.mp4 [{clip.classification}]")
        if result.gaps:
            typer.echo(f"gaps ({len(result.gaps)} shot(s) without an accepted take):")
            for gap in result.gaps:
                typer.echo(f"  {gap.story_pos}: {gap.reason}")


@app.command()
def rerender(
    take_id: str,
    backend: str = typer.Option("fake", help="fake | comfyui"),
    project: Path = _PROJECT_OPTION,
) -> None:
    """Reproduce a take from its manifest; asserts bundle-hash equality (I2)."""
    with _guard(), WorldStore(project) as store:
        config = load_config(project)
        wiring = wire_backend(backend, store)
        take = store.take(take_id)
        shot = store.shot(take.shot_id)
        bundle = _recompile(store, take, wiring, config)
        recomputed = bundle_hash(bundle)
        if recomputed != take.manifest.get("bundle_hash"):
            raise RaccordError(
                f"recompiled bundle hash {recomputed} does not match the manifest's "
                f"{take.manifest.get('bundle_hash')}; refusing to submit (I2)"
            )
        result = wiring.backend.render(bundle)
        manifest = dict(take.manifest)
        manifest["rerender_of"] = take_id
        new_take = store.record_take(shot.shot_id, manifest, result.video_bytes)
    typer.echo(f"bundle hash verified ({recomputed})")
    typer.echo(new_take)


@take_app.command("accept")
def take_accept(
    take_id: str,
    reason: str = typer.Option("", help="Optional note."),
    project: Path = _PROJECT_OPTION,
) -> None:
    """Record explicit human acceptance of a take (calibration data, M5)."""
    with _guard(), WorldStore(project) as store:
        verdict = _latest_verdict(store, take_id)
        store.record_verdict_feedback(verdict.verdict_id, "accept", reason)
    typer.echo(f"accepted take {take_id} (verdict was {verdict.classification})")


@take_app.command("override")
def take_override(
    take_id: str,
    reason: str = typer.Option(..., help="Why the verdict is being overridden."),
    project: Path = _PROJECT_OPTION,
) -> None:
    """Accept a take DESPITE its verdict (the L5 override-to-accept path)."""
    with _guard(), WorldStore(project) as store:
        verdict = _latest_verdict(store, take_id)
        store.record_verdict_feedback(verdict.verdict_id, "accept", f"override: {reason}")
    typer.echo(f"overrode {verdict.classification} verdict on take {take_id}")


def _latest_verdict(store: WorldStore, take_id: str) -> VerdictRecord:
    verdicts = store.verdicts_for_take(take_id)
    if not verdicts:
        raise RaccordError(f"take {take_id!r} has no verdict yet; run 'raccord render' first")
    return verdicts[-1]


def _family_for(backend: str) -> str:
    return "fake" if backend == "fake" else backend


def _orchestrator(
    store: WorldStore, queue: JobQueue, wiring: BackendWiring, config: ProjectConfig
) -> Orchestrator:
    device: DeviceProfileConfig = config.device_profile
    budgets: BudgetsConfig = config.budgets
    return Orchestrator(
        store,
        queue,
        wiring.backend,
        wiring.verifier,
        project_id=config.project_id,
        family=wiring.family,
        device=DeviceProfile(vram_gb=device.vram_gb, phase_batch_size=device.phase_batch_size),
        budgets=Budgets(max_attempts=budgets.max_attempts, max_gpu_minutes=budgets.max_gpu_minutes),
        frame_extractor=wiring.frame_extractor,
        frame_scorer_factory=wiring.frame_scorer_factory,
        repairers=wiring.repairers,
        repair_policy=RepairPolicy(
            repair_first=config.repair.repair_first,
            max_repair_fraction=config.repair.max_repair_fraction,
        ),
    )


def _refresh_embeddings(store: WorldStore) -> int:
    """Compute missing/stale embeddings with the synthetic stack (fake path)."""
    snapshot = store.world().at("0.0")
    refreshed = 0
    for entity in snapshot.entities:
        for state in entity.states:
            if not state.references:
                continue
            rows = store.embeddings_for_state(state.state_id)
            if len(rows) < 3 or any(row.stale for row in rows.values()):
                store.compute_embeddings(state.state_id, synthetic_embedders())
                refreshed += 1
    return refreshed


def _recompile(
    store: WorldStore, take: TakeRecord, wiring: BackendWiring, config: ProjectConfig
) -> ConditioningBundle:
    manifest = take.manifest
    shot = store.shot(take.shot_id)
    stored_version = manifest.get("world_version")
    if not isinstance(stored_version, dict):
        raise RaccordError(f"take {take.take_id!r} has no world_version in its manifest")
    event_count = stored_version.get("event_count")
    log_hash = stored_version.get("log_hash")
    if not isinstance(event_count, int) or not isinstance(log_hash, str):
        raise RaccordError("malformed world_version in manifest")
    snapshot = store.world().at(shot.story_pos, WorldVersion(event_count, log_hash))
    family = manifest.get("family")
    if not isinstance(family, str):
        family = wiring.family
    attempt = manifest.get("attempt")
    if not isinstance(attempt, int):
        raise RaccordError(f"take {take.take_id!r} has no attempt in its manifest")
    raw_hardening = manifest.get("hardening")
    hardening = Hardening.model_validate(raw_hardening) if raw_hardening is not None else None
    raw_rank = manifest.get("chain_rank", 0)
    chain_rank = raw_rank if isinstance(raw_rank, int) else 0
    parent_take = None
    parent_video = None
    chain_source = manifest.get("chain_source_take")
    if isinstance(chain_source, str):
        parent_take = store.take(chain_source)
        parent_video = store.blobs.get(parent_take.output_blob)
    project_id = manifest.get("project_id")
    if not isinstance(project_id, str):
        project_id = config.project_id
    return compile_bundle(
        project_id=project_id,
        shot=shot,
        world=snapshot,
        profile=wiring.backend.capabilities(),
        defaults=load_family_defaults(family),
        registry=store.registry_rows(family),
        attempt=attempt,
        blobs=store.blobs,
        parent_take=parent_take,
        parent_video=parent_video,
        frame_extractor=wiring.frame_extractor,
        frame_scorer=(
            wiring.frame_scorer_factory(parent_video) if parent_video is not None else None
        ),
        hardening=hardening,
        chain_rank=chain_rank,
    )


def main() -> None:
    """Console-script entry point."""
    app()
