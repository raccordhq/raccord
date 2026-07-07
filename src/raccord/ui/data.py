"""Read models for the daemon's JSON API and pages (M9).

Every function is a pure read over the store returning JSON-serializable
dicts; curves and spans come straight from stored verdicts (the API
contract: what the linter persisted is what the client charts).
"""

from pydantic import JsonValue

from raccord.compile.calibration import project_thresholds
from raccord.compile.contract import build_contract
from raccord.compile.defaults import load_family_defaults
from raccord.report.rows import drift_trends, latest_verdict, shot_rows
from raccord.report.worldtext import describe_rule, entity_names, timeline_entries
from raccord.world.store import VerdictRecord, WorldStore

_PASSING = frozenset({"pass", "pass_with_warnings"})


def project_summary(store: WorldStore, *, project_id: str, family: str) -> dict[str, JsonValue]:
    """The daemon's current project: identity, family, rollup counts."""
    shots = store.list_shots()
    takes = 0
    for shot in shots:
        takes += len(store.takes_for_shot(shot.shot_id))
    snapshot = store.world().at("0.0")
    return {
        "project_id": project_id,
        "family": family,
        "shots": len(shots),
        "takes": takes,
        "entities": len(snapshot.entities),
        "world_version": {
            "event_count": store.head_version().event_count,
            "log_hash": store.head_version().log_hash,
        },
    }


def shots_json(store: WorldStore, worst_first: bool = True) -> list[dict[str, JsonValue]]:
    """Dashboard rows: shots × latest verdict, worst-first by default."""
    return [
        {
            "shot_id": row.shot_id,
            "story_pos": row.story_pos,
            "classification": row.classification,
            "needs_human": row.needs_human,
            "attempts": row.attempts,
            "gpu_minutes": row.gpu_minutes,
            "diagnosis": row.diagnosis,
            "take_ids": [take.take_id for take in store.takes_for_shot(row.shot_id)],
        }
        for row in shot_rows(store, worst_first=worst_first)
    ]


def trends_json(store: WorldStore) -> list[dict[str, JsonValue]]:
    """Per-character identity drift across story order (dashboard trend)."""
    return [
        {
            "entity_id": trend.entity_id,
            "name": trend.name,
            "points": [{"story_pos": str(pos), "score": score} for pos, score in trend.points],
        }
        for trend in drift_trends(store)
    ]


def _verdict_json(store: WorldStore, record: VerdictRecord) -> dict[str, JsonValue]:
    return {
        "verdict_id": record.verdict_id,
        "classification": record.classification,
        "diagnosis": record.diagnosis,
        "scores": record.scores,
        "feedback": [
            {"action": item.action, "note": item.note, "wallclock": item.wallclock}
            for item in store.feedback_for_verdict(record.verdict_id)
        ],
    }


def take_json(store: WorldStore, take_id: str) -> dict[str, JsonValue]:
    """One take: manifest, output blob, and every verdict with its curves.

    Raises:
        NotFoundError: If the take does not exist.
    """
    take = store.take(take_id)
    shot = store.shot(take.shot_id)
    verdicts = store.verdicts_for_take(take_id)
    return {
        "take_id": take.take_id,
        "shot_id": take.shot_id,
        "story_pos": str(shot.story_pos),
        "output_blob": take.output_blob.sha256,
        "manifest": take.manifest,
        "verdicts": [_verdict_json(store, record) for record in verdicts],
        "latest_classification": verdicts[-1].classification if verdicts else None,
    }


def world_json(store: WorldStore) -> dict[str, JsonValue]:
    """The bible made data: entities, states, packs, rules, timeline."""
    snapshot = store.world().at("0.0")
    names = entity_names(store)
    entities: list[JsonValue] = [
        {
            "entity_id": entity.entity_id,
            "name": entity.name,
            "kind": entity.kind,
            "descriptor": entity.descriptor.model_dump(mode="json"),
            "states": [
                {
                    "state_id": state.state_id,
                    "name": state.name,
                    "references": [
                        {"blob_ref": ref.blob_ref, "role": ref.role, "note": ref.note}
                        for ref in state.references
                    ],
                }
                for state in entity.states
            ],
        }
        for entity in snapshot.entities
    ]
    rules: list[JsonValue] = []
    for row in store.list_rules():
        if row.retired_at is not None:
            status = f"retired at {row.retired_at}"
        elif row.retired:
            status = "retired"
        else:
            status = "active"
        rules.append(
            {
                "rule_id": row.rule_id,
                "kind": row.kind,
                "description": describe_rule(row, names),
                "status": status,
            }
        )
    timeline: list[JsonValue] = [
        {"story_pos": str(pos), "text": text}
        for pos, _order, text in sorted(timeline_entries(store), key=lambda e: (e[0], e[1]))
    ]
    return {"entities": entities, "rules": rules, "timeline": timeline}


def contract_json(store: WorldStore, shot_id: str, family: str) -> dict[str, JsonValue]:
    """A shot's continuity contract BEFORE rendering, provenance included.

    Compiled at the head world version with the project's calibrated
    thresholds — exactly what the next render would be judged against.

    Raises:
        NotFoundError: If the shot does not exist.
    """
    shot = store.shot(shot_id)
    defaults = load_family_defaults(family)
    thresholds = project_thresholds(defaults.thresholds, store)
    contract = build_contract(
        shot, store.world().at(shot.story_pos), defaults, thresholds=thresholds
    )
    obligations: list[JsonValue] = []
    for ob in contract.obligations:
        provenance: JsonValue = None
        if ob.provenance is not None:
            provenance = {"rule_id": ob.provenance.rule_id, "rule_type": ob.provenance.rule_type}
        obligations.append(
            {
                "check_id": ob.check_id,
                "subject_kind": ob.subject_kind,
                "subject_id": ob.subject_id,
                "params": ob.params,
                "threshold": ob.threshold,
                "semantic": ob.semantic,
                "provenance": provenance,
                "source": (
                    f"{ob.provenance.rule_type} {ob.provenance.rule_id}"
                    if ob.provenance is not None
                    else "entity data"
                ),
            }
        )
    return {
        "shot_id": shot.shot_id,
        "story_pos": str(shot.story_pos),
        "text": contract.render_text(),
        "obligations": obligations,
    }


def adjacent_passing_takes(store: WorldStore, take_id: str) -> list[dict[str, JsonValue]]:
    """Nearest passing sibling takes, for the take room's comparison pane.

    Walks story order outward from the take's shot: the closest preceding
    and following shot whose latest verdict currently passes contributes
    its latest take (video blob included).
    """
    take = store.take(take_id)
    shots = store.list_shots()
    index = next((i for i, shot in enumerate(shots) if shot.shot_id == take.shot_id), None)
    if index is None:
        return []
    picked: list[dict[str, JsonValue]] = []
    for direction in (-1, 1):
        position = index + direction
        while 0 <= position < len(shots):
            candidate = shots[position]
            takes = store.takes_for_shot(candidate.shot_id)
            verdict = latest_verdict(store, takes)
            if verdict is not None and verdict.classification in _PASSING:
                latest_take = next(t for t in reversed(takes) if t.take_id == verdict.take_id)
                picked.append(
                    {
                        "shot_id": candidate.shot_id,
                        "story_pos": str(candidate.story_pos),
                        "take_id": latest_take.take_id,
                        "output_blob": latest_take.output_blob.sha256,
                        "classification": verdict.classification,
                    }
                )
                break
            position += direction
    return picked


def canonical_references(store: WorldStore, take_id: str) -> list[dict[str, JsonValue]]:
    """Reference packs the take was judged against (take room canon pane).

    Resolves entity states at the take's shot story position (head world
    version — the canon as it stands NOW, which is what a human compares
    against).
    """
    take = store.take(take_id)
    shot = store.shot(take.shot_id)
    snapshot = store.world().at(shot.story_pos)
    blocks: list[dict[str, JsonValue]] = []
    for entity_id in shot.entities:
        entity = next((e for e in snapshot.entities if e.entity_id == entity_id), None)
        if entity is None:
            continue
        state = entity.active_state()
        blocks.append(
            {
                "label": f"{entity.name}@{state.name}",
                "references": [
                    {"blob_ref": ref.blob_ref, "role": ref.role} for ref in state.references
                ],
            }
        )
    return blocks
