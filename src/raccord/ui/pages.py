"""Server-rendered pages (M9): buildless Jinja2 + vanilla JS + inline SVG.

Each function returns the rendered HTML for one screen; the FastAPI routes
in :mod:`raccord.ui.server` are one-liners over these. Charts are inline
SVG from :mod:`raccord.report.svg` — no node toolchain, no bundler.
"""

from importlib import resources

import jinja2
from pydantic import JsonValue

from raccord.report.rows import drift_trends
from raccord.report.svg import HeatmapRow, heatmap_strip, sparkline_svg
from raccord.ui import data
from raccord.world.store import WorldStore

_ENV = jinja2.Environment(
    loader=jinja2.FunctionLoader(
        lambda name: (resources.files("raccord.ui") / "templates" / name).read_text(
            encoding="utf-8"
        )
    ),
    autoescape=True,
    undefined=jinja2.StrictUndefined,
)


def dashboard(store: WorldStore, *, project_id: str) -> str:
    """Shots × latest verdict (worst-first), drift trends, cost columns."""
    trends = [
        {
            "name": trend.name,
            "sparkline": sparkline_svg(
                [score for _, score in trend.points], [], width=180, height=32
            ),
            "points": len(trend.points),
        }
        for trend in drift_trends(store)
    ]
    return _ENV.get_template("dashboard.html.j2").render(
        project_id=project_id,
        rows=data.shots_json(store, worst_first=True),
        trends=trends,
    )


def _heatmap_rows(verdict: dict[str, JsonValue]) -> list[HeatmapRow]:
    rows: list[HeatmapRow] = []
    scores = verdict.get("scores")
    if not isinstance(scores, dict):
        return rows
    checks = scores.get("checks")
    if not isinstance(checks, list):
        return rows
    for check in checks:
        if not isinstance(check, dict):
            continue
        check_id = check.get("check_id")
        raw_curve = check.get("curve")
        if not isinstance(check_id, str) or not isinstance(raw_curve, list):
            continue
        curve = [float(value) if isinstance(value, int | float) else None for value in raw_curve]
        spans: list[tuple[int, int]] = []
        raw_spans = check.get("failing_spans")
        if isinstance(raw_spans, list):
            for span in raw_spans:
                if (
                    isinstance(span, list)
                    and len(span) == 2
                    and isinstance(span[0], int)
                    and isinstance(span[1], int)
                ):
                    spans.append((span[0], span[1]))
        rows.append((check_id, curve, spans))
    return rows


def take_room(store: WorldStore, take_id: str) -> str:
    """Video + check-curve heatmap, canon and passing-sibling panes, actions.

    Raises:
        NotFoundError: If the take does not exist.
    """
    take = data.take_json(store, take_id)
    verdicts = take["verdicts"]
    assert isinstance(verdicts, list)
    latest = verdicts[-1] if verdicts else None
    heatmap = ""
    if isinstance(latest, dict):
        rows = _heatmap_rows(latest)
        if rows:
            heatmap = heatmap_strip(rows)
    return _ENV.get_template("take.html.j2").render(
        take=take,
        latest=latest,
        heatmap=heatmap,
        canon=data.canonical_references(store, take_id),
        passing=data.adjacent_passing_takes(store, take_id),
    )


def world_browser(store: WorldStore) -> str:
    """Entities, states, reference packs, event + rule timeline."""
    return _ENV.get_template("world.html.j2").render(world=data.world_json(store))


def contract_preview(store: WorldStore, shot_id: str, family: str) -> str:
    """Human-readable obligations with rule provenance, BEFORE rendering.

    Raises:
        NotFoundError: If the shot does not exist.
    """
    return _ENV.get_template("contract.html.j2").render(
        contract=data.contract_json(store, shot_id, family)
    )
