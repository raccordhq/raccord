"""Inline-SVG chart primitives shared by the static report and the UI (M9).

Pure string assembly — deterministic for identical inputs, no drawing
library. Consumers style the emitted classes (``spark``, ``curve``,
``failing``, ``hm-row``, ``hm-cell``) from their own CSS.
"""

from collections.abc import Sequence

HEATMAP_WIDTH = 640
HEATMAP_ROW_HEIGHT = 16

HeatmapRow = tuple[str, Sequence[float | None], Sequence[tuple[int, int]]]
"""One heatmap row: (check label, score curve, failing spans)."""


def sparkline_svg(
    curve: list[float | None],
    spans: list[tuple[int, int]],
    width: int = 240,
    height: int = 40,
) -> str:
    """Inline SVG sparkline of a [0, 1] score curve with shaded failing spans.

    ``None`` frames (no signal) break the polyline. Pure string assembly —
    deterministic for identical inputs.
    """
    if not curve:
        return f'<svg class="spark" width="{width}" height="{height}"></svg>'
    step = width / max(len(curve) - 1, 1)

    def x(idx: int) -> float:
        return round(idx * step, 2)

    def y(value: float) -> float:
        clamped = min(max(value, 0.0), 1.0)
        return round(height - 2 - clamped * (height - 4), 2)

    parts = [f'<svg class="spark" width="{width}" height="{height}">']
    for start, end in spans:
        rect_w = round(max(end - 1 - start, 0) * step + step / 2, 2)
        parts.append(
            f'<rect class="failing" x="{x(start)}" y="0" width="{rect_w}" height="{height}"/>'
        )
    segment: list[str] = []
    for idx, value in enumerate(curve):
        if value is None:
            if len(segment) > 1:
                parts.append(f'<polyline class="curve" points="{" ".join(segment)}"/>')
            segment = []
            continue
        segment.append(f"{x(idx)},{y(value)}")
    if len(segment) > 1:
        parts.append(f'<polyline class="curve" points="{" ".join(segment)}"/>')
    parts.append("</svg>")
    return "".join(parts)


def _cell_fill(value: float) -> str:
    """Score → hue: 0.0 red, 1.0 green, clamped."""
    hue = round(min(max(value, 0.0), 1.0) * 120)
    return f"hsl({hue},70%,45%)"


def heatmap_strip(
    rows: Sequence[HeatmapRow],
    width: int = HEATMAP_WIDTH,
    row_height: int = HEATMAP_ROW_HEIGHT,
) -> str:
    """Check-curve heatmap strip aligned to the take's frame timeline (M9).

    One row per check; every row shares the timeline of the LONGEST curve,
    so cells align frame-for-frame under a ``<video>`` of the take. Scored
    frames become colored cells, ``None`` frames ``nosignal`` cells, and
    failing spans an overlaid shaded rect per row.
    """
    height = len(rows) * row_height
    parts = [f'<svg class="heatmap" width="{width}" height="{height}">']
    frames = max((len(curve) for _, curve, _ in rows), default=0)
    step = width / frames if frames else 0.0

    def x(idx: int) -> float:
        return round(idx * step, 2)

    for row_idx, (label, curve, spans) in enumerate(rows):
        top = row_idx * row_height
        parts.append('<g class="hm-row">')
        for idx, value in enumerate(curve):
            attrs = (
                'class="hm-cell nosignal"'
                if value is None
                else f'class="hm-cell" fill="{_cell_fill(value)}"'
            )
            parts.append(
                f'<rect {attrs} x="{x(idx)}" y="{top}" '
                f'width="{round(step, 2)}" height="{row_height}"/>'
            )
        for start, end in spans:
            span_w = round(max(end - start, 0) * step, 2)
            parts.append(
                f'<rect class="failing" x="{x(start)}" y="{top}" '
                f'width="{span_w}" height="{row_height}"/>'
            )
        parts.append(f'<text class="hm-label" x="2" y="{top + row_height - 4}">{label}</text>')
        parts.append("</g>")
    parts.append("</svg>")
    return "".join(parts)
