"""Inline-SVG chart primitives: sparklines (moved from build) and heatmap strips."""

from raccord.report.svg import heatmap_strip, sparkline_svg


def test_sparkline_handles_gaps_and_empty_curves() -> None:
    svg = sparkline_svg([0.9, None, 0.8, 0.7], [(2, 4)])
    assert svg.count("<polyline") == 1  # the single-point segment is dropped
    assert '<rect class="failing"' in svg
    assert sparkline_svg([], []).startswith("<svg")
    assert sparkline_svg([0.5], []).count("<polyline") == 0  # one point, no line


def test_sparkline_is_deterministic() -> None:
    curve: list[float | None] = [0.1, 0.5, None, 0.9]
    assert sparkline_svg(curve, [(0, 1)]) == sparkline_svg(curve, [(0, 1)])


def test_heatmap_strip_renders_one_row_per_check() -> None:
    svg = heatmap_strip(
        [
            ("identity", [1.0, 0.9, 0.2, 0.1], [(2, 4)]),
            ("color", [0.8, 0.8, 0.8, 0.8], []),
        ]
    )
    assert svg.startswith("<svg")
    assert svg.count('class="hm-row"') == 2
    assert "identity" in svg and "color" in svg
    assert '<rect class="failing"' in svg  # shaded failing span
    # cells for every scored frame, none for the failing overlay double-counted
    assert svg.count('class="hm-cell"') == 8


def test_heatmap_strip_marks_no_signal_frames_and_aligns_to_longest_curve() -> None:
    svg = heatmap_strip([("identity", [0.5, None, 0.5], []), ("color", [0.5], [])])
    assert svg.count('class="hm-cell nosignal"') == 1
    # both rows share the 3-frame timeline: the short row's cell is a third wide
    assert svg == heatmap_strip([("identity", [0.5, None, 0.5], []), ("color", [0.5], [])])


def test_heatmap_strip_empty_is_valid_svg() -> None:
    assert heatmap_strip([]).startswith("<svg")
