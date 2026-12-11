"""Deterministic SVG figures for the M5.5-M5.6 consolidated evaluation (standard library).

Light-surface static figures for publication. Every mark carries a native SVG ``<title>``
tooltip with its exact value, every multi-series figure has a legend, and every figure has
a machine-readable table view (the CSV of the same name under ``figure_data/``). Colors
follow the validated reference categorical order; categorical slots are used in fixed order,
never cycled. Only recorded observations are plotted.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from xml.sax.saxutils import escape

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
AXIS = "#9c9c9c"
FONT = 'font-family="Helvetica, Arial, sans-serif"'


def _fmt(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".") if value == value else "nan"


def _text(
    x: float,
    y: float,
    content: str,
    *,
    size: int = 12,
    anchor: str = "start",
    color: str = TEXT,
    weight: str = "normal",
) -> str:
    return (
        f'<text x="{_fmt(x)}" y="{_fmt(y)}" font-size="{size}" text-anchor="{anchor}" '
        f'fill="{color}" font-weight="{weight}" {FONT}>{escape(content)}</text>'
    )


def _document(width: int, height: int, title: str, description: str, body: list[str]) -> bytes:
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="t d">'
        f'<title id="t">{escape(title)}</title><desc id="d">{escape(description)}</desc>'
        f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>'
    )
    return (head + "".join(body) + "</svg>\n").encode("utf-8")


def _nice_ticks(low: float, high: float, count: int = 5) -> list[float]:
    """Round ticks whose first tick is <= low and last tick is >= high."""

    if high <= low:
        high = low + 1
    raw = (high - low) / count
    magnitude = 10 ** math.floor(math.log10(raw))
    step = min(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw)
    value = step * math.floor(low / step)
    ticks = [round(value, 10)]
    while ticks[-1] < high - step * 1e-9:
        value += step
        ticks.append(round(value, 10))
    return ticks


def _bar(x0: float, x1: float, y: float, height: float, color: str, tip: str) -> str:
    """Horizontal bar anchored at x0 with a 4px rounded data end at x1."""

    left, right = min(x0, x1), max(x0, x1)
    radius = min(4.0, (right - left) / 2, height / 2)
    if right - left < 0.5:
        return (
            f'<rect x="{_fmt(left)}" y="{_fmt(y)}" width="0.5" height="{_fmt(height)}" '
            f'fill="{color}"><title>{escape(tip)}</title></rect>'
        )
    if x1 >= x0:
        path = (
            f"M{_fmt(left)},{_fmt(y)} H{_fmt(right - radius)} "
            f"Q{_fmt(right)},{_fmt(y)} {_fmt(right)},{_fmt(y + radius)} "
            f"V{_fmt(y + height - radius)} Q{_fmt(right)},{_fmt(y + height)} "
            f"{_fmt(right - radius)},{_fmt(y + height)} H{_fmt(left)} Z"
        )
    else:
        path = (
            f"M{_fmt(right)},{_fmt(y)} H{_fmt(left + radius)} "
            f"Q{_fmt(left)},{_fmt(y)} {_fmt(left)},{_fmt(y + radius)} "
            f"V{_fmt(y + height - radius)} Q{_fmt(left)},{_fmt(y + height)} "
            f"{_fmt(left + radius)},{_fmt(y + height)} H{_fmt(right)} Z"
        )
    return f'<path d="{path}" fill="{color}"><title>{escape(tip)}</title></path>'


def _legend(names: Sequence[str], x: float, y: float, width: float) -> tuple[list[str], float]:
    parts, cursor_x, cursor_y = [], x, y
    for index, name in enumerate(names):
        span = 22 + 7 * len(name)
        if cursor_x + span > x + width:
            cursor_x, cursor_y = x, cursor_y + 18
        parts.append(
            f'<rect x="{_fmt(cursor_x)}" y="{_fmt(cursor_y - 9)}" width="10" height="10" rx="2" '
            f'fill="{SERIES[index]}"/>'
        )
        parts.append(_text(cursor_x + 15, cursor_y, name, size=11, color=TEXT))
        cursor_x += span + 12
    return parts, cursor_y + 14


def _header(title: str, subtitle: str, width: int) -> list[str]:
    return [
        _text(16, 24, title, size=15, weight="bold"),
        _text(16, 42, subtitle, size=11, color=TEXT_SECONDARY),
    ]


def _axis(
    ticks: Sequence[float], scale, top: float, bottom: float, label: str, suffix: str
) -> list[str]:
    parts = []
    for tick in ticks:
        x = scale(tick)
        parts.append(
            f'<line x1="{_fmt(x)}" y1="{_fmt(top)}" x2="{_fmt(x)}" y2="{_fmt(bottom)}" '
            f'stroke="{GRID if tick else AXIS}" stroke-width="1"/>'
        )
        parts.append(
            _text(
                x,
                bottom + 14,
                f"{_fmt(tick)}{suffix}",
                size=10,
                anchor="middle",
                color=TEXT_SECONDARY,
            )
        )
    parts.append(
        _text(
            (scale(ticks[0]) + scale(ticks[-1])) / 2,
            bottom + 30,
            label,
            size=11,
            anchor="middle",
            color=TEXT_SECONDARY,
        )
    )
    return parts


def grouped_bars(
    title: str,
    subtitle: str,
    categories: Sequence[str],
    series: Sequence[tuple[str, Sequence[float | None]]],
    *,
    axis_label: str,
    suffix: str = "",
    width: int = 880,
) -> bytes:
    """Horizontal grouped bars; None values are marked 'not measured'."""

    values = [v for _, vs in series for v in vs if v is not None]
    low, high = min(0.0, min(values)), max(0.0, max(values))
    pad = (high - low) * 0.06 or 1
    ticks = _nice_ticks(low - (pad if low < 0 else 0), high + pad)
    left, right = 250, width - 30
    legend, legend_bottom = _legend([name for name, _ in series], 16, 64, width - 32)
    bar_height, gap = 11, 2
    group_height = len(series) * (bar_height + gap) + 14
    top = legend_bottom + 6
    bottom = top + group_height * len(categories)
    height = int(bottom + 48)

    def scale(value: float) -> float:
        return left + (value - ticks[0]) / (ticks[-1] - ticks[0]) * (right - left)

    body = _header(title, subtitle, width) + legend
    body += _axis(ticks, scale, top, bottom, axis_label, suffix)
    for c_index, category in enumerate(categories):
        y0 = top + c_index * group_height + 7
        body.append(_text(left - 8, y0 + group_height / 2 - 4, category, size=11, anchor="end"))
        for s_index, (name, vs) in enumerate(series):
            y = y0 + s_index * (bar_height + gap)
            value = vs[c_index]
            if value is None:
                body.append(
                    _text(scale(0) + 4, y + 9, "not measured", size=9, color=TEXT_SECONDARY)
                )
                continue
            body.append(
                _bar(
                    scale(0),
                    scale(value),
                    y,
                    bar_height,
                    SERIES[s_index],
                    f"{category} | {name}: {value:.3f}{suffix}",
                )
            )
    return _document(width, height, title, subtitle, body)


@dataclass(frozen=True)
class Interval:
    label: str
    estimate: float
    low: float | None
    high: float | None
    group: int = 0


def interval_plot(
    title: str,
    subtitle: str,
    rows: Sequence[Interval],
    *,
    axis_label: str,
    suffix: str = "",
    groups: Sequence[str] = (),
    reference: float | None = 0.0,
    width: int = 880,
) -> bytes:
    """Forest plot: point estimates with 95% interval whiskers."""

    values = [v for r in rows for v in (r.estimate, r.low, r.high) if v is not None]
    if reference is not None:
        values.append(reference)
    span = (max(values) - min(values)) or 1
    ticks = _nice_ticks(min(values) - span * 0.05, max(values) + span * 0.05)
    left, right = 330, width - 30
    legend, legend_bottom = _legend(groups, 16, 64, width - 32) if len(groups) > 1 else ([], 56)
    top = legend_bottom + 6
    row_height = 22
    bottom = top + row_height * len(rows) + 8
    height = int(bottom + 48)

    def scale(value: float) -> float:
        return left + (value - ticks[0]) / (ticks[-1] - ticks[0]) * (right - left)

    body = _header(title, subtitle, width) + legend
    body += _axis(ticks, scale, top, bottom, axis_label, suffix)
    if reference is not None:
        body.append(
            f'<line x1="{_fmt(scale(reference))}" y1="{_fmt(top)}" '
            f'x2="{_fmt(scale(reference))}" y2="{_fmt(bottom)}" stroke="{TEXT_SECONDARY}" '
            'stroke-width="1" stroke-dasharray="3 3"/>'
        )
    for index, row in enumerate(rows):
        y = top + 8 + index * row_height + row_height / 2
        color = SERIES[row.group]
        body.append(_text(left - 8, y + 4, row.label, size=11, anchor="end"))
        tip = f"{row.label}: {row.estimate:.3f}{suffix}"
        if row.low is not None and row.high is not None:
            tip += f" (95% CI {row.low:.3f} to {row.high:.3f}{suffix})"
            body.append(
                f'<line x1="{_fmt(scale(row.low))}" y1="{_fmt(y)}" '
                f'x2="{_fmt(scale(row.high))}" y2="{_fmt(y)}" stroke="{color}" '
                'stroke-width="2"/>'
            )
        body.append(
            f'<circle cx="{_fmt(scale(row.estimate))}" cy="{_fmt(y)}" r="4.5" '
            f'fill="{color}" stroke="{SURFACE}" stroke-width="2">'
            f"<title>{escape(tip)}</title></circle>"
        )
    return _document(width, height, title, subtitle, body)


@dataclass(frozen=True)
class Point:
    label: str
    x: float
    y: float
    y_low: float | None = None
    y_high: float | None = None
    group: int = 0


def scatter(
    title: str,
    subtitle: str,
    points: Sequence[Point],
    *,
    x_label: str,
    y_label: str,
    groups: Sequence[str],
    x_suffix: str = "",
    y_suffix: str = "",
    width: int = 760,
    height: int = 460,
) -> bytes:
    """Scatter with direct point labels and y-interval whiskers (at most three groups)."""

    if len(groups) > 3:
        raise ValueError("scatter supports at most three categorical groups")
    xs = [p.x for p in points] + [0.0]
    ys = [v for p in points for v in (p.y, p.y_low, p.y_high) if v is not None] + [0.0]
    x_ticks = _nice_ticks(min(xs) - 1, max(xs) + 1.5)
    y_ticks = _nice_ticks(min(ys), max(ys) * 1.05 + 0.01)
    legend, legend_bottom = _legend(groups, 16, 64, width - 32) if len(groups) > 1 else ([], 56)
    left, right, top, bottom = 70, width - 40, legend_bottom + 10, height - 56

    def sx(value: float) -> float:
        return left + (value - x_ticks[0]) / (x_ticks[-1] - x_ticks[0]) * (right - left)

    def sy(value: float) -> float:
        return bottom - (value - y_ticks[0]) / (y_ticks[-1] - y_ticks[0]) * (bottom - top)

    body = _header(title, subtitle, width) + legend
    body += _axis(x_ticks, sx, top, bottom, x_label, x_suffix)
    for tick in y_ticks:
        body.append(
            f'<line x1="{left}" y1="{_fmt(sy(tick))}" x2="{right}" y2="{_fmt(sy(tick))}" '
            f'stroke="{GRID if tick else AXIS}" stroke-width="1"/>'
        )
        body.append(
            _text(
                left - 6,
                sy(tick) + 3,
                f"{_fmt(tick)}{y_suffix}",
                size=10,
                anchor="end",
                color=TEXT_SECONDARY,
            )
        )
    middle = (top + bottom) / 2
    body.append(
        f'<text x="18" y="{_fmt(middle)}" font-size="11" text-anchor="middle" '
        f'fill="{TEXT_SECONDARY}" transform="rotate(-90 18 {_fmt(middle)})" {FONT}>'
        f"{escape(y_label)}</text>"
    )
    for point in points:
        color = SERIES[point.group]
        if point.y_low is not None and point.y_high is not None:
            body.append(
                f'<line x1="{_fmt(sx(point.x))}" y1="{_fmt(sy(point.y_low))}" '
                f'x2="{_fmt(sx(point.x))}" y2="{_fmt(sy(point.y_high))}" '
                f'stroke="{color}" stroke-width="2" opacity="0.6"/>'
            )
        tip = f"{point.label}: x={point.x:.2f}{x_suffix}, y={point.y:.2f}{y_suffix}"
        body.append(
            f'<circle cx="{_fmt(sx(point.x))}" cy="{_fmt(sy(point.y))}" r="5" '
            f'fill="{color}" stroke="{SURFACE}" stroke-width="2">'
            f"<title>{escape(tip)}</title></circle>"
        )
        body.append(_text(sx(point.x) + 8, sy(point.y) - 6, point.label, size=10))
    return _document(width, height, title, subtitle, body)


@dataclass(frozen=True)
class Range:
    label: str
    low: float
    high: float
    markers: tuple[tuple[str, float | None], ...]


def range_plot(
    title: str,
    subtitle: str,
    rows: Sequence[Range],
    *,
    axis_label: str,
    range_name: str,
    marker_names: Sequence[str],
    suffix: str = "",
    width: int = 880,
) -> bytes:
    """Per-row range bar (e.g. all predicate orders) with categorical markers."""

    values = [
        v for r in rows for v in (r.low, r.high) + tuple(m for _, m in r.markers) if v is not None
    ] + [0.0]
    span = (max(values) - min(values)) or 1
    ticks = _nice_ticks(min(values) - span * 0.04, max(values) + span * 0.04)
    left, right = 300, width - 30
    legend, legend_bottom = _legend([range_name, *marker_names], 16, 64, width - 32)
    top = legend_bottom + 6
    row_height = 24
    bottom = top + row_height * len(rows) + 8
    height = int(bottom + 48)

    def scale(value: float) -> float:
        return left + (value - ticks[0]) / (ticks[-1] - ticks[0]) * (right - left)

    body = _header(title, subtitle, width) + legend
    body += _axis(ticks, scale, top, bottom, axis_label, suffix)
    for index, row in enumerate(rows):
        y = top + 8 + index * row_height + row_height / 2
        body.append(_text(left - 8, y + 4, row.label, size=11, anchor="end"))
        body.append(
            f'<rect x="{_fmt(scale(row.low))}" y="{_fmt(y - 4)}" '
            f'width="{_fmt(max(1.0, scale(row.high) - scale(row.low)))}" height="8" rx="4" '
            f'fill="{SERIES[0]}" opacity="0.45"><title>{escape(row.label)}: {range_name} '
            f"{row.low:.2f}{suffix} to {row.high:.2f}{suffix}</title></rect>"
        )
        for m_index, (name, value) in enumerate(row.markers, start=1):
            if value is None:
                continue
            body.append(
                f'<circle cx="{_fmt(scale(value))}" cy="{_fmt(y)}" r="5" fill="{SERIES[m_index]}" '
                f'stroke="{SURFACE}" stroke-width="2"><title>{escape(row.label)} | '
                f"{escape(name)}: {value:.2f}{suffix}</title></circle>"
            )
    return _document(width, height, title, subtitle, body)
