"""Standalone vector plots of the discrete fronts returned by a research batch."""
from __future__ import annotations

from html import escape
import math
import unicodedata


_COLORS = ("#0072b2", "#ca4e00", "#00856a", "#a64e92", "#806500", "#4b54ab", "#344954")
_MARKERS = ("circle", "square", "diamond", "triangle")
_DASHES = ("", "7 4", "3 3", "10 3 2 3")


def _axis(values, target=5):
    lo, hi = min(values), max(values)
    margin = (hi - lo) * .06 if lo < hi else max(abs(lo) * .035, .1)
    low, high = lo - margin, hi + margin
    raw = (high - low) / target
    scale = 10 ** math.floor(math.log10(raw))
    step = next(factor for factor in (1, 2, 2.5, 5, 10) if factor >= raw / scale) * scale
    first, last = math.ceil(low / step), math.floor(high / step)
    digits = max(0, -math.floor(math.log10(step)) + 1)
    ticks = []
    for n in range(first, last + 1):
        v = n * step
        label = f"{v:.{digits}f}"
        ticks.append((v, label.rstrip("0").rstrip(".") if "." in label else label))
    return low, high, ticks


def _legend_lines(text, width):
    lines, line, used = [], "", 0
    for char in str(text):
        size = 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
        if used + size > width or char == "\n":
            lines.append(line)
            line, used = "", 0
        if char != "\n":
            line += char
            used += size
    return [*lines, line]


def _marker(shape, x, y, color, tip=None):
    if shape == "circle":
        geometry = f'circle cx="{x:.2f}" cy="{y:.2f}" r="4.1"'
    elif shape == "square":
        geometry = f'rect x="{x-3.8:.2f}" y="{y-3.8:.2f}" width="7.6" height="7.6"'
    else:
        offsets = ((0,-5),(5,0),(0,5),(-5,0)) if shape == "diamond" else ((0,-5),(4.7,3.8),(-4.7,3.8))
        coords = " ".join(f"{x+dx:.2f},{y+dy:.2f}" for dx, dy in offsets)
        geometry = f'polygon points="{coords}"'
    tag = geometry.split(" ", 1)[0]
    title = f'<title>{escape(tip)}</title>' if tip else ""
    return f'<{geometry} fill="white" stroke="{color}" stroke-width="2">{title}</{tag}>'


def pareto_svg(report):
    """Use identical time/stiffness axes for all completed fronts. No interpolation in data."""
    axis_name = "平均轮廓法向刚度" if report.get("solver_mode") == "mdg_paper" else "平均载荷刚度"
    curves = []
    for run in report.get("runs", []):
        if run["status"] != "success" or not run["front"]:
            continue
        points = sorted((p["time_s"], p["mean_stiffness_n_mm"]) for p in run["front"])
        curves.append((str(run["label"]), points))
    width, left, right, top, bottom = 800, 100, 766, 64, 360
    coincident = {}
    for label, points in curves:
        for point in set(points):
            coincident.setdefault(point, []).append(label)
    shared = {point: labels for point, labels in coincident.items() if len(labels) > 1}
    legend_y = 461 if shared else 443
    legend_rows = []
    for i, (label, _) in enumerate(curves):
        lines = _legend_lines(label, 43)
        column = i % 2
        if not column:
            row_y = legend_y
        legend_rows.append((left + column * 338, row_y, lines))
        legend_y = max(legend_y, row_y + 18 * len(lines) + 9)
    height = legend_y + 17 if curves else 426
    items = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-labelledby="mdp-plot-title">',
        f'<title id="mdp-plot-title">MDP 实验 · 加工工时与{axis_name}的 Pareto 前沿</title>',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        '<g font-family="Source Sans 3, Microsoft YaHei, sans-serif" fill="#23374a" font-size="14">',
        f'<text x="100" y="34" font-size="21" font-weight="600">预计加工总工时与{axis_name}</text>',
    ]
    if not curves:
        items.append('<text x="400" y="203" text-anchor="middle">当前没有可绘制的可行方案</text></g></svg>')
        return "".join(items)
    all_points = [p for _, points in curves for p in points]
    xmin, xmax, xticks = _axis([x for x, _ in all_points])
    ymin, ymax, yticks = _axis([y for _, y in all_points])

    def px(value):
        return left + (value - xmin) / (xmax - xmin) * (right - left)

    def py(value):
        return bottom - (value - ymin) / (ymax - ymin) * (bottom - top)

    for value, label in xticks:
        x = px(value)
        items.extend((f'<path d="M{x:.2f} {top}V{bottom}" stroke="#e0e6ea"/>',
                      f'<text x="{x:.2f}" y="{bottom+22}" text-anchor="middle">{label}</text>'))
    for value, label in yticks:
        y = py(value)
        items.extend((f'<path d="M{left} {y:.2f}H{right}" stroke="#e0e6ea"/>',
                      f'<text x="{left-10}" y="{y+5:.2f}" text-anchor="end">{label}</text>'))
    items.extend((f'<path d="M{left} {top}V{bottom}H{right}" fill="none" stroke="#495d6b"/>',
                  '<text x="433" y="410" text-anchor="middle">预计加工总工时 (s) · 越小越好</text>',
                  f'<text transform="translate(21 212) rotate(-90)" text-anchor="middle">{axis_name} (N/mm) · 越大越好</text>'))
    for i, (label, points) in enumerate(curves):
        color = _COLORS[i % len(_COLORS)]
        shape = _MARKERS[i % len(_MARKERS)]
        dash = _DASHES[i % len(_DASHES)]
        stroke = f'stroke="{color}" stroke-width="1.7" fill="none"'
        if dash:
            stroke += f' stroke-dasharray="{dash}"'
        if len(points) > 1:
            coords = " ".join(f"{px(x):.2f},{py(y):.2f}" for x, y in points)
            items.append(f'<polyline points="{coords}" {stroke}/>')
        for x, y in points:
            tip = f"{label} · {x:.6g} s · {y:.7g} N/mm"
            items.append(_marker(shape, px(x), py(y), color, tip))
        lx, ly, lines = legend_rows[i]
        items.extend((f'<path d="M{lx} {ly-4}h24" {stroke}/>', _marker(shape, lx+12, ly-4, color)))
        for j, line in enumerate(lines):
            items.append(f'<text x="{lx+32}" y="{ly+18*j}">{escape(line)}</text>')
    if shared:
        items.append('<text x="100" y="434" fill="#425869" font-size="13">× 后的数字表示该点重合的实验组数</text>')
        for (x, y), labels in shared.items():
            items.append(f'<text x="{px(x)+7:.2f}" y="{py(y)-6:.2f}" font-size="12" '
                         f'stroke="white" stroke-width="3" paint-order="stroke" fill="#23374a">×{len(labels)}'
                         f'<title>{escape(" ｜ ".join(labels))}</title></text>')
    items.append('</g></svg>')
    return "".join(items)
