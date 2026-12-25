"""Minimal dependency-free SVG line / scatter plots for the P1-E figures (reproducible without matplotlib)."""
from __future__ import annotations

from html import escape

PALETTE = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#4b5563", "#ca8a04", "#db2777", "#65a30d"]


def plot(series, path, title, xlabel, ylabel, xlog=False, xlim=None, ylim=None, w=720, h=440, legend_loc="right"):
    """series: list of {"label", "x": [...], "y": [...], "mode": "line"|"scatter"|"both", "text": optional labels}"""
    import math
    series = [s for s in series if s["x"]]
    if not series:
        return
    L, R, T, B = 70, 200 if legend_loc == "right" else 20, 40, 55
    pw, ph = w - L - R, h - T - B
    xs = [x for s in series for x in s["x"]]
    ys = [y for s in series for y in s["y"]]
    fx = (lambda v: math.log10(v)) if xlog else (lambda v: v)
    x0, x1 = xlim or (min(map(fx, xs)), max(map(fx, xs)))
    if xlim and xlog:
        x0, x1 = fx(xlim[0]), fx(xlim[1])
    y0, y1 = ylim or (min(ys), max(ys))
    if x1 == x0:
        x1 = x0 + 1
    if y1 == y0:
        y1 = y0 + 1
    X = lambda v: L + (fx(v) - x0) / (x1 - x0) * pw  # noqa: E731
    Y = lambda v: T + ph - (v - y0) / (y1 - y0) * ph  # noqa: E731
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="Helvetica,Arial,sans-serif" font-size="12">',
         f'<rect width="{w}" height="{h}" fill="white"/>',
         f'<text x="{L + pw / 2}" y="22" text-anchor="middle" font-size="14" font-weight="bold">{escape(title)}</text>',
         f'<rect x="{L}" y="{T}" width="{pw}" height="{ph}" fill="none" stroke="#999"/>']
    for i in range(6):
        yv = y0 + (y1 - y0) * i / 5
        o.append(f'<line x1="{L}" x2="{L + pw}" y1="{Y(yv):.1f}" y2="{Y(yv):.1f}" stroke="#eee"/>')
        o.append(f'<text x="{L - 6}" y="{Y(yv) + 4:.1f}" text-anchor="end">{yv:.3g}</text>')
    for i in range(6):
        xv = x0 + (x1 - x0) * i / 5
        lab = 10 ** xv if xlog else xv
        px = L + (xv - x0) / (x1 - x0) * pw
        o.append(f'<text x="{px:.1f}" y="{T + ph + 16}" text-anchor="middle">{lab:.3g}</text>')
    o.append(f'<text x="{L + pw / 2}" y="{h - 12}" text-anchor="middle">{escape(xlabel)}</text>')
    o.append(f'<text x="16" y="{T + ph / 2}" text-anchor="middle" transform="rotate(-90 16 {T + ph / 2})">{escape(ylabel)}</text>')
    for k, s in enumerate(series):
        c = s.get("color", PALETTE[k % len(PALETTE)])
        keep = [j for j, (x, y) in enumerate(zip(s["x"], s["y"])) if x0 - 1e-9 <= fx(x) <= x1 + 1e-9 and y0 - 1e-9 <= y <= y1 + 1e-9]
        pts = [(X(s["x"][j]), Y(s["y"][j])) for j in keep]
        if s.get("text"):
            s = dict(s, text=[s["text"][j] for j in keep])
        mode = s.get("mode", "line")
        if mode in ("line", "both") and len(pts) > 1:
            dash = ' stroke-dasharray="5,4"' if s.get("dash") else ""
            o.append(f'<polyline fill="none" stroke="{c}" stroke-width="2"{dash} points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts) + '"/>')
        if mode in ("scatter", "both"):
            for j, (a, b) in enumerate(pts):
                o.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="{c}"/>')
                if s.get("text"):
                    o.append(f'<text x="{a + 6:.1f}" y="{b - 5:.1f}" font-size="10" fill="{c}">{escape(str(s["text"][j]))}</text>')
        ly = T + 14 + 18 * k
        o.append(f'<rect x="{L + pw + 12}" y="{ly - 9}" width="12" height="12" fill="{c}"/>')
        o.append(f'<text x="{L + pw + 30}" y="{ly + 1}">{escape(s["label"][:26])}</text>')
    o.append("</svg>")
    with open(path, "w") as f:
        f.write("\n".join(o))
