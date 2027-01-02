"""Figures as plain SVG (.venv-p2, no plotting library) -> reports/figures/P2_005_*.svg. Every number is read from results/P2_005_*.json."""
import json
import math
from pathlib import Path

P2 = Path(__file__).resolve().parents[1]
RES, OUT = P2 / "results", P2 / "reports/figures"
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"          # palette slots 1 to 3, in order
W, H, L, RT, T, BT = 760, 420, 60, 190, 76, 56


def text(x, y, s, size=12, fill=SOFT, anchor="start", weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def line(x1, y1, x2, y2, c=GRID, w=1, dash=""):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}"{dash and f" stroke-dasharray={chr(34)}{dash}{chr(34)}"}/>'


def page(name, title, sub, body, w=W, h=H):
    OUT.mkdir(exist_ok=True)
    (OUT / f"P2_005_{name}.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{title}" font-family="system-ui, -apple-system, Segoe UI, sans-serif">\n<rect width="{w}" height="{h}" fill="#ffffff"/>\n' + text(20, 28, title, 16, INK, weight=600) + "\n" + text(20, 48, sub) + "\n" + "\n".join(body) + "\n</svg>\n")
    print(name)


def spread(ys, gap=16):
    """Label heights at least gap apart, in order."""
    o = sorted(range(len(ys)), key=lambda n: ys[n])
    out = list(ys)
    for a, b in zip(o, o[1:]):
        out[b] = max(out[b], out[a] + gap)
    return out


def lines(name, title, sub, series, ticks, xname, lo, hi, step, fx, refs=()):
    """series: [(label, colour, [(x, y)])]. refs: dashed reference lines [(label, y)]."""
    X, Y = (lambda v: L + (W - L - RT) * fx(v)), (lambda v: H - BT - (H - T - BT) * (v - lo) / (hi - lo))
    b = []
    for v in range(lo, hi + 1, step):
        b += [line(L, Y(v), W - RT, Y(v), AXIS if v == lo else GRID), text(L - 8, Y(v) + 4, f"{v}%", anchor="end")]
    b += [text(X(v), H - BT + 18, s, anchor="middle") for v, s in ticks] + [text((L + W - RT) / 2, H - 14, xname, anchor="middle")]
    ends = []
    for s, v in refs:
        b.append(line(L, Y(v), W - RT, Y(v), SOFT, 1.5, "6 4"))
        ends.append((Y(v), f"{s} {v:.1f}%", None))
    for s, c, pts in series:
        b.append(f'<polyline fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="{" ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in pts)}"/>')
        b += [f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="4.5" fill="{c}" stroke="#ffffff" stroke-width="2"/>' for x, y in (pts if len(pts) < 12 else pts[-1:])]
        ends.append((Y(pts[-1][1]), f"{s} {pts[-1][1]:.1f}%", c))
    for y, (y0, s, c) in zip(spread([e[0] for e in ends]), ends):
        b += [line(W - RT + 6, y0, W - RT + 18, y, c or SOFT, 1.5), text(W - RT + 23, y + 4, s, fill=INK)]
    page(name, title, sub, b)


def curve(m):
    c = m.get("curve")
    if not c:
        return
    P, f = c["points"], lambda n: (lambda v: (math.log2(v) - math.log2(10)) / (math.log2(n) - math.log2(10)))
    n = P[-1]["experiences"]
    pts = lambda k: [(p["experiences"], p[k]["pct"]) for p in P]  # noqa: E731
    base = m["arms"]["M0"]["accuracy"]
    for k, s, t in (("related", "related requests", "192 requests like those in the memory"), ("unrelated", "other requests", "217 requests: unseen families, unseen tools, control families")):
        S = [("With memory", BLUE, pts(k))]
        vals = [y for _, y in S[0][2]] + [base[k]["pct"]]
        lo, hi = 10 * math.floor(min(vals) / 10 - .5), 10 * math.ceil(max(vals) / 10 + .5)
        lines(f"curve_{k}", f"Right first answers by number of stored repairs: {s}", f"{t}. Repairs in the order they were collected; log scale", S, [(p["experiences"], str(p["experiences"])) for p in P if p["experiences"] != 100], "Repairs in memory (100 not labelled)", lo, hi, 10, f(n), [("No memory", base[k]["pct"])])


def settings(m):
    names, A = ("seen template", "unseen template", "unseen family", "unseen tools", "control"), m["arms"]["M2"]["difference"]
    w, h, x0, x1 = 760, 330, 250, 720
    lo, hi = -70, 50
    X = lambda v: x0 + (x1 - x0) * (v - lo) / (hi - lo)  # noqa: E731
    b = [line(X(v), 72, X(v), h - 52, AXIS if v == 0 else GRID) for v in range(-60, 50, 20)] + [text(X(v), h - 34, f"{v:+d}" if v else "0", anchor="middle") for v in range(-60, 50, 20)]
    for j, n in enumerate(names):
        d, y = A[n], 92 + 40 * j
        b += [text(20, y + 1, n.capitalize(), 13, INK), text(20, y + 16, f"{d['n']} requests, {d['templates']} templates", 11), line(X(d["ci"][0]), y + 3, X(d["ci"][1]), y + 3, BLUE, 2), f'<circle cx="{X(d["diff"]):.1f}" cy="{y + 3}" r="5" fill="{BLUE}" stroke="#ffffff" stroke-width="2"/>', text(X(d["diff"]), y - 8, f"{d['diff']:+.1f}", 12, INK, "middle")]
    page("settings", "Memory helps on familiar wording, not clearly elsewhere", "Change in right first answers, similar repairs against no memory. Points with 95% interval", b + [text((x0 + x1) / 2, h - 12, "Percentage points", anchor="middle")], w, h)


def online(o):
    C = o["cumulative"]
    n = C[-1][0]
    lines("sequential", "Sequential run: right first answers so far", f"{n} earlier requests in their original order; the memory starts empty and ends with {o['experiences_at_end']} repairs", [("With memory", BLUE, [(c[0], 100 * c[1] / c[0]) for c in C]), ("Without", ORANGE, [(c[0], 100 * c[2] / c[0]) for c in C])], [(v, str(v)) for v in range(0, n + 1, 100)], "Requests answered", 40, 100, 10, lambda v: v / n)


if __name__ == "__main__":
    m = json.loads((RES / "P2_005_memory.json").read_text())
    curve(m)
    settings(m)
    if (RES / "P2_005_online.json").exists():
        online(json.loads((RES / "P2_005_online.json").read_text()))
