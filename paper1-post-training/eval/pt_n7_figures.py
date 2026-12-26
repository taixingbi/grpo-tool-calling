"""Paper 1 / N7 (D-089): figures from results/PT_N7A_diagnostics.json (CPU; static SVG, light surface).

  python paper1-post-training/eval/pt_n7_figures.py   # -> reports/figures/pt_n7_*.svg
Palette: the dataviz reference instance (categorical slots 1-4 in fixed order, blue sequential ramp, neutral inks).
Static images: identity is carried by direct labels / legends, never by colour alone.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "reports/figures"
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FONT = 'font-family="Helvetica, Arial, sans-serif"'


def svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{title}">'
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>{body}</svg>\n')


def text(x, y, s, size=12, fill=INK, anchor="start", weight="normal"):
    s = str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f'<text x="{x:.1f}" y="{y:.1f}" {FONT} font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def axes(L, T, W, H, x0, x1, y0, y1, xt, yt, xl, yl, fmt=lambda v: f"{v:.0f}"):
    sx = lambda v: L + (v - x0) / (x1 - x0) * W  # noqa: E731
    sy = lambda v: T + H - (v - y0) / (y1 - y0) * H  # noqa: E731
    b = []
    for v in yt:
        b.append(f'<line x1="{L}" x2="{L + W}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="{GRID}" stroke-width="1"/>')
        b.append(text(L - 8, sy(v) + 4, fmt(v), 11, INK2, "end"))
    for v in xt:
        b.append(text(sx(v), T + H + 18, fmt(v), 11, INK2, "middle"))
    b.append(f'<line x1="{L}" x2="{L + W}" y1="{T + H}" y2="{T + H}" stroke="{AXIS}" stroke-width="1"/>')
    b.append(text(L + W / 2, T + H + 40, xl, 12, INK2, "middle"))
    b.append(f'<text x="{L - 46}" y="{T + H / 2}" {FONT} font-size="12" fill="{INK2}" text-anchor="middle" transform="rotate(-90 {L - 46} {T + H / 2})">{yl}</text>')
    return sx, sy, "".join(b)


def fig_call_rate(O):
    em, cu = O["eval_metrics"], O["downward_curves_eval"]
    L, T, W, H = 80, 70, 560, 360
    sx, sy, b = axes(L, T, W, H, 0.4, 1.0, 0.35, 0.8, [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], [0.4, 0.5, 0.6, 0.7, 0.8],
                     "call rate (called items / all items)", "joint accuracy", lambda v: f"{v * 100:.0f}%")
    body = [b]
    for k, pts in cu.items():
        pts = [p for p in sorted(pts, key=lambda p: p["call_rate"]) if p["call_rate"] >= 0.4]
        d = " ".join(f"{'M' if j == 0 else 'L'}{sx(p['call_rate']):.1f},{sy(p['joint']):.1f}" for j, p in enumerate(pts))
        body.append(f'<path d="{d}" fill="none" stroke="#c2c2c2" stroke-width="1.5"/>')
    off = {"S-HN": (-10, -6, "end"), "S-HN start": (-10, 14, "end"), "G-uni": (4, -12, "start"), "G-anchor": (10, 14, "start"), "G-dyn": (0, 26, "middle"),
           "S-conv": (-8, -10, "end"), "S-ctrl": (8, 14, "start"), "G-conv": (8, 4, "start"), "Base": (8, 4, "start"), "S-HN-cur": (-8, 4, "end")}
    for k, m in em.items():
        x, y = sx(m["call_rate"]), sy(m["joint_accuracy"])
        body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{SLOT[0]}" stroke="#ffffff" stroke-width="2"/>')
        dx, dy, an = off.get(k, (8, 4, "start"))
        body.append(text(x + dx, y + dy, f"{k} {m['joint_accuracy'] * 100:.1f}", 11, INK, an))
    body.append(text(L, 28, "Call rate vs joint routing accuracy (N2 eval, 3,000 items, greedy)", 15, INK, weight="bold"))
    body.append(text(L, 48, "Dots: greedy points. Grey lines: downward threshold sweeps (abstain when log p_call − log p_nc < τ); exact, no inference.", 11, INK2))
    (FIG / "pt_n7_call_rate_vs_accuracy.svg").write_text(svg(720, 480, "".join(body), "call rate vs routing accuracy"))


def fig_transitions(O):
    T_ = O["transitions_eval"]
    pairs = [("S-ctrl -> S-HN", "S-ctrl", "S-HN"), ("S-conv -> S-HN", "S-conv", "S-HN"), ("S-HN start -> G-uni", "S-HN start", "G-uni")]
    rows = ["correct_tool", "wrong_tool", "missed_call", "invalid_output"]
    short = {"correct_tool": "correct", "wrong_tool": "wrong tool", "missed_call": "NO_CALL", "invalid_output": "invalid",
             "correct_no_call": "NO_CALL", "unnecessary_call": "call"}
    cell, L0 = 52, 110
    body = [text(20, 28, "Prediction transitions between models on identical items (N2 eval; counts)", 15, INK, weight="bold"),
            text(20, 48, "Rows: outcome under model A; columns: under model B. Top: 2,250 tool items. Bottom: 750 NO_CALL items. Shade = count (blue ramp).", 11, INK2)]
    for p, (key, a, bname) in enumerate(pairs):
        t = T_[key]
        x0 = L0 + p * 300
        body.append(text(x0 + 2 * cell, 82, f"A = {a}  →  B = {bname}", 12, INK, "middle", "bold"))
        mx = max(t.get(f"{r}->{c}", 0) for r in rows for c in rows) or 1
        for j, c in enumerate(rows):
            body.append(text(x0 + j * cell + cell / 2, 102, short[c], 10, INK2, "middle"))
        for i, r in enumerate(rows):
            if p == 0:
                body.append(text(x0 - 6, 112 + i * cell + cell / 2 + 4, short[r], 10, INK2, "end"))
            for j, c in enumerate(rows):
                v = t.get(f"{r}->{c}", 0)
                lvl = 0 if v == 0 else 1 + min(6, int(6 * (v / mx) ** 0.5))
                fill = SEQ[lvl]
                y = 112 + i * cell
                body.append(f'<rect x="{x0 + j * cell + 1}" y="{y + 1}" width="{cell - 2}" height="{cell - 2}" fill="{fill}" stroke="{GRID}" stroke-width="1"/>')
                body.append(text(x0 + j * cell + cell / 2, y + cell / 2 + 4, v, 11, "#ffffff" if lvl >= 4 else INK, "middle"))
        nr = ["correct_no_call", "unnecessary_call"]
        mx2 = max(t.get(f"{r}->{c}", 0) for r in nr for c in nr) or 1
        for j, c in enumerate(nr):
            body.append(text(x0 + j * cell + cell / 2, 342, short[c], 10, INK2, "middle"))
        for i, r in enumerate(nr):
            if p == 0:
                body.append(text(x0 - 6, 352 + i * cell + cell / 2 + 4, short[r], 10, INK2, "end"))
            for j, c in enumerate(nr):
                v = t.get(f"{r}->{c}", 0)
                lvl = 0 if v == 0 else 1 + min(6, int(6 * (v / mx2) ** 0.5))
                y = 352 + i * cell
                body.append(f'<rect x="{x0 + j * cell + 1}" y="{y + 1}" width="{cell - 2}" height="{cell - 2}" fill="{SEQ[lvl]}" stroke="{GRID}" stroke-width="1"/>')
                body.append(text(x0 + j * cell + cell / 2, y + cell / 2 + 4, v, 11, "#ffffff" if lvl >= 4 else INK, "middle"))
    body.append(text(20, 480, "Reading: off-diagonal mass between 'NO_CALL' and 'correct' = changed call behaviour; between 'wrong tool' and 'correct' = changed discrimination.", 11, INK2))
    (FIG / "pt_n7_transitions.svg").write_text(svg(1000, 500, "".join(body), "prediction transition matrices"))


def fig_tool_vs_nocall(O):
    em, cu = O["eval_metrics"], O["downward_curves_eval"]
    L, T, W, H = 80, 70, 520, 380
    sx, sy, b = axes(L, T, W, H, 0.0, 1.0, 0.45, 0.9, [0, 0.2, 0.4, 0.6, 0.8, 1.0], [0.5, 0.6, 0.7, 0.8, 0.9],
                     "NO_CALL accuracy (correct_no_call / NO_CALL items)", "correct-tool accuracy (correct_tool / tool items)", lambda v: f"{v * 100:.0f}%")
    body = [b]
    lines = ["S-conv", "S-ctrl", "S-HN start", "G-uni"]
    for c, k in enumerate(lines):
        pts = [p for p in sorted(cu[k], key=lambda p: p["no_call_accuracy"]) if p["correct_tool_accuracy"] >= 0.45]
        d = " ".join(f"{'M' if j == 0 else 'L'}{sx(p['no_call_accuracy']):.1f},{sy(p['correct_tool_accuracy']):.1f}" for j, p in enumerate(pts))
        body.append(f'<path d="{d}" fill="none" stroke="{SLOT[c]}" stroke-width="2"/>')
        m = em[k]
        body.append(f'<circle cx="{sx(m["no_call_accuracy"]):.1f}" cy="{sy(m["correct_tool_accuracy"]):.1f}" r="5" fill="{SLOT[c]}" stroke="#ffffff" stroke-width="2"/>')
    lab = {"S-conv": (8, -8, "start"), "S-ctrl": (8, 14, "start"), "S-HN start": (8, 16, "start"), "G-uni": (-10, 4, "end")}
    for c, k in enumerate(lines):
        m = em[k]
        dx, dy, an = lab[k]
        body.append(text(sx(m["no_call_accuracy"]) + dx, sy(m["correct_tool_accuracy"]) + dy, k, 11, INK, an, "bold"))
    for k in ("Base", "S-HN-cur", "G-dyn", "G-anchor"):
        m = em[k]
        body.append(f'<circle cx="{sx(m["no_call_accuracy"]):.1f}" cy="{sy(m["correct_tool_accuracy"]):.1f}" r="4" fill="#ffffff" stroke="{INK2}" stroke-width="1.5"/>')
        dx, dy, an = {"G-dyn": (8, 14, "start"), "G-anchor": (8, -6, "start")}.get(k, (7, 4, "start"))
        body.append(text(sx(m["no_call_accuracy"]) + dx, sy(m["correct_tool_accuracy"]) + dy, k, 10, INK2, an))
    co = O["exploratory_two_stage_composite"]["S-HN detector + S-conv selector"]["eval"]
    x, y = sx(co["no_call_accuracy"]), sy(co["correct_tool_accuracy"])
    body.append(f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" fill="#ffffff" stroke="{INK}" stroke-width="1.5" transform="rotate(45 {x:.1f} {y:.1f})"/>')
    body.append(text(x + 9, y - 6, "composite (exploratory)", 10, INK))
    body.append(text(L, 28, "Correct-tool vs NO_CALL accuracy (N2 eval, downward threshold curves)", 15, INK, weight="bold"))
    body.append(text(L, 48, "Along a curve (down-right) = abstaining on more of the model's own calls (exact). Calling more needs inference (N7-B).", 11, INK2))
    (FIG / "pt_n7_tool_vs_nocall.svg").write_text(svg(720, 510, "".join(body), "correct-tool vs NO_CALL accuracy"))


def fig_error_k(O):
    S = O["subsets_eval"]
    models = ["S-conv", "S-ctrl", "S-HN start", "G-uni"]
    segs = [("missed_call_rate", "n_tool", "missed call"), ("wrong_tool_rate", "n_tool", "wrong tool"),
            ("unnecessary_call_rate", "n_no_call", "unnecessary call"), ("invalid_rate", "n", "invalid")]
    pw, ph, L, T = 210, 260, 70, 100
    body = [text(20, 28, "Error decomposition by candidate-set size K (share of all items at each K; N2 eval, 600 items per K)", 15, INK, weight="bold"),
            text(20, 48, "missed + wrong are tool-item errors, unnecessary is NO_CALL-item errors; each is counted over all 600 items at that K so the stack = 1 - joint accuracy.", 11, INK2)]
    lx = 20
    for c, (_, _, nm) in enumerate(segs):
        body.append(f'<rect x="{lx}" y="62" width="12" height="12" fill="{SLOT[c]}"/>')
        body.append(text(lx + 18, 72, nm, 11, INK2))
        lx += 130
    ymax = 0.6
    for p, mname in enumerate(models):
        x0 = L + p * (pw + 30)
        body.append(text(x0 + pw / 2, T - 8, mname, 12, INK, "middle", "bold"))
        for v in (0, 0.2, 0.4, 0.6):
            y = T + ph - v / ymax * ph
            body.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>')
            if p == 0:
                body.append(text(x0 - 6, y + 4, f"{v * 100:.0f}%", 10, INK2, "end"))
        bw = pw / 5 - 10
        for j, K in enumerate((5, 10, 20, 50, 100)):
            m = S[f"K{K}"]["metrics"][mname]
            base = 0.0
            bx = x0 + j * (pw / 5) + 5
            for c, (rk, nk, _) in enumerate(segs):
                v = (m[rk] or 0) * m[nk] / m["n"]
                y1 = T + ph - (base + v) / ymax * ph
                hgt = v / ymax * ph
                if hgt > 2:
                    body.append(f'<rect x="{bx:.1f}" y="{y1:.1f}" width="{bw:.1f}" height="{hgt - 2:.1f}" fill="{SLOT[c]}"/>')
                base += v
            body.append(text(bx + bw / 2, T + ph - base / ymax * ph - 5, f"{base * 100:.0f}", 9, INK2, "middle"))
            body.append(text(bx + bw / 2, T + ph + 16, f"K={K}", 9, INK2, "middle"))
        body.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{T + ph}" y2="{T + ph}" stroke="{AXIS}"/>')
    (FIG / "pt_n7_error_by_k.svg").write_text(svg(L + 4 * (pw + 30), T + ph + 50, "".join(body), "error decomposition across K"))


def fig_architecture():
    def box(x, y, w, h, t1, t2="", fill="#ffffff", stroke=INK2):
        return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>' +
                text(x + w / 2, y + h / 2 - (4 if t2 else -4), t1, 12, INK, "middle", "bold") + (text(x + w / 2, y + h / 2 + 14, t2, 10, INK2, "middle") if t2 else ""))

    def arrow(x1, y1, x2, y2, lab=""):
        return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{INK2}" stroke-width="1.5" marker-end="url(#ah)"/>' +
                (text((x1 + x2) / 2 + 6, (y1 + y2) / 2 - 6, lab, 10, INK2) if lab else ""))
    b = ['<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#666666"/></marker></defs>',
         text(20, 28, "Proposed decoupled routing (N7-D; PROPOSAL ONLY, not implemented)", 15, INK, weight="bold"),
         text(20, 48, "Decision 1 (when to call) and Decision 2 (which tool) get separate scores, objectives and thresholds; the joint decision is composed at inference.", 11, INK2),
         box(20, 120, 170, 60, "request + K candidates", "R_name prompt"),
         box(250, 110, 190, 80, "shared 1.5B backbone", "LoRA (Methods B / C)"),
         box(510, 70, 220, 60, "Decision 1: call score", "s = log p(call) − log p(NO_CALL)", fill="#eef5fd", stroke=SLOT[0]),
         box(510, 170, 220, 60, "Decision 2: tool scores", "per-candidate log p(name | call)", fill="#fef1ea", stroke=SLOT[1]),
         box(790, 70, 170, 60, "threshold τ (dev)", "Method D = this alone"),
         box(790, 170, 170, 60, "argmax over K", "forced choice"),
         box(1010, 120, 150, 60, "NO_CALL or tool", "joint output"),
         arrow(190, 150, 250, 150), arrow(440, 135, 510, 100), arrow(440, 165, 510, 200), arrow(730, 100, 790, 100), arrow(730, 200, 790, 200),
         arrow(960, 100, 1010, 140, "s < τ → NO_CALL"), arrow(960, 200, 1010, 160, "else tool"),
         box(250, 270, 300, 70, "Method A: two models", "call classifier + separate tool selector"),
         box(580, 270, 280, 70, "Method B / C: one model, two signals", "L = L_call(label) + λ·L_select(tool items)"),
         box(890, 270, 270, 70, "Baselines (mandatory)", "S-conv / GRPO + calibration τ (D)"),
         text(20, 380, "Evaluated only at matched call rates (risk–coverage, PR curves) and with forced-choice tool accuracy on tool items; fresh confirmation set (N7 protocol).", 11, INK2)]
    (FIG / "pt_n7_decoupled_architecture.svg").write_text(svg(1180, 400, "".join(b), "proposed decoupled routing architecture"))


def main() -> int:
    O = json.loads((ROOT / "results/PT_N7A_diagnostics.json").read_text())
    fig_call_rate(O)
    fig_transitions(O)
    fig_tool_vs_nocall(O)
    fig_error_k(O)
    fig_architecture()
    print("figures written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
