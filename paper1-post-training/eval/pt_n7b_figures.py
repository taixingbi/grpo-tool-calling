"""Paper 1 / N7-B / N7-E (D-090): figures from results/PT_N7B_analysis.json and results/PT_N7E_large_k.json (static SVG).

  python paper1-post-training/eval/pt_n7b_figures.py   # -> reports/figures/pt_n7b_*.svg
Same palette and conventions as pt_n7_figures.py (categorical slots in fixed order, direct labels, neutral inks).
"""
from __future__ import annotations

import json
from pathlib import Path

from pt_n7_figures import AXIS, FIG, GRID, INK, INK2, SLOT, axes, svg, text

ROOT = Path(__file__).resolve().parents[2]
SLOTS = SLOT + ["#ee7fac", "#008a17"]
LINES = ["S-conv", "S-ctrl", "S-HN", "G-anchor"]


def legend_lines(series, x, y):
    out = []
    for c, lab in enumerate(series):
        out.append(f'<line x1="{x}" x2="{x + 18}" y1="{y + c * 16}" y2="{y + c * 16}" stroke="{SLOTS[c]}" stroke-width="2"/>')
        out.append(text(x + 24, y + c * 16 + 4, lab, 11, INK2))
    return "".join(out)


def chart(series, fname, title, sub, xl, yl, x0, x1, y0, y1, xt, yt, fx, fy, legend=True):
    L, T, W, H = 80, 70, 500, 340
    sx, sy, b = axes(L, T, W, H, x0, x1, y0, y1, [], yt, xl, yl, fy)
    body = [b]
    for v in xt:
        body.append(text(sx(v), T + H + 18, fx(v), 11, INK2, "middle"))
    for c, (lab, xs, ys) in enumerate(series):
        pts = sorted((x, y) for x, y in zip(xs, ys) if y is not None and x0 <= x <= x1)
        d = " ".join(f"{'M' if j == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for j, (x, y) in enumerate(pts))
        body.append(f'<path d="{d}" fill="none" stroke="{SLOTS[c]}" stroke-width="2"/>')
        for x, y in pts:
            body.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.5" fill="{SLOTS[c]}" stroke="#ffffff" stroke-width="1"/>')
    if legend:
        body.append(legend_lines([s[0] for s in series], L + W + 20, T + 10))
    body.append(text(L, 28, title, 15, INK, weight="bold"))
    body.append(text(L, 48, sub, 11, INK2))
    (FIG / fname).write_text(svg(740, 470, "".join(body), title))


def bars(groups, fname, title, sub, yl, y0, y1, yt, notes=None):
    """groups: list of (label, value, ci or None, colour index, note)"""
    L, T, W, H = 80, 70, 620, 320
    sy = lambda v: T + H - (v - y0) / (y1 - y0) * H  # noqa: E731
    body = []
    for v in yt:
        body.append(f'<line x1="{L}" x2="{L + W}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="{GRID}"/>')
        body.append(text(L - 8, sy(v) + 4, f"{v * 100:.0f}%", 11, INK2, "end"))
    bw = W / len(groups)
    for j, (lab, val, ci, c, note) in enumerate(groups):
        x = L + j * bw + 10
        body.append(f'<rect x="{x:.1f}" y="{sy(val):.1f}" width="{bw - 20:.1f}" height="{sy(y0) - sy(val):.1f}" fill="{SLOTS[c]}" rx="3"/>')
        body.append(text(x + (bw - 20) / 2, sy(val) - 6, f"{val * 100:.1f}", 11, INK, "middle", "bold"))
        for k, part in enumerate(lab.split("\n")):
            body.append(text(x + (bw - 20) / 2, T + H + 16 + 13 * k, part, 10, INK2, "middle"))
        if note:
            body.append(text(x + (bw - 20) / 2, T + H + 16 + 13 * len(lab.split("\n")), note, 10, INK, "middle"))
    body.append(f'<line x1="{L}" x2="{L + W}" y1="{T + H}" y2="{T + H}" stroke="{AXIS}"/>')
    body.append(f'<text x="{L - 50}" y="{T + H / 2}" font-family="Helvetica, Arial, sans-serif" font-size="12" fill="{INK2}" text-anchor="middle" transform="rotate(-90 {L - 50} {T + H / 2})">{yl}</text>')
    body.append(text(L, 28, title, 15, INK, weight="bold"))
    body.append(text(L, 48, sub, 11, INK2))
    if notes:
        body.append(text(L, T + H + 66, notes, 10, INK2))
    (FIG / fname).write_text(svg(740, T + H + 80, "".join(body), title))


def main() -> int:
    A = json.loads((ROOT / "results/PT_N7B_analysis.json").read_text())
    Z = json.loads((ROOT / "results/PT_N7E_large_k.json").read_text())
    pct = lambda v: f"{v * 100:.0f}%"  # noqa: E731
    # 1 matched call rate: joint accuracy at dev-matched call rates
    rates = sorted(A["matched_call_rate"]["matched_grid_dev_rates"], key=float)
    ser = [(m, [A["matched_call_rate"]["matched_grid_dev_rates"][r][m]["call_rate"] for r in rates],
            [A["matched_call_rate"]["matched_grid_dev_rates"][r][m]["joint"] for r in rates]) for m in LINES]
    chart(ser, "pt_n7b_matched_call_rate.svg", "Joint accuracy at matched call rates (N2 eval; thresholds fitted on dev)",
          "Router: call iff first-token score >= tau, tool = the model's forced choice. x = achieved eval call rate.",
          "call rate", "joint accuracy", 0.45, 1.0, 0.55, 0.8, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], [0.6, 0.65, 0.7, 0.75, 0.8], pct, pct)
    # 2 PR curves of Decision 1
    C = A["curves_eval_descriptive"]
    ser = [(f"{m} (AUPRC {A['call_detection'][m]['auprc']:.2f})", [p["call_recall"] for p in C[m]["points"]], [p["call_precision"] for p in C[m]["points"]]) for m in LINES]
    chart(ser, "pt_n7b_call_pr.svg", "Call detection (Decision 1): precision vs recall, N2 eval",
          "Positive = tool item; score = first-token log p_call - log p_nc; precision = called tool items / called items.",
          "call recall (called tool items / tool items)", "call precision", 0.3, 1.0, 0.7, 1.0, [0.3, 0.5, 0.7, 0.9, 1.0], [0.7, 0.8, 0.9, 1.0], pct, pct)
    # 3 risk-coverage
    ser = [(f"{m} (AURC {C[m]['aurc_0.3_1.0']:.3f})", [p["coverage"] for p in C[m]["points"]], [p["selective_risk"] for p in C[m]["points"]]) for m in LINES]
    chart(ser, "pt_n7b_risk_coverage.svg", "Risk-coverage of the joint router, N2 eval",
          "Coverage = call rate; selective risk = (wrong tool + unnecessary call) / calls. Lower is better.",
          "coverage (call rate)", "selective risk", 0.3, 1.0, 0.0, 0.5, [0.3, 0.5, 0.7, 0.9, 1.0], [0.0, 0.1, 0.2, 0.3, 0.4, 0.5], pct, pct)
    # 4 forced-choice accuracy vs K
    ms = ["Base", "S-conv", "S-ctrl", "S-HN", "G-anchor"]
    ser = [(m, [5, 10, 20, 50, 100], [A["forced_choice"][m][f"K{k}"] for k in (5, 10, 20, 50, 100)]) for m in ms]
    import math
    L_ = [(lab, [math.log10(x) for x in xs], ys) for lab, xs, ys in ser]
    chart(L_, "pt_n7b_forced_choice_vs_k.svg", "Forced-choice tool accuracy (Decision 2) vs candidate-set size K",
          "N2 eval tool items, constrained to the K names (NO_CALL impossible). S-conv / S-HN / GRPO within 1 pp up to K = 50.",
          "K (log scale)", "forced-choice accuracy", math.log10(5), 2.0, 0.5, 0.95, [math.log10(k) for k in (5, 10, 20, 50, 100)],
          [0.5, 0.6, 0.7, 0.8, 0.9], lambda v: f"{round(10 ** v)}", pct)
    # 5 calibration vs post-training: greedy vs calibrated joint
    mm = ["Base", "S-conv", "S-ctrl", "S-HN", "S-HN-cur", "G-uni", "G-dyn", "G-anchor"]
    L, T, W, H = 80, 70, 600, 320
    sx_ = lambda j: L + 40 + j * (W - 80) / (len(mm) - 1)  # noqa: E731
    sy_ = lambda v: T + H - (v - 0.45) / (0.8 - 0.45) * H  # noqa: E731
    body = []
    for v in (0.5, 0.6, 0.7, 0.8):
        body.append(f'<line x1="{L}" x2="{L + W}" y1="{sy_(v):.1f}" y2="{sy_(v):.1f}" stroke="{GRID}"/>')
        body.append(text(L - 8, sy_(v) + 4, pct(v), 11, INK2, "end"))
    for j, m in enumerate(mm):
        g, c = A["calibration_only"][m]["greedy_joint"], A["calibration_only"][m]["joint"]
        body.append(f'<line x1="{sx_(j):.1f}" x2="{sx_(j):.1f}" y1="{sy_(g):.1f}" y2="{sy_(c):.1f}" stroke="{AXIS}" stroke-width="2"/>')
        body.append(f'<circle cx="{sx_(j):.1f}" cy="{sy_(g):.1f}" r="5" fill="#ffffff" stroke="{SLOTS[0]}" stroke-width="2"/>')
        body.append(f'<circle cx="{sx_(j):.1f}" cy="{sy_(c):.1f}" r="5" fill="{SLOTS[1]}"/>')
        body.append(text(sx_(j), T + H + 18, m, 10, INK2, "middle"))
        body.append(text(sx_(j) + 8, sy_(c) - 6, f"{c * 100:.1f}", 10, INK))
    body.append(f'<circle cx="{L + W - 170}" cy="{T + 8}" r="5" fill="#ffffff" stroke="{SLOTS[0]}" stroke-width="2"/>' + text(L + W - 160, T + 12, "greedy (as trained)", 11, INK2))
    body.append(f'<circle cx="{L + W - 170}" cy="{T + 26}" r="5" fill="{SLOTS[1]}"/>' + text(L + W - 160, T + 30, "dev-calibrated call threshold", 11, INK2))
    body.append(text(L, 28, "Calibration only vs post-training (N2 eval joint accuracy)", 15, INK, weight="bold"))
    body.append(text(L, 48, "Calibration moves each model +0.0 to +1.6 pp; it cannot lift S-conv / S-ctrl to the hard-negative family (better call ranking).", 11, INK2))
    (FIG / "pt_n7b_calibration_vs_posttraining.svg").write_text(svg(740, T + H + 50, "".join(body), "calibration vs post-training"))
    # 6 combined router accuracy and cost
    CR = A["combined_routers"]
    cal = A["calibration_only"]
    gs = [("S-conv\ngreedy", A["matched_call_rate"]["upward_S-HN_to_S-conv_rate"]["S-conv_greedy"]["joint"], None, 0, "1x"),
          ("S-HN\ngreedy", A["matched_call_rate"]["downward_S-conv_to_S-HN_rate"]["S-HN_greedy"]["joint"], None, 0, "1x"),
          ("S-HN\ncalibrated", cal["S-HN"]["joint"], None, 1, "1x"),
          ("G-anchor calibrated\n(best single, dev)", cal["G-anchor"]["joint"], None, 1, "1x"),
          ("S-HN det. +\nG-anchor chooser (R3)", CR["R3_primary"]["eval"]["joint"], None, 2, "2 models, ~2x"),
          ("S-HN det. +\nS-conv chooser", CR["user_primary"]["eval"]["joint"], None, 2, "2 models, ~2x")]
    r3 = CR["R3_primary"]["delta_vs_best_single_calibrated"]
    bars(gs, "pt_n7b_combined_router.svg", "Combined (decoupled) routers vs single models: joint accuracy and inference cost",
         f"R3: combined - best single = {r3[0] * 100:+.1f} pp [{r3[1][0] * 100:+.1f}, {r3[1][1] * 100:+.1f}] (criterion >= +2 pp, CI > 0): FAILS",
         "joint accuracy (N2 eval)", 0.5, 0.8, [0.5, 0.6, 0.7, 0.8],
         "Cost: a combined router runs two prompt passes (detector + chooser, up to ~2.5k tokens each; ~2 s median each).")
    # 7 semantic confusion and error decomposition across K (forced choice by distractor density; greedy error split)
    Wd = 230
    body = [text(20, 28, "Large-K failure: distractor density and error composition (N2 eval, tool items)", 15, INK, weight="bold"),
            text(20, 48, "Left: forced-choice accuracy by within-K tercile of near distractors (cosine >= 0.70 to the gold). Right: greedy tool-item errors split into call vs choice.", 11, INK2)]
    L0, T0, H0 = 70, 90, 260
    sy0 = lambda v: T0 + H0 - (v - 0.5) / 0.45 * H0  # noqa: E731
    for v in (0.5, 0.6, 0.7, 0.8, 0.9):
        body.append(f'<line x1="{L0}" x2="{L0 + Wd}" y1="{sy0(v):.1f}" y2="{sy0(v):.1f}" stroke="{GRID}"/>')
        body.append(text(L0 - 6, sy0(v) + 4, pct(v), 10, INK2, "end"))
    for c, K in enumerate((20, 50, 100)):
        d = Z["models"]["S-conv"]["within_K"][f"K{K}"]["distractor_density_cos70"]
        ys = [d[t]["acc"] for t in ("t1", "t2", "t3")]
        xs = [L0 + 30 + i * (Wd - 60) / 2 for i in range(3)]
        body.append(f'<path d="{" ".join(f"{chr(77) if i == 0 else chr(76)}{x:.1f},{sy0(y):.1f}" for i, (x, y) in enumerate(zip(xs, ys)))}" fill="none" stroke="{SLOTS[c]}" stroke-width="2"/>')
        for x, y in zip(xs, ys):
            body.append(f'<circle cx="{x:.1f}" cy="{sy0(y):.1f}" r="3.5" fill="{SLOTS[c]}"/>')
        body.append(text(xs[-1] + 6, sy0(ys[-1]) + 4, f"K={K}", 10, INK, "start", "bold"))
    for i, t in enumerate(("few", "mid", "many")):
        body.append(text(L0 + 30 + i * (Wd - 60) / 2, T0 + H0 + 16, t, 10, INK2, "middle"))
    body.append(text(L0 + Wd / 2, T0 + H0 + 32, "near distractors (tercile), S-conv", 10, INK2, "middle"))
    # right: stacked bars per K for S-conv and S-HN
    L1 = 400
    sy1 = lambda v: T0 + H0 - v / 0.45 * H0  # noqa: E731
    for v in (0, 0.1, 0.2, 0.3, 0.4):
        body.append(f'<line x1="{L1}" x2="{L1 + 420}" y1="{sy1(v):.1f}" y2="{sy1(v):.1f}" stroke="{GRID}"/>')
        body.append(text(L1 - 6, sy1(v) + 4, pct(v), 10, INK2, "end"))
    for p, m in enumerate(("S-conv", "S-HN")):
        for j, K in enumerate((5, 10, 20, 50, 100)):
            r = A["R4_by_K"][m][f"K{K}"]
            x = L1 + p * 215 + j * 40 + 8
            mis, wr = r["greedy_missed"], r["greedy_wrong"]
            body.append(f'<rect x="{x}" y="{sy1(mis):.1f}" width="30" height="{sy1(0) - sy1(mis):.1f}" fill="{SLOTS[0]}"/>')
            body.append(f'<rect x="{x}" y="{sy1(mis + wr):.1f}" width="30" height="{max(0, sy1(mis) - sy1(mis + wr) - 2):.1f}" fill="{SLOTS[1]}"/>')
            body.append(text(x + 15, T0 + H0 + 16, f"{K}", 10, INK2, "middle"))
        body.append(text(L1 + p * 215 + 100, T0 - 8, m, 12, INK, "middle", "bold"))
    body.append(f'<rect x="{L1}" y="{T0 + H0 + 28}" width="12" height="12" fill="{SLOTS[0]}"/>' + text(L1 + 18, T0 + H0 + 38, "missed call (Decision 1)", 10, INK2))
    body.append(f'<rect x="{L1 + 190}" y="{T0 + H0 + 28}" width="12" height="12" fill="{SLOTS[1]}"/>' + text(L1 + 208, T0 + H0 + 38, "wrong tool (Decision 2)", 10, INK2))
    (FIG / "pt_n7b_large_k_failure.svg").write_text(svg(860, T0 + H0 + 60, "".join(body), "large-K failure analysis"))
    print("figures written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
