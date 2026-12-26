"""Paper 1 UTRB (D-094): publication figures from results/UTRB_{comparison,efficiency}.json -> reports/figures/utrb_*.svg

Static SVG on a light surface. Palette: the dataviz reference instance (categorical slots 1-4 in fixed order, assigned by
method FAMILY, never by rank; neutral inks; grey for context lines). Identity is carried by direct labels and legends.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-post-training/eval"))
from pt_n7_figures import AXIS, FIG, GRID, INK, INK2, SLOT, axes, svg, text  # noqa: E402

FAM = {"traditional": 0, "base": 1, "frontier": 1, "pt": 2, "n": 3}
FAMNAME = ["Retrieval / traditional", "Base and frontier models", "PT-era post-trained 1.5B", "N-phase post-trained / derived 1.5B"]
SHORT = {"random_uniform": "Random (uniform)", "random_prior": "Random (prior)", "keyword": "Keyword", "bm25": "BM25", "bge_m3": "bge-m3",
         "supervised_lr": "Supervised LR", "supervised_lr_emb": "Supervised LR + emb.", "qwen15_base": "Qwen 1.5B base", "qwen7b_base": "Qwen 7B base",
         "kimi_k31": "Kimi K3.1", "sft_orig": "Original SFT s42", "sft_orig_s43": "Original SFT s43", "sft_orig_s44": "Original SFT s44",
         "grpo_orig": "GRPO s42", "grpo_orig_s43": "GRPO s43", "grpo_orig_s44": "GRPO s44", "sft_then_grpo": "SFT → GRPO",
         "grpo_filtered": "Filtered GRPO", "grpo_extended": "Extended GRPO", "sft_ctrl": "Control SFT", "sft_hn": "Hard-negative SFT",
         "sft_hn_merged": "Hard-neg. SFT merged", "sft_cur": "Curriculum SFT", "grpo_uni": "Uniform GRPO", "grpo_dyn": "Dynamic GRPO",
         "grpo_anc": "Anchoring GRPO", "cal_sft_orig": "Calibrated orig. SFT", "cal_sft_hn": "Calibrated hard-neg. SFT",
         "router_hn_anc": "Router HN + anchor", "router_hn_sftorig": "Router HN + orig. SFT"}


def fam(m):
    if m in ("random_uniform", "random_prior", "keyword", "bm25", "bge_m3", "supervised_lr", "supervised_lr_emb"):
        return 0
    if m in ("qwen15_base", "qwen7b_base", "kimi_k31"):
        return 1
    if m.startswith(("sft_orig", "grpo_orig")) or m in ("sft_then_grpo", "grpo_filtered", "grpo_extended"):
        return 2
    return 3


def legend(x, y, items):
    """one horizontal row of swatches + labels"""
    b, cx = [], x
    for lab, col in items:
        b.append(f'<rect x="{cx}" y="{y - 9}" width="12" height="12" rx="2" fill="{col}"/>')
        b.append(text(cx + 18, y + 1, lab, 11, INK))
        cx += 30 + 6.4 * len(lab)
    return "".join(b)


def hbars(order, vals, title, sub, xl, fname, x1=100, extra=None):
    L, T, W = 210, 100, 520
    H = 18 * len(order)
    sx = lambda v: L + v / x1 * W  # noqa: E731
    b = [text(20, 28, title, 15, INK, weight="bold"), text(20, 48, sub, 11, INK2)]
    for v in range(0, int(x1) + 1, 20):
        b.append(f'<line x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{T - 6}" y2="{T + H}" stroke="{GRID}"/>')
        b.append(text(sx(v), T + H + 16, f"{v}", 11, INK2, "middle"))
    for k, m in enumerate(order):
        y = T + 18 * k
        v = vals[m]
        b.append(text(L - 8, y + 9, SHORT.get(m, m), 11, INK, "end"))
        b.append(f'<rect x="{L}" y="{y + 2}" width="{max(1, sx(v) - L - 2):.1f}" height="12" rx="3" fill="{SLOT[fam(m)]}"/>')
        if extra and sx(v) - L > 40:
            b.append(text(sx(v) - 6, y + 12, f"{v:.1f}", 10, "#ffffff", "end", "bold"))
        else:
            b.append(text(sx(v) + 4, y + 12, f"{v:.1f}", 10, INK2))
        if extra and m in extra:
            b.append(f'<circle cx="{sx(extra[m]):.1f}" cy="{y + 8}" r="4" fill="#ffffff" stroke="{INK}" stroke-width="1.5"/>')
    b.append(text(L + W / 2, T + H + 36, xl, 12, INK2, "middle"))
    used = sorted({fam(m) for m in order})
    b.append(legend(20, 72, [(FAMNAME[f], SLOT[f]) for f in used]))
    (FIG / fname).write_text(svg(L + W + 60, T + H + 56, "".join(b), title))


def main():
    C = json.load(open(ROOT / "results/UTRB_comparison.json"))
    Ef = json.load(open(ROOT / "results/UTRB_efficiency.json"))["methods"]
    J, Fo = C["joint"], C["forced"]
    d = C["denominators"]
    order = sorted(J, key=lambda m: -J[m]["overall"])
    hbars(order, {m: J[m]["overall"] for m in order}, "Joint routing accuracy on UTRB-v1 (identical 2,840 items)",
          f"Overall = correct tool or correct NO_CALL / {d['overall']} items. Single seed per bar (seeds 43 / 44 shown as their own bars). Development-era benchmark.",
          "overall accuracy (%)", "utrb_overall_accuracy.svg")
    fo = sorted(Fo, key=lambda m: -Fo[m]["forced_choice"])
    hbars(fo, {m: Fo[m]["forced_choice"] for m in fo}, "Forced-choice tool discrimination on UTRB-v1 (2,105 tool items)",
          "Bar: forced choice among the candidates (no NO_CALL). Open circle: unambiguous high-density items (n = %d). Retrieval: argmax score." % d["unambiguous_high_density"],
          "forced-choice accuracy (%)", "utrb_forced_choice.svg", extra={m: Fo[m]["unambiguous_high_density"] for m in fo})
    # accuracy vs K
    Ks = [5, 10, 20, 50, 100]
    L, T, W, H = 80, 80, 560, 330
    xs = {K: L + i * W / 4 for i, K in enumerate(Ks)}
    sy = lambda v: T + H - v / 100 * H  # noqa: E731
    b = [text(20, 28, "Joint routing accuracy by candidate-set size (UTRB-v1; same 568 requests at every K)", 15, INK, weight="bold"),
         text(20, 48, "Coloured: highlighted methods; grey: every other method with complete predictions. Overall accuracy per K (568 items each).", 11, INK2)]
    for v in range(0, 101, 20):
        b.append(f'<line x1="{L}" x2="{L + W}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="{GRID}"/>')
        b.append(text(L - 8, sy(v) + 4, v, 11, INK2, "end"))
    for K in Ks:
        b.append(text(xs[K], T + H + 18, K, 11, INK2, "middle"))
    b.append(text(L + W / 2, T + H + 40, "candidate-set size K", 12, INK2, "middle"))
    hi = [m for m in ("sft_orig", "grpo_anc", "qwen7b_base", "kimi_k31") if m in J]
    hi_col = {m: SLOT[i] for i, m in enumerate(hi)}
    for m in J:
        if m in hi:
            continue
        pts = " ".join(f"{'M' if i == 0 else 'L'}{xs[K]:.1f},{sy(J[m][f'k{K}']):.1f}" for i, K in enumerate(Ks))
        b.append(f'<path d="{pts}" fill="none" stroke="{AXIS}" stroke-width="1"/>')
    ends = []
    for m in hi:
        pts = " ".join(f"{'M' if i == 0 else 'L'}{xs[K]:.1f},{sy(J[m][f'k{K}']):.1f}" for i, K in enumerate(Ks))
        b.append(f'<path d="{pts}" fill="none" stroke="{hi_col[m]}" stroke-width="2"/>')
        for K in Ks:
            b.append(f'<circle cx="{xs[K]:.1f}" cy="{sy(J[m][f"k{K}"]):.1f}" r="4" fill="{hi_col[m]}" stroke="#ffffff" stroke-width="2"/>')
        ends.append([sy(J[m]["k100"]), m])
    ends.sort()
    for k in range(1, len(ends)):
        if ends[k][0] - ends[k - 1][0] < 14:
            ends[k][0] = ends[k - 1][0] + 14
    for y, m in ends:
        b.append(text(L + W + 10, y + 4, f"{SHORT[m]} {J[m]['k100']:.1f}", 11, INK))
    (FIG / "utrb_accuracy_vs_k.svg").write_text(svg(L + W + 200, T + H + 60, "".join(b), "accuracy vs candidate-set size"))
    # NO_CALL vs correct tool
    L, T, W, H = 80, 96, 520, 380
    sx, sy, b0 = axes(L, T, W, H, 0, 100, 40, 100, list(range(0, 101, 20)), list(range(40, 101, 10)), "NO_CALL accuracy (%; 735 items)",
                      "correct-tool rate (%; 2,105 tool items)")
    b = [b0, text(20, 28, "NO_CALL vs tool selection (joint routing, UTRB-v1)", 15, INK, weight="bold"),
         text(20, 48, "Each dot is a method on identical items. Up = picks the right tool more often; right = abstains correctly more often.", 11, INK2)]
    lab = []
    for m, r in J.items():
        x, y = sx(r["no_call"]), sy(r["correct_tool"])
        b.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{SLOT[fam(m)]}" stroke="#ffffff" stroke-width="2"/>')
        if m in ("bm25", "qwen15_base", "sft_orig", "sft_hn", "grpo_anc", "qwen7b_base", "kimi_k31", "cal_sft_orig", "sft_cur", "bge_m3"):
            lab.append((y, x, m))
    lab.sort()
    last = -99
    for y, x, m in lab:
        yy = max(y, last + 13)
        if abs(yy - y) > 3:
            b.append(f'<line x1="{x + 5:.1f}" y1="{y:.1f}" x2="{x + 14:.1f}" y2="{yy:.1f}" stroke="{AXIS}" stroke-width="1"/>')
        b.append(text(x + 16 if abs(yy - y) > 3 else x + 8, yy + 4, SHORT[m], 10, INK))
        last = yy
    b.append(legend(20, 66, [(FAMNAME[f], SLOT[f]) for f in range(4)]))
    (FIG / "utrb_nocall_vs_tool.svg").write_text(svg(L + W + 160, T + H + 60, "".join(b), "NO_CALL vs tool selection"))
    # density and ambiguity: within-K high - low density tercile, all vs unambiguous
    Dn = C["forced_density_association_within_k_pp"]
    ms = [m for m in ("qwen15_base", "bm25", "sft_orig", "sft_hn", "grpo_anc", "qwen7b_base") if m in Dn]
    L, T, W = 230, 96, 420
    H = 34 * len(ms)
    sx = lambda v: L + (v + 30) / 30 * W  # noqa: E731
    b = [text(20, 28, "Distractor density vs forced-choice errors, before and after removing ambiguous items", 15, INK, weight="bold"),
         text(20, 48, "Accuracy difference, top minus bottom density tercile within each K (item-weighted mean over K). Kimi: no forced choice.", 11, INK2)]
    for v in range(-30, 1, 5):
        b.append(f'<line x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{T - 6}" y2="{T + H}" stroke="{GRID}"/>')
        b.append(text(sx(v), T + H + 16, v, 11, INK2, "middle"))
    for k, m in enumerate(ms):
        y = T + 34 * k
        b.append(text(L - 8, y + 14, SHORT[m], 11, INK, "end"))
        for j, (key, col) in enumerate((("all", SLOT[1]), ("unambiguous", SLOT[0]))):
            v = Dn[m][key]
            x0, x1_ = sorted((sx(0), sx(v)))
            b.append(f'<rect x="{x0:.1f}" y="{y + 2 + 13 * j}" width="{max(1, x1_ - x0):.1f}" height="11" rx="3" fill="{col}"/>')
            b.append(text(x0 - 4, y + 12 + 13 * j, f"{v:+.1f}", 10, INK2, "end"))
    b.append(text(L + W / 2, T + H + 36, "high − low density tercile (pp, forced choice)", 12, INK2, "middle"))
    b.append(legend(20, 66, [("all tool items (2,105)", SLOT[1]), ("unflagged, not lexically ambiguous", SLOT[0])]))
    (FIG / "utrb_density_ambiguity.svg").write_text(svg(L + W + 80, T + H + 56, "".join(b), "density and ambiguity"))
    # accuracy vs latency / cost (log x)
    for key, fname, xl, title, sub in (
            ("lat", "utrb_accuracy_vs_latency.svg", "p50 latency per routing decision (s, log scale)", "Accuracy vs latency (UTRB-v1)",
             "Measured in different environments: local vLLM on one RTX 3090 (48 workers), shared 7B service, Bedrock (concurrency 4), CPU (one core). Not hardware-normalised."),
            ("cost", "utrb_accuracy_vs_cost.svg", "estimated cost per 1,000 decisions (USD, log scale)", "Accuracy vs estimated cost (UTRB-v1)",
             "Estimates: local = PT-F4 formula ($0.50 / GPU-h at 30% utilisation); Kimi = measured tokens x Kimi K3 list price (proxy, not billing). CPU routers (≈ $0) cannot appear on a log axis.")):
        pts = []
        for m, r in J.items():
            e = Ef.get(m, {})
            v = (e.get("latency_s") or {}).get("p50") if key == "lat" else e.get("cost_per_1k_usd_est")
            if v and v > 0:
                pts.append((m, v, r["overall"]))
        if not pts:
            continue
        lo, hi_ = math.floor(math.log10(min(p[1] for p in pts))), math.ceil(math.log10(max(p[1] for p in pts)))
        L, T, W, H = 80, 100, 520, 360
        sxl = lambda v: L + (math.log10(v) - lo) / (hi_ - lo) * W  # noqa: E731
        syl = lambda v: T + H - (v - 20) / 80 * H  # noqa: E731
        b = [text(20, 28, title, 15, INK, weight="bold"), text(20, 48, sub, 10, INK2)]
        for v in range(20, 101, 20):
            b.append(f'<line x1="{L}" x2="{L + W}" y1="{syl(v):.1f}" y2="{syl(v):.1f}" stroke="{GRID}"/>')
            b.append(text(L - 8, syl(v) + 4, v, 11, INK2, "end"))
        for e_ in range(lo, hi_ + 1):
            b.append(text(sxl(10 ** e_), T + H + 18, f"1e{e_}", 11, INK2, "middle"))
        b.append(text(L + W / 2, T + H + 40, xl, 12, INK2, "middle"))
        b.append(text(L - 46, T - 12, "overall accuracy (%)", 11, INK2))
        lab = []
        for m, v, acc in pts:
            b.append(f'<circle cx="{sxl(v):.1f}" cy="{syl(acc):.1f}" r="5" fill="{SLOT[fam(m)]}" stroke="#ffffff" stroke-width="2"/>')
            if m in ("bm25", "bge_m3", "qwen15_base", "sft_orig", "grpo_anc", "sft_hn", "qwen7b_base", "kimi_k31"):
                lab.append((syl(acc), sxl(v), m))
        lab.sort()
        last = -99
        for y, x, m in lab:
            yy = max(y, last + 13)
            if abs(yy - y) > 3:
                b.append(f'<line x1="{x + 5:.1f}" y1="{y:.1f}" x2="{x + 14:.1f}" y2="{yy:.1f}" stroke="{AXIS}" stroke-width="1"/>')
            b.append(text(x + 16 if abs(yy - y) > 3 else x + 8, yy + 4, SHORT[m], 10, INK))
            last = yy
        b.append(legend(20, 66, [(FAMNAME[f], SLOT[f]) for f in range(4)]))
        (FIG / fname).write_text(svg(L + W + 160, T + H + 60, "".join(b), title))
    print("figures written")


if __name__ == "__main__":
    main()
