"""Paper 1 final confirmation (D-095): forest plot of the registered primary contrasts -> reports/figures/confirm2_primary.svg"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-post-training/eval"))
from pt_n7_figures import AXIS, FIG, GRID, INK, INK2, SLOT, svg, text  # noqa: E402

LAB = ["C1 original SFT − base 1.5B", "C2 calibrated hard-neg. SFT − calibrated orig. SFT", "C3 anchoring GRPO − its SFT start",
       "C4 original SFT − Qwen 7B", "C5 original SFT − Kimi K3.1"]


def main():
    a = json.load(open(ROOT / "results/PT_confirm2_analysis.json"))
    P = a["primary"]
    L, T, W = 330, 96, 420
    H = 40 * len(P)
    lo, hi = -10, 20
    sx = lambda v: L + (v - lo) / (hi - lo) * W  # noqa: E731
    b = [text(20, 28, "Final confirmation (confirm2): registered primary contrasts", 15, INK, weight="bold"),
         text(20, 48, f"Joint routing accuracy difference (pp), {a['eligible_items']} eligible items / {a['eligible_requests']} requests; "
              "95% request-clustered bootstrap CI; Holm over C1–C5.", 11, INK2),
         text(20, 66, "Filled: rejected after Holm (α = 0.05). Open: not rejected.", 11, INK2)]
    for v in range(lo, hi + 1, 5):
        b.append(f'<line x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{T - 8}" y2="{T + H}" stroke="{GRID if v else AXIS}" stroke-width="{1 if v else 1.5}"/>')
        b.append(text(sx(v), T + H + 16, f"{v:+d}" if v else "0", 11, INK2, "middle"))
    for k, p in enumerate(P):
        y = T + 40 * k + 14
        b.append(text(L - 10, y, LAB[k], 11, INK, "end"))
        b.append(text(L - 10, y + 14, f"{p['diff_pp']:+.1f} [{p['ci95_pp'][0]:+.1f}, {p['ci95_pp'][1]:+.1f}]", 10, INK2, "end"))
        b.append(f'<line x1="{sx(p["ci95_pp"][0]):.1f}" x2="{sx(p["ci95_pp"][1]):.1f}" y1="{y}" y2="{y}" stroke="{SLOT[0]}" stroke-width="2"/>')
        fill = SLOT[0] if p["holm_reject_at_0.05"] else "#ffffff"
        b.append(f'<circle cx="{sx(p["diff_pp"]):.1f}" cy="{y}" r="6" fill="{fill}" stroke="{SLOT[0]}" stroke-width="2"/>')
    b.append(text(L + W / 2, T + H + 38, "difference in joint routing accuracy (pp)", 12, INK2, "middle"))
    (FIG / "confirm2_primary.svg").write_text(svg(L + W + 40, T + H + 56, "".join(b), "confirm2 primary contrasts"))
    print("figure written")


if __name__ == "__main__":
    main()
