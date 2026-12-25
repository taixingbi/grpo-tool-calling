"""Paper 1 / N3 (D-086): figures from results/PT_N_comparison.json (SVG, no deps).
  python paper1-post-training/eval/pt_n_figures.py
GRPO figures (GRPO vs start, reward-signal distribution) are not produced: the N4 GRPO arms did not run (OOM).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
from routing.svgplot import plot  # noqa: E402

FIG = ROOT / "reports/figures"
d = json.loads((ROOT / "results/PT_N_comparison.json").read_text())
ev = d["n2_eval"]
arms = [a for a in ("Base", "S-conv", "G-conv", "S-ctrl", "S-HN", "S-HN-cur") if a in ev]
tr = ["seen_tool", "unseen_tool", "unseen_family", "nocall"]
plot([{"label": a, "x": list(range(len(tr))), "y": [ev[a][t] for t in tr], "mode": "both"} for a in arms], FIG / "pt_n_tracks.svg",
     "N2 sealed eval by track (0 seen, 1 unseen tools, 2 held-out families, 3 NO_CALL with plausible tools)", "track", "accuracy",
     xlim=(-0.3, 3.3), ylim=(0.0, 1.0))
mets = [("correct_tool_accuracy", "tool acc."), ("wrong_tool_rate", "wrong tool"), ("false_negative_call_rate", "missed call"),
        ("no_call_accuracy", "NO_CALL acc.")]
plot([{"label": a, "x": list(range(len(mets))), "y": [ev[a]["all"][m] for m, _ in mets], "mode": "both"} for a in ("S-ctrl", "S-HN", "S-conv")],
     FIG / "pt_n_hn_vs_ctrl.svg", "Hard-negative SFT vs matched control (0 tool accuracy, 1 wrong-tool rate, 2 missed-call rate, 3 NO_CALL accuracy)",
     "metric", "rate", xlim=(-0.3, 3.3), ylim=(0.0, 1.0))
nm = d["n2_eval_near_miss"]
plot([{"label": a, "x": [5, 20, 100], "y": [nm[a][f"K{K}"]["n_wrong_tool"] / 450 for K in (5, 20, 100)], "mode": "both"} for a in arms],
     FIG / "pt_n_wrong_tool_by_k.svg", "Wrong-tool errors per tool item by K (N2 eval; 450 tool items per K)", "K (log scale)", "wrong-tool rate", xlog=True, ylim=(0, 0.4))
tc = d["training"]
pts = [("S-ctrl", "SFT ctrl"), ("S-HN", "SFT hn"), ("S-HN-cur", "SFT cur")]
plot([{"label": a, "x": [tc[k]["train_s"] / 3600], "y": [ev[a]["all"]["joint_accuracy"]], "mode": "scatter", "text": [a]} for a, k in pts if k in tc],
     FIG / "pt_n_acc_vs_gpu_time.svg", "N2 sealed eval joint accuracy vs SFT training GPU hours (RTX 3090)", "training GPU hours", "joint accuracy", ylim=(0.4, 0.8))
print("ok")
