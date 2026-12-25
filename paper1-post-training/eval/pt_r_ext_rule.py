"""Paper 1 / PT-R4 (D-078): pre-registered continuation rule for the longer GRPO-from-base run (protocol section 4).

  python paper1-post-training/eval/pt_r_ext_rule.py --dir results/pt_runs/r2
Continue C-ext from 400 to 500 only if (1) dev(400) - dev(300) >= +0.5 pp and (2) over steps 301-400: valid-output rate
>= 0.98, NO_CALL output rate in [0.15, 0.85], all losses / gradient norms finite, mean KL per token <= 0.05.
Dev files: <dir>/extR_dev.qC300|qC400.R_name.dev.jsonl (same serving session). Train log: fetched from the node.
Writes <dir>/ext_rule.json, <dir>/ext_go.txt and window/pt_ext_go.txt on the node ("go" / "stop").
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path


def joint(p):
    rows = [json.loads(l) for l in open(p)]
    return sum(r["outcome"] in ("correct_tool", "correct_no_call") for r in rows) / len(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    lp = d / "grpoCx.train_log.jsonl"
    subprocess.run(["scp", "-q", "gpu-node-1:grpo-tool-calling/ckpt/pt/r/grpoCx/train_log.jsonl", str(lp)], check=True, stdin=subprocess.DEVNULL)
    log = [r for r in map(json.loads, open(lp)) if 300 < r["step"] <= 400]
    dv = {s: joint(d / f"extR_dev.qC{s}.R_name.dev.jsonl") for s in (300, 350, 400) if (d / f"extR_dev.qC{s}.R_name.dev.jsonl").exists()}
    gain = dv.get(400, float("nan")) - dv.get(300, float("nan"))
    st = {"steps_logged": len(log),
          "valid_rate_min": min(r["valid_rate"] for r in log) if log else None,
          "valid_rate_mean": sum(r["valid_rate"] for r in log) / len(log) if log else None,
          "nocall_output_rate_mean": sum(r["nocall_output_rate"] for r in log) / len(log) if log else None,
          "kl_per_token_mean": sum(r["kl_per_token"] for r in log) / len(log) if log else None,
          "finite": all(math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]) for r in log)}
    stable = bool(log) and len(log) == 100 and st["valid_rate_mean"] >= 0.98 and 0.15 <= st["nocall_output_rate_mean"] <= 0.85 \
        and st["finite"] and st["kl_per_token_mean"] <= 0.05
    go = stable and gain >= 0.005
    rec = {"rule": "continue to 500 iff dev(400)-dev(300) >= 0.5 pp and stable (protocol section 4)", "dev_joint": dv,
           "gain_400_vs_300_pp": round(100 * gain, 2) if gain == gain else None, "stability": st, "stable": stable,
           "decision": "go" if go else "stop"}
    (d / "ext_rule.json").write_text(json.dumps(rec, indent=1) + "\n")
    (d / "ext_go.txt").write_text(rec["decision"] + "\n")
    subprocess.run(["ssh", "-o", "ConnectTimeout=15", "gpu-node-1", f"echo {rec['decision']} > ~/grpo-tool-calling/window/pt_ext_go.txt"],
                   check=True, stdin=subprocess.DEVNULL)
    print(json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
