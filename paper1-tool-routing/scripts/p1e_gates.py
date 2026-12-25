"""Paper 1 / P1-E: assemble the published comparison (aggregates only) from the dev and confirm analyses.

  python paper1-tool-routing/scripts/p1e_gates.py  -> results/P1E_comparison.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results/paper1_runs/p1e"


def slim(A):
    keep = {}
    for k in ("split", "set_sizes", "params_dev_fit", "cost_model", "prices_illustrative", "embedding_query_cpu", "E2", "E3", "E3_paired",
              "E5", "latency_single_stream", "native_early_stop_estimate", "regression_p1c", "label_screen", "gates", "frozen_selection_check"):
        if k in A:
            keep[k] = A[k]
    keep["E1"] = {"methods": A["E1"]["methods"], "calibration": A["E1"]["calibration"], "pr_curves": A["E1"]["pr_curves"]}
    E4 = A["E4"]
    keep["E4"] = {"core": {k: v for k, v in E4.get("core", {}).items()}, "scale": E4.get("scale", {})}
    return keep


def main() -> int:
    F = json.loads((ROOT / "results/P1E_protocol_freeze.json").read_text())
    out = {"decision_records": ["D-069", "D-070", "D-071"], "freeze": {k: F[k] for k in ("frozen_utc", "data", "analysis_code_sha256", "selected",
                                                                                     "selection_rules", "gates", "statistics", "notes")},
           "dev": slim(json.loads((RUNS / "analysis_dev.json").read_text()))}
    cp = RUNS / "analysis_confirm.json"
    if cp.exists():
        out["confirm"] = slim(json.loads(cp.read_text()))
    (ROOT / "results/P1E_comparison.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print("wrote results/P1E_comparison.json", "with confirm" if "confirm" in out else "dev only")
    return 0


if __name__ == "__main__":
    sys.exit(main())
