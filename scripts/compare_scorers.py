"""Compare the custom scorer with the official BFCL scorer on the same completions.

Runs the official scorer (in .venv-bfcl, via subprocess) and the custom scorer in both parse
modes, then writes agreement statistics and every disagreement.

Input JSONL rows need: id (BFCL id), category, completion; optional suite_id, variant,
finish_reason.

Usage: python -I scripts/compare_scorers.py IN.jsonl OUT_PREFIX
  -> OUT_PREFIX.official.jsonl, OUT_PREFIX.agreement.json, OUT_PREFIX.disagreements.jsonl
"""
from __future__ import annotations

import collections
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dataset_audit import load_bfcl  # noqa: E402
from src.evaluation.scorer import score_bfcl  # noqa: E402

BFCL_PY = ROOT / ".venv-bfcl" / "bin" / "python"


def run_official(inp: Path, out: Path) -> dict[int, dict]:
    subprocess.run([str(BFCL_PY), "-I", str(ROOT / "scripts/official_bfcl_score.py"), str(inp), str(out),
                    "--verify-data"], check=True)
    return {i: json.loads(l) for i, l in enumerate(out.read_text().splitlines())}


def main() -> int:
    inp, prefix = Path(sys.argv[1]), sys.argv[2]
    rows = [json.loads(l) for l in inp.read_text().splitlines() if l.strip()]
    official = run_official(inp, Path(prefix + ".official.jsonl"))
    samples = {s["metadata"]["original_id"]: s for s in load_bfcl()[0]}
    stats = {m: collections.Counter() for m in ("lenient", "bfcl")}
    by_var = {m: collections.defaultdict(collections.Counter) for m in stats}
    by_cat = {m: collections.defaultdict(collections.Counter) for m in stats}
    intended = collections.Counter()
    dis = []
    for i, r in enumerate(rows):
        off = official[i]
        assert off["id"] == r["id"]
        s = samples[r["id"]]
        var = r.get("variant", "model")
        if r.get("intended_valid") is not None:
            intended["n"] += 1
            intended["official_matches_intent"] += off["valid"] == r["intended_valid"]
        for mode in stats:
            cu = score_bfcl(s, r["completion"], r.get("finish_reason"), parse_mode=mode)
            agree = cu["correct"] == off["valid"]
            for d in (stats[mode], by_var[mode][var], by_cat[mode][r["category"]]):
                d["n"] += 1
                d["agree"] += agree
                d["custom_true_official_false"] += cu["correct"] and not off["valid"]
                d["custom_false_official_true"] += (not cu["correct"]) and off["valid"]
            if not agree:
                dis.append({"mode": mode, "id": r["id"], "category": r["category"], "variant": var,
                            "custom": cu["correct"], "official": off["valid"],
                            "official_error_type": off["error_type"], "official_error": off["error"],
                            "custom_flags": cu["error_flags"], "parse_flags": cu["parse_flags"],
                            "completion": r["completion"][:600]})

    def rate(c):
        return {"n": c["n"], "agreement": round(c["agree"] / max(1, c["n"]), 5),
                "custom_true_official_false": c["custom_true_official_false"],
                "custom_false_official_true": c["custom_false_official_true"]}

    out = {"input": str(inp.relative_to(ROOT)) if inp.is_relative_to(ROOT) else str(inp),
           "modes": {m: {"overall": rate(stats[m]),
                         "by_variant": {v: rate(c) for v, c in sorted(by_var[m].items())},
                         "by_category": {k: rate(c) for k, c in sorted(by_cat[m].items())}} for m in stats},
           "official_vs_intended": dict(intended)}
    Path(prefix + ".agreement.json").write_text(json.dumps(out, indent=2) + "\n")
    with open(prefix + ".disagreements.jsonl", "w") as f:
        for d in dis:
            f.write(json.dumps(d) + "\n")
    for m in stats:
        print(m, rate(stats[m]))
    print("official matches generator intent:", dict(intended))
    return 0


if __name__ == "__main__":
    sys.exit(main())
