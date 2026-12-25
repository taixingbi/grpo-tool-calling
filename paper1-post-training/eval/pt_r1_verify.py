"""Paper 1 / PT-R1 (D-078): integrity check before the replication session (CPU + read-only ssh to gpu-node-1).

  python paper1-post-training/eval/pt_r1_verify.py      # writes results/PT_R1_integrity.json
Checks
  1. data: every frozen split / training input on disk (workstation AND node) matches pt_bench.json, pt_train_inputs.json
     and PT_protocol_freeze.json; the confirm split matches pt_confirm.json;
  2. sealed test outputs: every file listed in the freeze still has its sha256;
  3. checkpoints: every adapter / merged model served in windows 1-3 still has the sha256 the serve job recorded;
  4. analysis reproduction: pt_analyze.py --split test is re-run (deterministic bootstrap, seed 0) and its output must be
     identical to the published results/PT_comparison.json["test"]; the original analysis file is restored byte-for-byte.
"""
from __future__ import annotations

import glob
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "results/pt_runs/w1"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def node_sha(paths):
    cmd = "cd ~/grpo-tool-calling && sha256sum " + " ".join(paths)
    r = subprocess.run(["ssh", "-o", "ConnectTimeout=15", "gpu-node-1", cmd], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    return {l.split()[1]: l.split()[0] for l in r.stdout.splitlines() if len(l.split()) == 2}


def main() -> int:
    R = {"decision": "D-078", "ok": True, "checks": {}}

    def check(name, ok, detail):
        R["checks"][name] = {"ok": bool(ok), **detail}
        R["ok"] &= bool(ok)
        print(("OK  " if ok else "FAIL"), name, json.dumps(detail)[:200])
    bench = json.loads((ROOT / "data/manifests/derived/pt_bench.json").read_text())["files"]
    F = json.loads((ROOT / "results/PT_protocol_freeze.json").read_text())
    tin = json.loads((ROOT / "data/manifests/derived/pt_train_inputs.json").read_text())["R_name"]["sha256"]
    conf = json.loads((ROOT / "data/manifests/derived/pt_confirm.json").read_text())["file"]
    want = {f"data/processed/pt/{s}.jsonl": v["sha256"] for s, v in bench.items()}
    assert all(F["data"][s] == v["sha256"] for s, v in bench.items())
    want["data/processed/pt/sft_R_name.train.jsonl.gz"] = tin["sft"]
    want["data/processed/pt/grpo_R_name.jsonl"] = tin["grpo"]
    local = {p: sha(ROOT / p) for p in want}
    check("data_workstation", local == want, {"files": len(want)})
    nd = node_sha(list(want))
    check("data_node", all(nd.get(p) == h for p, h in want.items() if "processed/pt/sft_" in p or "grpo_" in p),
          {"checked": [p for p in want if "sft_" in p or "grpo_" in p], "node_has_eval_splits": sorted(p for p in want if p in nd)})
    check("confirm_split", sha(ROOT / conf["path"]) == conf["sha256"], {"sha256": conf["sha256"][:16], "n": conf["n"]})
    bad = [n for n, v in F["sealed"].items() if sha(W / "sealed" / n) != v["sha256"]]
    bad += [n for n, v in F["sealed_7b"].items() if sha(ROOT / "results/pt_runs/shared7b/sealed" / n) != v["sha256"]]
    check("sealed_test_outputs", not bad, {"files": len(F["sealed"]) + len(F["sealed_7b"]), "changed": bad})
    rec = {}
    for f in glob.glob(str(ROOT / "results/pt_runs/w*/serve_*_sha256")):
        name = Path(f).name
        if not any(name.startswith(f"serve_{s}.") for s in ("sftsrv", "srvC", "srvCx", "srvD", "srvD2", "srvS", "base")):
            continue
        for l in open(f):
            if len(l.split()) == 2:
                rec[l.split()[1]] = l.split()[0]
    nd = node_sha(sorted(rec))
    diff = {p: (h[:12], nd.get(p, "missing")[:12]) for p, h in rec.items() if nd.get(p) != h}
    check("checkpoints_node", not diff, {"files": len(rec), "mismatch": diff})
    # analysis reproduction (restores the original file afterwards)
    orig = W / "analysis_test.json"
    keep = orig.read_bytes()
    try:
        subprocess.run([sys.executable, "-I", str(ROOT / "paper1-post-training/eval/pt_analyze.py"), "--split", "test"], check=True,
                       capture_output=True)
        new = json.loads(orig.read_text())
    finally:
        orig.write_bytes(keep)
    pub = json.loads((ROOT / "results/PT_comparison.json").read_text())["test"]
    same = new == pub
    check("analysis_reproduced", same, {"primary_joint": {k: round(v["primary"]["joint_accuracy"], 4) for k, v in new["arms"].items()
                                                         if k in ("A_base", "B_sft", "C_grpo", "D_sft_grpo")}})
    (ROOT / "results/PT_R1_integrity.json").write_text(json.dumps(R, indent=1) + "\n")
    print("ALL OK" if R["ok"] else "INTEGRITY FAILURE")
    return 0 if R["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
