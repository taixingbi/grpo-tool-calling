"""Write the P4-E final-window plan (run once, after dev selection).
  python scripts/p4e_make_final_plan.py --full e2=ckpt/E2/merged s20w=ckpt/p4e/S20w/merged \
      --env-only base=base d020=ckpt/p4/D/step020/merged e=ckpt/p4/E_execsft/merged f030=ckpt/p4/F/step030/merged
'full' models: BFCL single-turn dev (offline), then served for dev + confirmatory rollouts, the general suite and
BFCL multi-turn. 'env-only' models (frozen Phase 4 checkpoints): served for dev + confirmatory rollouts only."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def kv(xs):
    return [tuple(x.split("=", 1)) for x in xs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", nargs="+", required=True)
    ap.add_argument("--env-only", nargs="*", default=[])
    ap.add_argument("--watch", default="")
    a = ap.parse_args()
    full, envo = kv(a.full), kv(a.env_only)
    req = ["prompts/p1_prompts_native.jsonl", "scripts/gpu/generate_vllm.py", "scripts/gpu/serve_model.sh"]
    req += [f"{p}/model.safetensors" for _, p in full + envo if p != "base"]
    L = ["# Phase 4-E final window (run once, D-052): selected checkpoints + frozen references on the confirmatory set,",
         "# dev, general suite, BFCL single-turn dev (offline) and BFCL multi-turn.",
         "# requires: " + " ".join(req)]
    for m, p in full:
        mod = "" if p == "base" else f" --model {p}"
        L.append(f"p4e_w4_bfclst_{m}|900|.venv-gpu/bin/python scripts/gpu/generate_vllm.py --prompts prompts/p1_prompts_native.jsonl --out runs/p4e_w4_bfclst_{m}.jsonl --select dev{mod}")
    for m, p in full + envo:
        L.append(f"p4e_w4_serve_{m}|2400|bash scripts/gpu/serve_model.sh {m} {p}")
    (ROOT / "scripts/gpu/plans/p4e_w4_final.plan").write_text("\n".join(L) + "\n")
    J = ["# model|command (workstation): P4-E final evaluation, once"]
    for m, _ in full + envo:
        o = f"results/p4e_runs/w4/{m}"
        J += [f"{m}|.venv/bin/python -I scripts/p3_rollout.py --tasks data/processed/p3/tasks_full.jsonl --splits dev --model {m} --out {o}_dev.jsonl",
              f"{m}|.venv/bin/python -I scripts/p3_rollout.py --tasks data/processed/p4e/confirm_tasks.jsonl --model {m} --out {o}_confirm.jsonl"]
        if (m, _) in full:
            J += [f"{m}|.venv/bin/python -I scripts/p3_generate.py data/processed/p3/general_prompts.jsonl {o}_general.jsonl --model {m}",
                  f"{m}|.venv/bin/python -I scripts/p3_bfcl_multiturn.py --model {m} --out {o}_bfcl_mt.jsonl"]
    (ROOT / "scripts/gpu/plans/p4e_w4_jobs.txt").write_text("\n".join(J) + "\n")
    print(" ".join(m for m, _ in full + envo))


if __name__ == "__main__":
    main()
