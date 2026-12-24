"""Write the P4-E window-2 plan (GRPO smoke + pilot from the D-052-selected start, merges, dev serving).
  python scripts/p4e_make_w2_plan.py --init ckpt/p4e/S20/merged --tag s20
Smoke: 5 steps at the config LR (5e-6). Pilot LR (D-052): 2e-5 if the smoke's KL/token at step 5 < 1e-3, else 5e-6.
Pilot: 30 steps, saved every 10, stop rule at step 15. Missing checkpoints (early stop) are skipped with a
window/skip_<model> marker that the workstation driver honours."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    G = "ckpt/p4e/G"
    req = ["configs/p4e_grpo.yaml", "src/training/grpo_train.py", "src/rewards/grpo_reward.py", "src/training/grpo/episode.py",
           "src/training/grpo/loss.py", "data/processed/p4/grpo_pool.jsonl", f"{a.init}/model.safetensors", "scripts/gpu/merge_lora.py",
           "scripts/gpu/serve_model.sh"]
    lr_rule = ("LR=$(.venv-gpu/bin/python -c \"import json;r=[json.loads(l) for l in open('" + G + "_smoke/train_log.jsonl')];"
               "k=r[-1]['kl_per_token'];print('0.00002' if k<1e-3 else '0.000005')\"); echo pilot_lr=$LR; ")
    lines = [f"# Phase 4-E window 2: GRPO (R4) from {a.init} ({a.tag}); smoke 5 steps at 5e-6, pilot 30 steps (LR by the D-052",
             "# smoke-KL rule, stop rule at step 15), merge saved steps, serve each for dev selection.",
             "# requires: " + " ".join(req),
             f"p4e_w2_smoke|1500|PYTORCH_ALLOC_CONF=expandable_segments:True .venv-gpu/bin/python -m src.training.grpo_train --config configs/p4e_grpo.yaml --init {a.init} --pool data/processed/p4/grpo_pool.jsonl --out {G}_smoke --steps 5 --save-every 5",
             f"p4e_w2_pilot|5400|{lr_rule}PYTORCH_ALLOC_CONF=expandable_segments:True .venv-gpu/bin/python -m src.training.grpo_train --config configs/p4e_grpo.yaml --init {a.init} --pool data/processed/p4/grpo_pool.jsonl --out {G} --steps 30 --save-every 10 --lr $LR --stop-if-no-target-success-by 15",
             f"p4e_w2_merge|1500|for d in {G}/step*; do [ -d $d ] && .venv-gpu/bin/python scripts/gpu/merge_lora.py --init {a.init} --adapter $d --out $d/merged || exit 1; done"]
    for s in ("010", "020", "030"):
        lines.append(f"p4e_w2_serve_g{s}|1200|if [ -d {G}/step{s}/merged ]; then bash scripts/gpu/serve_model.sh g{s} {G}/step{s}/merged; "
                     f"else touch window/skip_g{s}; echo skipped g{s}; fi")
    (ROOT / "scripts/gpu/plans/p4e_w2_grpo.plan").write_text("\n".join(lines) + "\n")
    jobs = ["# model|command (workstation): dev selection of the P4-E GRPO checkpoints"]
    for s in ("010", "020", "030"):
        jobs.append(f"g{s}|.venv/bin/python -I scripts/p3_rollout.py --tasks data/processed/p3/tasks_full.jsonl --splits dev --model g{s} --out results/p4e_runs/w2/g{s}_dev.jsonl")
    (ROOT / "scripts/gpu/plans/p4e_w2_jobs.txt").write_text("\n".join(jobs) + "\n")
    print((ROOT / "scripts/gpu/plans/p4e_w2_grpo.plan").read_text())


if __name__ == "__main__":
    main()
