"""Write the P4-F final-window plan (run once, after dev selection; D-058).
  python scripts/p4f_make_final_plan.py t3=ckpt/p4f/T3/merged t3s43=ckpt/p4f/T3s43/merged s20w=ckpt/p4e/S20w/merged \
      e2=ckpt/E2/merged gs030=ckpt/p4e/GS/step030/merged d020=ckpt/p4/D/step020/merged base=base
Every model, same window: BFCL single-turn holdout (offline, 3,175), then served for the confirmatory suites: environment
confirm set in env and plain format, GSM8K-test with tools (executed), general suite, BFCL multi-turn odd scenarios."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ms = [tuple(x.split("=", 1)) for x in sys.argv[1:]]
    req = ["prompts/p1_prompts_native.jsonl", "scripts/gpu/generate_vllm.py", "scripts/gpu/serve_model.sh"]
    req += [f"{p}/model.safetensors" for _, p in ms if p != "base"]
    L = ["# Phase 4-F final window (D-058, run once): confirmatory suites for the selected checkpoint(s) and the references.",
         "# requires: " + " ".join(req)]
    for m, p in ms:
        mod = "" if p == "base" else f" --model {p}"
        L.append(f"p4f_w2_bfclho_{m}|1500|.venv-gpu/bin/python scripts/gpu/generate_vllm.py --prompts prompts/p1_prompts_native.jsonl "
                 f"--out runs/p4f_w2_bfclho_{m}.jsonl --select holdout{mod}")
    for m, p in ms:
        L.append(f"p4f_w2_serve_{m}|2400|bash scripts/gpu/serve_model.sh {m} {p}")
    (ROOT / "scripts/gpu/plans/p4f_w2_final.plan").write_text("\n".join(L) + "\n")
    o = "results/p4f_runs/w2"
    J = ["# model|command (workstation): P4-F final evaluation, once"]
    for m, _ in ms:
        J += [f"{m}|.venv/bin/python -I scripts/p3_rollout.py --tasks data/processed/p4f/confirm_tasks.jsonl --model {m} --out {o}/{m}_confirm.jsonl",
              f"{m}|.venv/bin/python -I scripts/p3_rollout.py --tasks data/processed/p4f/confirm_tasks.jsonl --format plain --model {m} --out {o}/{m}_confirmplain.jsonl",
              f"{m}|.venv/bin/python -I scripts/p3_rollout.py --tasks data/processed/p4f/gsm_tools_tasks.jsonl --splits p4f_gsm_confirm --model {m} --out {o}/{m}_gsmconfirm.jsonl",
              f"{m}|.venv/bin/python -I scripts/p3_generate.py data/processed/p3/general_prompts.jsonl {o}/{m}_general.jsonl --model {m}",
              f"{m}|.venv/bin/python -I scripts/p3_bfcl_multiturn.py --entries data/processed/p4f/bfcl_mt_confirm_entries.jsonl --model {m} --out {o}/{m}_bfcl_mt_confirm.jsonl"]
    (ROOT / "scripts/gpu/plans/p4f_w2_jobs.txt").write_text("\n".join(J) + "\n")
    print(" ".join(m for m, _ in ms))
    return 0


if __name__ == "__main__":
    sys.exit(main())
