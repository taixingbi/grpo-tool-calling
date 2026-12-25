#!/usr/bin/env bash
# Paper 1 N4-G (D-087): GPU memory preflight for the registered GRPO pilot. Runs one full step (rollouts, reference
# pass, backward, optimizer step; nothing saved) on the 16 longest-token prompts of the pool (K = 100) with the dynamic-
# sampling config (the most rollouts per step: 16 prompts x G = 8). Tries generation chunks 16, 8, 4 and writes the first
# that completes with peak reserved memory <= LIMIT_GB to window/pt_n4g_chunk.txt. Memory only: the chunk size changes
# how many rollouts one generate() call produces, not the rollouts per step, the group size, the reward or the objective.
set -uo pipefail
cd "$HOME/grpo-tool-calling"
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LIMIT_GB="${LIMIT_GB:-21.0}"
mkdir -p runs/pt_n4g_pf
rm -f window/pt_n4g_chunk.txt
for c in 16 8 4; do
  rm -rf runs/pt_n4g_pf/c$c
  .venv-gpu/bin/python paper1-post-training/train/grpo_routing.py --config paper1-post-training/configs/pt_n4_grpo_dyn.yaml \
    --init ckpt/pt/n3/hn_merged --pool data/processed/pt/n2/grpo_pool_hn_rendered.jsonl --out runs/pt_n4g_pf/c$c \
    --gen-chunk $c --preflight runs/pt_n4g_pf/preflight_c$c.json
  rc=$?
  echo "preflight gen_chunk=$c rc=$rc"
  if [[ $rc == 0 ]] && .venv-gpu/bin/python -c "import json,sys; d=json.load(open('runs/pt_n4g_pf/preflight_c$c.json')); print(d); sys.exit(0 if d['gpu_max_reserved_gb'] <= $LIMIT_GB else 1)"; then
    echo $c > window/pt_n4g_chunk.txt; echo "selected gen_chunk=$c"; exit 0
  fi
done
echo "no generation chunk passed the preflight"; exit 1
