#!/usr/bin/env bash
# Paper 1 N9 (D-092; PREPARED, NOT RUN): memory preflight for the N9 training arms. One full optimisation step (no save)
# on the 16 longest K = 100 rows with EVERY candidate packed (the E3 worst case, which bounds E1 / E1w / E2). Tries
# per-device batch 2 (x accumulation 8) then 1 (x 16) and writes the first whose peak reserved memory <= LIMIT_GB to
# window/n9_batch.txt. Memory only: every arm then uses that same micro-batch; the effective batch (16), the loss
# normalisation (supervised tokens of the effective batch) and every other setting are unchanged.
set -uo pipefail
cd "$HOME/grpo-tool-calling"
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LIMIT_GB="${LIMIT_GB:-21.0}"
mkdir -p runs/pt_n9_pf
rm -f window/n9_batch.txt
for b in 2 1; do
  .venv-gpu/bin/python paper1-post-training/train/pt_n9_train.py --config paper1-post-training/configs/pt_n9_e3.yaml \
    --train data/processed/pt/n9/n9_train.inputs.jsonl.gz --val data/processed/pt/n9/n9_val.inputs.jsonl.gz \
    --out runs/pt_n9_pf/b$b --preflight --batch $b
  rc=$?
  echo "preflight batch=$b rc=$rc"
  if [[ $rc == 0 ]] && .venv-gpu/bin/python -c "import json,sys; d=json.load(open('runs/pt_n9_pf/b$b/preflight.json')); print(d['gpu_max_reserved_gb'], d['s_per_step']); sys.exit(0 if d['gpu_max_reserved_gb'] <= $LIMIT_GB else 1)"; then
    echo $b > window/n9_batch.txt; echo "selected batch=$b"; exit 0
  fi
done
echo "no micro-batch passed the preflight"; exit 1
