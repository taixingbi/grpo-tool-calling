#!/usr/bin/env bash
# Run one generation stage detached, with GPU sampling. Writes a pidfile so window_close.sh /
# the watchdog can stop it.   run_stage.sh <name> <generate_vllm.py args...>
set -euo pipefail
NAME="$1"; shift
R="$HOME/grpo-tool-calling"; W="$R/window"; S="$W/state"; O="$R/runs"; mkdir -p "$O" "$S"
[[ -f "$S/closed" ]] && { echo "window is closed; refusing to run"; exit 1; }
[[ "$(curl -s -m3 -o /dev/null -w '%{http_code}' localhost:8000/health)" == "200" ]] && { echo "original service is running; refusing"; exit 1; }
setsid bash -c "
  nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv,noheader -lms 1000 > '$O/$NAME.gpu.csv' &
  SMI=\$!
  '$R/.venv-gpu/bin/python' '$R/scripts/gpu/generate_vllm.py' --out '$O/$NAME.jsonl' $* > '$O/$NAME.log' 2>&1
  rc=\$?
  kill \$SMI
  echo \$rc > '$O/$NAME.rc'
" < /dev/null > /dev/null 2>&1 &
echo $! > "$S/inference_$NAME.pid"
echo "started $NAME pid $(cat "$S/inference_$NAME.pid")"
