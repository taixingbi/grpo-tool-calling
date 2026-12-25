#!/usr/bin/env bash
# Run one GPU job detached with 1 Hz GPU sampling; pidfile lets window_close.sh / the watchdog stop
# it.   run_job.sh <name> <command...>      (command runs from ~/grpo-tool-calling)
set -euo pipefail
NAME="$1"; shift
R="$HOME/grpo-tool-calling"; W="$R/window"; S="$W/state"; O="$R/runs"; mkdir -p "$O" "$S"
[[ -f "$S/closed" ]] && { echo "window is closed; refusing to run"; exit 1; }
[[ "$(curl -s -m3 -o /dev/null -w '%{http_code}' localhost:8000/health)" == "200" ]] && { echo "original service is running; refusing"; exit 1; }
printf '%q ' "$@" > "$O/$NAME.cmd"
setsid bash -c "
  cd '$R'
  nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw,temperature.gpu --format=csv,noheader -lms 1000 > '$O/$NAME.gpu.csv' &
  SMI=\$!
  start=\$(date +%s)
  bash '$O/$NAME.cmd' > '$O/$NAME.log' 2>&1
  rc=\$?
  kill \$SMI
  echo \$(( \$(date +%s) - start )) > '$O/$NAME.wall_s'
  echo \$rc > '$O/$NAME.rc'
" < /dev/null > /dev/null 2>&1 &
echo $! > "$S/inference_$NAME.pid"
echo "started $NAME pid $(cat "$S/inference_$NAME.pid")"
