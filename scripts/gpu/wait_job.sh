#!/usr/bin/env bash
# Start a job with run_job.sh and block until it finishes (bounded by MAX_S); exit with its rc.
#   MAX_S=3600 wait_job.sh <name> <command...>
set -euo pipefail
R="$HOME/grpo-tool-calling"; NAME="$1"; MAX_S="${MAX_S:-7200}"
cd "$R"
rm -f "runs/$NAME.rc"
bash scripts/gpu/run_job.sh "$@"
pid=$(cat "window/state/inference_$NAME.pid")
t=0
while kill -0 "$pid" 2>/dev/null; do
  sleep 5; t=$((t+5))
  (( t > MAX_S )) && { echo "$NAME exceeded ${MAX_S}s; stopping pid $pid"; kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"; sleep 10; break; }
done
rm -f "window/state/inference_$NAME.pid"
rc=$(cat "runs/$NAME.rc" 2>/dev/null || echo 99)
echo "$NAME rc=$rc wall=$(cat runs/$NAME.wall_s 2>/dev/null)s"
tail -2 "runs/$NAME.log"
exit "$rc"
