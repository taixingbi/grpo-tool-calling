#!/usr/bin/env bash
# Start a stage with run_stage.sh and block until it finishes; exit with its return code.
#   wait_stage.sh <name> <generate_vllm.py args...>
set -euo pipefail
R="$HOME/grpo-tool-calling"
NAME="$1"
cd "$R"
bash scripts/gpu/run_stage.sh "$@"
pid=$(cat "window/state/inference_$NAME.pid")
while kill -0 "$pid" 2>/dev/null; do sleep 5; done
rc=$(cat "runs/$NAME.rc")
echo "$NAME rc=$rc"
tail -1 "runs/$NAME.log"
exit "$rc"
