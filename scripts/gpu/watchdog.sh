#!/usr/bin/env bash
# Fail-safe: restore the original vLLM service at DEADLINE (epoch seconds) unless the window has
# been closed. Started detached (setsid nohup) by window_open.sh, so it survives a lost SSH
# session or a crashed experiment.
DEADLINE="$1"
W="$HOME/grpo-tool-calling/window"; S="$W/state"
while (( $(date +%s) < DEADLINE )); do
  [[ -f "$S/closed" ]] && exit 0
  sleep 20
done
[[ -f "$S/closed" ]] && exit 0
echo "[$(date -Is)] watchdog: deadline reached, restoring service" >> "$W/window.log"
bash "$(dirname "$0")/window_close.sh"
