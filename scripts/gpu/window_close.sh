#!/usr/bin/env bash
# Restore the original vLLM service and verify health. Idempotent; safe to call repeatedly.
#   window_close.sh [--dry-run]
set -uo pipefail
W="$HOME/grpo-tool-calling/window"; S="$W/state"; mkdir -p "$S"
DRY=0; [[ "${1:-}" == "--dry-run" ]] && DRY=1
log(){ echo "[$(date -Is)] close: $*" | tee -a "$W/window.log"; }
ok=0
health(){ curl -s -m5 -o /dev/null -w "%{http_code}" localhost:8000/health 2>/dev/null; }

if [[ "$(health)" == "200" ]]; then
  log "service already healthy; nothing to restore"
else
  # 1. stop our own inference processes (only those we recorded)
  for pf in "$S"/inference*.pid; do
    [[ -f "$pf" ]] || continue
    pid=$(cat "$pf")
    if kill -0 "$pid" 2>/dev/null; then
      log "stopping our inference pid $pid ($pf)"
      [[ $DRY == 1 ]] || { kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"; }
      for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 2; done
      [[ $DRY == 1 ]] || { kill -0 "$pid" 2>/dev/null && kill -KILL -- "-$pid" 2>/dev/null; }
    fi
    [[ $DRY == 1 ]] || rm -f "$pf"
  done
  # 2. wait for the GPU to be free enough for gpu-memory-utilization 0.80 (~19.7 GB of 24 GB)
  for _ in $(seq 1 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    (( used < 3000 )) && break; sleep 2
  done
  log "GPU memory before restore: ${used} MiB"
  if [[ $DRY == 1 ]]; then
    log "DRY RUN: would run $(dirname "$0")/vllm_original_launch.sh"; exit 0
  fi
  log "launching original service"
  # Detached, NOT piped: the original launch line leaves its `bash -c` parent alive (as the original
  # launcher PID 171187 did), so a pipe would never reach EOF and block this script (P1 incident).
  bash "$(dirname "$0")/vllm_original_launch.sh" >> "$W/window.log" 2>&1 < /dev/null &
  ok=0
  for i in $(seq 1 120); do            # up to 10 minutes
    sleep 5
    if [[ "$(health)" == "200" ]]; then ok=1; date +%s > "$S/healthy_at"; log "health 200 after $((i*5)) s"; break; fi
  done
  [[ $ok == 1 ]] || { log "ERROR: service not healthy after 600 s"; exit 1; }
fi

models=$(curl -s -m5 localhost:8000/v1/models)
echo "$models" > "$S/post_models.json"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader > "$S/post_gpu.txt"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > "$S/post_apps.txt"
lp=$(ss -ltnpH "sport = :8000" | grep -o "pid=[0-9]*" | cut -d= -f2 | sort -u | head -1)
[[ -n "$lp" ]] && { echo "$lp $(tr '\0' ' ' < /proc/$lp/cmdline)" > "$S/post_ps.txt"; }
if [[ -f "$S/stopped_at" && $ok == 1 ]]; then
  log "downtime $(( $(cat "$S/healthy_at") - $(cat "$S/stopped_at") )) s (SIGTERM -> health 200)"; rm -f "$S/stopped_at"
fi
if echo "$models" | grep -q '"id":"Qwen/Qwen2.5-7B-Instruct"' && echo "$models" | grep -q '"max_model_len":4096'; then
  log "verified: /v1/models serves Qwen/Qwen2.5-7B-Instruct, max_model_len 4096; GPU $(cat "$S/post_gpu.txt")"
else
  log "ERROR: /v1/models does not match the original service: $models"; exit 1
fi
chat=$(curl -s -m60 localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-7B-Instruct","messages":[{"role":"user","content":"What is 2+2? Answer with just the number."}],"max_tokens":5,"temperature":0}')
echo "$chat" > "$S/post_chat.json"
if echo "$chat" | grep -q '"content":"4'; then log "verified: test inference answered 4"
else log "ERROR: test inference failed: ${chat:0:300}"; exit 1; fi
touch "$S/closed"
if [[ -f "$S/watchdog.pid" ]]; then kill "$(cat "$S/watchdog.pid")" 2>/dev/null; rm -f "$S/watchdog.pid"; log "watchdog stopped"; fi
exit 0
