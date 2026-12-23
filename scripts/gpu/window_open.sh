#!/usr/bin/env bash
# Open a GPU window (Phase 1/2): preflight, record original state, arm watchdog, stop vLLM.
#   window_open.sh <minutes-until-forced-restore>
set -euo pipefail
MIN="${1:-120}"
W="$HOME/grpo-tool-calling/window"; S="$W/state"; mkdir -p "$S"
rm -f "$S/closed"
log(){ echo "[$(date -Is)] open: $*" | tee -a "$W/window.log"; }
API_CMD="/home/tb/miniconda3/envs/vllm/bin/python3.11 /home/tb/miniconda3/envs/vllm/bin/vllm serve Qwen/Qwen2.5-7B-Instruct"

# --- preflight (read-only) ---
[[ "$(hostname)" == "gpu-node-1" ]] || { log "not gpu-node-1"; exit 1; }
code=$(curl -s -m5 -o /dev/null -w "%{http_code}" localhost:8000/health)
[[ "$code" == "200" ]] || { log "service not healthy before window ($code); refusing"; exit 1; }
running=$(curl -s -m5 localhost:8000/metrics | awk '/^vllm:num_requests_running/{s+=$2} END{print s+0}')
waiting=$(curl -s -m5 localhost:8000/metrics | awk '/^vllm:num_requests_waiting/{s+=$2} END{print s+0}')
[[ "${running%.*}" == "0" && "${waiting%.*}" == "0" ]] || { log "service busy (running=$running waiting=$waiting); refusing"; exit 1; }
# Identify the service by the process LISTENING on :8000 (no pattern matching over all processes),
# then verify its exact argv and owner before anything is signalled (Phase 2 rule, D-019 update).
EXPECTED_ARGV="$API_CMD --host 0.0.0.0 --port 8000 --dtype float16 --max-model-len 4096 --gpu-memory-utilization 0.80 --enable-prefix-caching --enable-prompt-tokens-details"
pids=$(ss -ltnpH "sport = :8000" | grep -o "pid=[0-9]*" | cut -d= -f2 | sort -u)
[[ $(echo "$pids" | grep -c .) == 1 ]] || { log "expected exactly one listener on :8000, got [$pids]; refusing"; exit 1; }
API_PID="$pids"
argv=$(tr '\0' ' ' < "/proc/$API_PID/cmdline" | sed 's/ $//')
[[ "$argv" == "$EXPECTED_ARGV" ]] || { log "listener $API_PID argv mismatch: '$argv'; refusing"; exit 1; }
[[ "$(stat -c %U /proc/$API_PID)" == "tb" ]] || { log "listener $API_PID not owned by tb; refusing"; exit 1; }
ENGINE_PIDS=$(ps -o pid= --ppid "$API_PID" | tr -s ' \n' ' ')
curl -s -m5 localhost:8000/v1/models > "$S/pre_models.json"
curl -s -m5 localhost:8000/version > "$S/pre_version.json"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader > "$S/pre_gpu.txt"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > "$S/pre_apps.txt"
ps -o pid,ppid,etime,args -p "$API_PID" > "$S/pre_ps.txt"
echo "$API_PID" > "$S/api_pid.txt"
log "preflight ok: health 200, running=$running waiting=$waiting, api pid $API_PID, engine pids [$ENGINE_PIDS], GPU $(cat "$S/pre_gpu.txt")"

[[ "${CHECK_ONLY:-0}" == "1" ]] && { log "CHECK_ONLY: preflight passed, nothing stopped"; exit 0; }

# --- arm watchdog before touching anything ---
deadline=$(( $(date +%s) + MIN*60 ))
setsid nohup bash "$(dirname "$0")/watchdog.sh" "$deadline" >> "$W/watchdog.log" 2>&1 < /dev/null &
echo $! > "$S/watchdog.pid"
log "watchdog pid $(cat "$S/watchdog.pid") armed; forced restore at $(date -d @"$deadline" -Is)"

# --- stop the service (only its own API server; the engine core exits with it) ---
log "stopping service: SIGTERM to verified listener pid $API_PID"
date +%s > "$S/stopped_at"
kill -TERM "$API_PID"
for _ in $(seq 1 60); do
  kill -0 "$API_PID" 2>/dev/null || break; sleep 2
done
kill -0 "$API_PID" 2>/dev/null && { log "API server still alive after 120 s"; exit 1; }
for _ in $(seq 1 30); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  (( used < 1000 )) && break; sleep 2
done
log "service stopped; GPU memory now ${used} MiB; apps: $(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ';')"
