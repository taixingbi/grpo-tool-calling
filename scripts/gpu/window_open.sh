#!/usr/bin/env bash
# Open the Phase 1 GPU window: preflight, record original state, arm watchdog, stop vLLM.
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
API_PID=$(pgrep -f -x "$API_CMD.*" | head -1 || true)
[[ -n "$API_PID" ]] || { log "API server process not found"; exit 1; }
ENGINE_PIDS=$(pgrep -P "$API_PID" -f "VLLM::EngineCore" || true)
curl -s -m5 localhost:8000/v1/models > "$S/pre_models.json"
curl -s -m5 localhost:8000/version > "$S/pre_version.json"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader > "$S/pre_gpu.txt"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > "$S/pre_apps.txt"
ps -o pid,ppid,etime,args -p "$API_PID" > "$S/pre_ps.txt"
echo "$API_PID" > "$S/api_pid.txt"
log "preflight ok: health 200, running=$running waiting=$waiting, api pid $API_PID, engine pids [$ENGINE_PIDS], GPU $(cat "$S/pre_gpu.txt")"

# --- arm watchdog before touching anything ---
deadline=$(( $(date +%s) + MIN*60 ))
setsid nohup bash "$(dirname "$0")/watchdog.sh" "$deadline" >> "$W/watchdog.log" 2>&1 < /dev/null &
echo $! > "$S/watchdog.pid"
log "watchdog pid $(cat "$S/watchdog.pid") armed; forced restore at $(date -d @"$deadline" -Is)"

# --- stop the service (only its own API server; the engine core exits with it) ---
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
