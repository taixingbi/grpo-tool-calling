#!/usr/bin/env bash
# One consolidated GPU window, run detached ON the GPU host so a lost SSH session cannot leave the
# service down:   setsid nohup bash p2_window.sh <watchdog-minutes> <plan-file> &
# plan-file lines: name|max_seconds|command     (run in order from ~/grpo-tool-calling; '#' = comment)
# The original vLLM service is restored by the EXIT trap whatever happens (job failure, error,
# SIGTERM); the detached watchdog armed by window_open.sh is the second line of defence.
set -uo pipefail
R="$HOME/grpo-tool-calling"; W="$R/window"; mkdir -p "$W"
MIN="$1"; PLAN="$2"; LOG="$W/orchestrator.log"
log(){ echo "[$(date -Is)] orch: $*" >> "$LOG"; }
echo $$ > "$W/orchestrator.pid"
log "start plan $PLAN (watchdog ${MIN} min)"
# Never stop the shared service for a plan that cannot run (P4 window 6 incident: missing plan file).
NJOBS=$(grep -cvE '^\s*(#|$)' "$PLAN" 2>/dev/null || true)
if [[ ! -r "$PLAN" || "${NJOBS:-0}" -lt 1 ]]; then
  log "plan $PLAN missing or has no job lines; service NOT stopped"; rm -f "$W/orchestrator.pid"; exit 2
fi
log "plan has $NJOBS job lines"
bash "$R/scripts/gpu/window_open.sh" "$MIN" >> "$LOG" 2>&1 || {
  log "window_open failed; running window_close to make sure the service is up"
  bash "$R/scripts/gpu/window_close.sh" >> "$LOG" 2>&1; exit 1; }
trap 'log "closing window (trap)"; bash "$R/scripts/gpu/window_close.sh" >> "$LOG" 2>&1; log "close rc=$?"; rm -f "$W/orchestrator.pid"' EXIT
trap 'log "signal received"; exit 1' TERM INT HUP
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
while IFS='|' read -r name maxs cmd; do
  [[ -z "${name// }" || "$name" == \#* ]] && continue
  log "job $name start (max ${maxs}s)"
  MAX_S="$maxs" bash "$R/scripts/gpu/wait_job.sh" "$name" bash -c "$cmd" >> "$LOG" 2>&1
  rc=$?
  log "job $name rc=$rc"
  [[ $rc == 0 ]] || { log "aborting plan after failure of $name"; exit 1; }
done < "$PLAN"
log "plan complete"
