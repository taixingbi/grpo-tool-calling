#!/usr/bin/env bash
# Workstation side of a training-only GPU window: start the detached on-node window (p2_window.sh:
# verified stop, plan, EXIT-trap restore, watchdog), wait until it closed and the shared service is
# healthy, fetch the job logs.   scripts/p4_window_train.sh <name> <plan> <watchdog-minutes>
set -uo pipefail
NAME="$1"; PLAN="$2"; MIN="$3"; HOST=gpu-node-1; RR='$HOME/grpo-tool-calling'
OUT="results/p4_runs/$NAME"; mkdir -p "$OUT"; LOG="$OUT/local.log"
log(){ echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
ssh -o ConnectTimeout=15 "$HOST" "CHECK_ONLY=1 bash $RR/scripts/gpu/window_open.sh 1" >> "$LOG" 2>&1 || { log "preflight failed"; exit 1; }
scp -q "$PLAN" "$HOST:grpo-tool-calling/$PLAN" || { log "could not copy plan to node"; exit 1; }
nl=$(grep -cvE '^\s*(#|$)' "$PLAN"); nr=$(ssh "$HOST" "grep -cvE '^\s*(#|\$)' $RR/$PLAN" 2>/dev/null)
[[ "$nl" -ge 1 && "$nl" == "$nr" ]] || { log "plan check failed (local $nl job lines, node ${nr:-none})"; exit 1; }
ls_=$(shasum -a 256 "$PLAN" | cut -c1-64); rs_=$(ssh "$HOST" "sha256sum $RR/$PLAN" 2>/dev/null | cut -c1-64)
[[ -n "$rs_" && "$ls_" == "$rs_" ]] || { log "plan checksum mismatch (local $ls_, node ${rs_:-none})"; exit 1; }
req=$(grep -E '^# requires:' "$PLAN" | sed 's/^# requires://' | tr '\n' ' ')
if [[ -n "${req// }" ]]; then
  miss=$(ssh "$HOST" "cd $RR && for f in $req; do test -e \$f || echo \$f; done" 2>/dev/null)
  [[ -z "$miss" ]] || { log "required files missing on node: $miss"; exit 1; }
  log "required files present on node: $(echo $req | wc -w | tr -d ' ')"
fi
log "plan checksum verified: ${ls_:0:16}"
log "starting window $NAME ($PLAN, watchdog $MIN min)"
ssh "$HOST" "cd $RR && (setsid nohup bash scripts/gpu/p2_window.sh $MIN $PLAN >/dev/null 2>&1 </dev/null &)"
sleep 30
for _ in $(seq 1 $(( MIN * 6 + 60 ))); do
  st=$(ssh -o ConnectTimeout=15 "$HOST" "test -f $RR/window/state/closed && test ! -f $RR/window/orchestrator.pid && curl -s -m5 -o /dev/null -w '%{http_code}' localhost:8000/health" 2>/dev/null)
  [[ "$st" == "200" ]] && break
  sleep 10
done
log "service health after window: ${st:-unknown}"
for f in $(ssh "$HOST" "cd $RR/runs && ls ${NAME/w/p4_w}_* 2>/dev/null"); do scp -q "$HOST:~/grpo-tool-calling/runs/$f" "$OUT/"; done
scp -q "$HOST:~/grpo-tool-calling/window/orchestrator.log" "$OUT/orchestrator.log"
scp -q "$HOST:~/grpo-tool-calling/window/window.log" "$OUT/window.log"
[[ "$st" == "200" ]]
