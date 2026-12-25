#!/usr/bin/env bash
# Workstation side of one Phase 4-G GPU window (copy of p3_window_local.sh + a second tunnel 18101 for the judge).
#   scripts/p3_window_local.sh <window-name> <plan-file> <watchdog-minutes> <jobs-file>
# jobs-file lines:  model|command      (model = base or e2; run in order while that model is served)
# Steps: read-only preflight -> start the detached window on gpu-node-1 (p2_window.sh: stop shared
# service, run plan, EXIT trap restores it; watchdog as backup) -> SSH tunnel 18100 -> 127.0.0.1:8100
# -> for each model: wait for it to be served, run its jobs, release it -> close tunnel -> wait for the
# window to close and the shared service to be healthy again -> fetch GPU logs.
# Any local failure releases every model immediately so the window closes early.
set -uo pipefail
NAME="$1"; PLAN="$2"; MIN="$3"; JOBS="$4"
HOST=gpu-node-1; RR='$HOME/grpo-tool-calling'
OUT="${OUT_ROOT:-results/p3_runs}/$NAME"; mkdir -p "$OUT"; LOG="$OUT/local.log"
log(){ echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
# release a served model; retried (D-081: a single failed ssh left a serve job running until its time limit in window R1)
release(){
  for a in 1 2 3 4 5 6; do
    ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "touch $RR/window/release_$1 && test -f $RR/window/release_$1" && { log "released $1 (attempt $a)"; return 0; }
    log "release $1 attempt $a failed; retrying"; sleep $((a * 10))
  done
  log "ERROR: could not release $1 after 6 attempts (the node serve job ends at its plan time limit; the EXIT trap restores the service)"; return 1
}
TUN=""
cleanup(){ [[ -n "$TUN" ]] && kill "$TUN" 2>/dev/null; }
trap cleanup EXIT

log "preflight (read-only)"
ssh -o ConnectTimeout=15 "$HOST" "CHECK_ONLY=1 bash $RR/scripts/gpu/window_open.sh 1" >> "$LOG" 2>&1 || { log "preflight failed"; exit 1; }
# copy the plan to the node and verify it before anything can stop the shared service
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
log "plan verified on node: $nl job lines"
log "starting window $NAME plan $PLAN watchdog ${MIN} min"
T0=$(date +%s)
ssh "$HOST" "cd $RR && rm -f window/release_* window/skip_* && (setsid nohup bash scripts/gpu/p2_window.sh $MIN $PLAN >/dev/null 2>&1 </dev/null &)"
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L 18100:127.0.0.1:8100 -L 18101:127.0.0.1:8101 "$HOST" &
TUN=$!
fail=0
for M in ${MODELS:-base e2}; do
  log "waiting for model $M"
  ok=0
  k=0
  for _ in $(seq 1 ${WAIT_LOOPS:-180}); do
    curl -s -m5 http://127.0.0.1:18100/v1/models 2>/dev/null | grep -q "\"id\":\"$M\"" && { ok=1; break; }
    sleep 5; k=$((k+1))
    # every minute: stop waiting if the node orchestrator has already exited (plan finished or aborted)
    if (( k % 12 == 0 )); then
      st_=$(ssh -o ConnectTimeout=15 "$HOST" "test -f $RR/window/skip_$M && echo skip; test -f $RR/window/orchestrator.pid || echo gone" 2>/dev/null)
      [[ "$st_" == *skip* ]] && { ok=2; log "node skipped model $M (plan marker)"; break; }
      [[ "$st_" == *gone* ]] && { log "node orchestrator is gone while waiting for $M"; break; }
    fi
  done
  [[ $ok == 2 ]] && continue
  [[ $ok == 1 ]] || { log "model $M not served in time"; fail=1; for X in ${MODELS:-base e2}; do release $X; done; break; }
  log "model $M is up"
  while IFS='|' read -r m cmd; do
    [[ -z "${m// }" || "$m" == \#* || "$m" != "$M" ]] && continue
    log "job[$M]: $cmd"
    s=$(date +%s)
    bash -c "$cmd" >> "$LOG" 2>&1; rc=$?
    log "job[$M] rc=$rc ($(( $(date +%s) - s )) s)"
    [[ $rc == 0 ]] || { fail=1; break; }
  done < "$JOBS"
  release "$M"
  [[ $fail == 0 ]] || { for X in ${MODELS:-base e2}; do release $X; done; break; }
done
cleanup; TUN=""
log "waiting for the window to close and the shared service to come back"
for _ in $(seq 1 ${CLOSE_WAIT_LOOPS:-240}); do
  st=$(ssh -o ConnectTimeout=15 "$HOST" "test -f $RR/window/state/closed && curl -s -m5 -o /dev/null -w '%{http_code}' localhost:8000/health" 2>/dev/null)
  [[ "$st" == "200" ]] && break
  sleep 10
done
log "service health after window: ${st:-unknown} (local wall $(( $(date +%s) - T0 )) s)"
scp -q "$HOST:~/grpo-tool-calling/runs/${RUNPREFIX:-p3}_*" "$OUT/" 2>/dev/null
scp -q "$HOST:~/grpo-tool-calling/runs/serve_*" "$OUT/" 2>/dev/null
scp -q "$HOST:~/grpo-tool-calling/window/orchestrator.log" "$OUT/orchestrator.log" 2>/dev/null
scp -q "$HOST:~/grpo-tool-calling/window/window.log" "$OUT/window.log" 2>/dev/null
[[ $fail == 0 && "$st" == "200" ]] && { log "window $NAME complete"; exit 0; }
log "window $NAME finished with problems (fail=$fail health=$st)"; exit 1
