#!/usr/bin/env bash
# Phase 3: serve one model with vLLM's OpenAI-compatible server on 127.0.0.1:8100 (loopback only;
# reached from the workstation through an SSH tunnel) until the release flag appears.
#   serve_model.sh <served-name> <base|local-model-dir>
# Runs as a plan job inside p2_window.sh, so wait_job.sh bounds it and the window trap restores
# the shared service whatever happens. The server is this script's own child; only it is signalled.
set -uo pipefail
R="$HOME/grpo-tool-calling"; W="$R/window"; NAME="$1"; MODEL="$2"
FLAG="$W/release_$NAME"; rm -f "$FLAG"
cd "$R"
if [[ "$MODEL" == base ]]; then
  MARGS=(--model Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306
         --tokenizer-revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306)
else
  MARGS=(--model "$MODEL")
  sha256sum "$MODEL/model.safetensors" | tee "runs/serve_$NAME.weights_sha256"
fi
.venv-gpu/bin/python -m vllm.entrypoints.openai.api_server "${MARGS[@]}" --served-model-name "$NAME" \
  --host 127.0.0.1 --port 8100 --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.85 \
  --seed 42 --generation-config vllm --enable-prefix-caching --disable-uvicorn-access-log &
SRV=$!
echo "server pid $SRV"
trap 'kill -TERM $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT
until [[ -f "$FLAG" ]]; do
  kill -0 "$SRV" 2>/dev/null || { echo "server exited early"; exit 1; }
  sleep 5
done
echo "release flag seen; stopping server"
curl -s -m5 127.0.0.1:8100/metrics > "runs/serve_$NAME.metrics.txt" || true
exit 0
