#!/usr/bin/env bash
# Phase 4-G: serve a policy model on 127.0.0.1:8100 and the frozen controller judge (base Qwen2.5-1.5B-Instruct,
# pinned revision) on 127.0.0.1:8101 (loopback only; reached from the workstation through SSH tunnels 18100/18101)
# until the release flag appears.     serve_pair.sh <served-name> <local-model-dir>
# vLLM 0.17 accounts GPU memory per instance: policy 0.45 + judge 0.40 of the 24 GB card. The judge starts only
# after the policy server answers. Both servers are this script's children; only they are signalled.
set -uo pipefail
R="$HOME/grpo-tool-calling"; W="$R/window"; NAME="$1"; MODEL="$2"
FLAG="$W/release_$NAME"; rm -f "$FLAG"
cd "$R"
REV=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
sha256sum "$MODEL/model.safetensors" | tee "runs/serve_$NAME.weights_sha256"
P1=""; P2=""
trap 'kill -TERM $P1 $P2 2>/dev/null; wait $P1 $P2 2>/dev/null' EXIT
.venv-gpu/bin/python -m vllm.entrypoints.openai.api_server --model "$MODEL" --served-model-name "$NAME" \
  --host 127.0.0.1 --port 8100 --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.45 \
  --seed 42 --generation-config vllm --enable-prefix-caching --disable-uvicorn-access-log &
P1=$!
echo "policy server pid $P1"
for _ in $(seq 1 120); do
  curl -s -m3 127.0.0.1:8100/v1/models >/dev/null 2>&1 && break
  kill -0 "$P1" 2>/dev/null || { echo "policy server exited early"; exit 1; }
  sleep 5
done
.venv-gpu/bin/python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen2.5-1.5B-Instruct --revision "$REV" \
  --tokenizer-revision "$REV" --served-model-name judge --host 127.0.0.1 --port 8101 --dtype bfloat16 \
  --max-model-len 16384 --gpu-memory-utilization 0.40 --seed 42 --generation-config vllm --enable-prefix-caching \
  --disable-uvicorn-access-log &
P2=$!
echo "judge server pid $P2"
until [[ -f "$FLAG" ]]; do
  kill -0 "$P1" 2>/dev/null || { echo "policy server exited early"; exit 1; }
  kill -0 "$P2" 2>/dev/null || { echo "judge server exited early"; exit 1; }
  sleep 5
done
echo "release flag seen; stopping servers"
curl -s -m5 127.0.0.1:8100/metrics > "runs/serve_$NAME.metrics.txt" || true
curl -s -m5 127.0.0.1:8101/metrics > "runs/serve_${NAME}_judge.metrics.txt" || true
nvidia-smi --query-gpu=memory.used --format=csv,noheader > "runs/serve_${NAME}_pair.gpu_mem.txt" 2>/dev/null || true
exit 0
