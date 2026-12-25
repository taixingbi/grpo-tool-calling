#!/usr/bin/env bash
# Paper 1 (post-training): serve a model with vLLM plus LoRA adapters on 127.0.0.1:8100 until the release flag appears.
#   serve_lora.sh <served-name> <base|local-model-dir> [adapter-name=adapter-dir ...]
# Same safety model as serve_model.sh (plan job inside p2_window.sh; the window trap restores the shared service).
set -uo pipefail
R="$HOME/grpo-tool-calling"; W="$R/window"; NAME="$1"; MODEL="$2"; shift 2
FLAG="$W/release_$NAME"; rm -f "$FLAG"
cd "$R"
if [[ "$MODEL" == base ]]; then
  MARGS=(--model Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306
         --tokenizer-revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306)
elif [[ "$MODEL" == granite ]]; then   # Paper 1 PT-R5 (D-078): second model family, pinned revision
  MARGS=(--model ibm-granite/granite-3.1-2b-instruct --revision bbc2aed595bd38bd770263dc3ab831db9794441d
         --tokenizer-revision bbc2aed595bd38bd770263dc3ab831db9794441d)
else
  MARGS=(--model "$MODEL")
  sha256sum "$MODEL/model.safetensors" | tee "runs/serve_$NAME.weights_sha256"
fi
LARGS=(); OK=()
for kv in "$@"; do   # adapters that do not exist (e.g. a GRPO run stopped by its time limit) are skipped, not fatal
  if test -f "${kv#*=}/adapter_model.safetensors"; then OK+=("$kv"); else echo "skipping missing adapter ${kv}"; fi
done
if [[ ${#OK[@]} -gt 0 ]]; then
  sha256sum $(for kv in "${OK[@]}"; do echo "${kv#*=}/adapter_model.safetensors"; done) | tee "runs/serve_$NAME.adapters_sha256"
  LARGS=(--enable-lora --max-lora-rank 16 --max-loras 4 --max-cpu-loras 16 --lora-modules "${OK[@]}")
fi
.venv-gpu/bin/python -m vllm.entrypoints.openai.api_server "${MARGS[@]}" "${LARGS[@]}" --served-model-name "$NAME" \
  --host 127.0.0.1 --port 8100 --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.85 \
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
