#!/usr/bin/env bash
set -euo pipefail

PHASE=${1:?target|dflash-k7|dflash-k15|dflash-k15-c64}
MODEL=/mnt/nvme2/models/Laguna-S-2.1-INT4
DRAFT=/mnt/nvme2/models/Laguna-S-2.1-DFlash-INT4
VLLM=/mnt/nvme2/engines/vllm-env-025/bin/vllm
OUT=/home/alexey/benchmarks/laguna-s-2.1-dflash-2026-07-22
PORT=8001

export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export HF_HOME=/mnt/ssd/hf_cache
export VLLM_CACHE_ROOT=/mnt/ssd/caches/vllm
# DFlash's late FlashInfer workspace allocation otherwise lands behind a
# fragmented PyTorch arena after KV profiling at gpu-memory-utilization=0.95.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

spec=()
batch_args=()
gpu_util=0.95
max_model_len=262144
case "$PHASE" in
  target) ;;
  dflash-k7)
    if [[ ${LAGUNA_DFLASH_PROFILE:-main} == full262 ]]; then
      gpu_util=0.8805
    else
      gpu_util=0.85
      max_model_len=131456
    fi
    spec=(--speculative-config "{\"model\":\"$DRAFT\",\"num_speculative_tokens\":7,\"method\":\"dflash\"}")
    ;;
  dflash-k15)
    if [[ ${LAGUNA_DFLASH_PROFILE:-main} == full262 ]]; then
      gpu_util=0.8805
    else
      gpu_util=0.833
      max_model_len=131456
    fi
    spec=(--speculative-config "{\"model\":\"$DRAFT\",\"num_speculative_tokens\":15,\"method\":\"dflash\"}")
    ;;
  dflash-k15-c64)
    gpu_util=0.815
    max_model_len=32768
    spec=(--speculative-config "{\"model\":\"$DRAFT\",\"num_speculative_tokens\":15,\"method\":\"dflash\"}")
    ;;
  *) echo "unknown phase: $PHASE" >&2; exit 2 ;;
esac

if [[ -n ${LAGUNA_MAX_BATCHED_TOKENS:-} ]]; then
  batch_args=(--max-num-batched-tokens "$LAGUNA_MAX_BATCHED_TOKENS")
fi

mkdir -p "$OUT/$PHASE"
exec "$VLLM" serve "$MODEL" \
  --trust-remote-code \
  --tensor-parallel-size 4 \
  --max-model-len "$max_model_len" \
  --gpu-memory-utilization "$gpu_util" \
  --max-num-seqs 64 \
  --max-cudagraph-capture-size 64 \
  --kv-cache-dtype fp8 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser poolside_v1 \
  --reasoning-parser poolside_v1 \
  --served-model-name laguna default \
  --default-chat-template-kwargs '{"enable_thinking":true}' \
  --host 0.0.0.0 \
  --port "$PORT" \
  --no-enable-log-requests \
  "${batch_args[@]}" \
  "${spec[@]}"
