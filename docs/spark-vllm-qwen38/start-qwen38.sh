#!/usr/bin/env bash
# Serve Qwen3.8-27B-NVFP4 on the DGX Spark (GB10 / sm_121a).
#
# Reproduces the container that ran from 2026-08-16, with ONE change:
#   --kv-cache-memory=21474836480  (20 GiB)
# Rationale: --gpu-memory-utilization does not bound the KV allocation on GB10.
# At 0.65 it sized 53.28 GiB of KV (1,529,669 tokens). Peak observed usage over
# 21 h / 3,170 samples was 12.4% (~189,679 tokens). 20 GiB holds ~574,000 tokens,
# still 3x the observed peak, and returns ~33 GiB to the box.
#
# 2026-08-26: added --default-chat-template-kwargs '{"enable_thinking": false}'
#   Thinking off by default (Nathan's decision): the Unsloth app has no
#   off-switch and adaptive thinking burned the 8192-token budget on a long
#   task. Clients that want thinking pass chat_template_kwargs explicitly.
set -euo pipefail

NAME=qwen3.8-27b-nvfp4
IMAGE=vllm/vllm-openai:nightly-aarch64
VENDOR=~/qwen3.8localtest/vendor/Qwen3.8-27B-DGX-Spark-RTX-6000
KV_CACHE_BYTES=21474836480   # 20 GiB

docker rm -f "$NAME" 2>/dev/null || true

docker run -d \
  --name "$NAME" \
  --restart unless-stopped \
  --entrypoint vllm \
  --gpus all \
  --network host \
  --ipc host \
  --privileged \
  -v "$VENDOR/.cache/triton:/root/.triton" \
  -v "$VENDOR/.cache/huggingface:/root/.cache/huggingface" \
  -e VLLM_TARGET_DEVICE=cuda \
  -e VLLM_FLOAT32_MATMUL_PRECISION=high \
  -e CUTE_DSL_ARCH=sm_121a \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  -e HF_HOME=/root/.cache/huggingface \
  -e TRITON_CACHE_DIR=/root/.triton \
  "$IMAGE" \
  serve unsloth/Qwen3.8-27B-NVFP4 \
    --served-model-name qwen38-27b-unsloth-nvfp4 \
    --host 0.0.0.0 --port 8000 \
    --tensor-parallel-size 1 \
    --trust-remote-code \
    --quantization compressed-tensors \
    --attention-backend triton_attn \
    --gpu-memory-utilization 0.65 \
    --kv-cache-memory=$KV_CACHE_BYTES \
    --max-model-len 262144 \
    --max-num-seqs 4 \
    --max-num-batched-tokens 8192 \
    --enable-chunked-prefill \
    --enable-prefix-caching \
    --skip-mm-profiling \
    --reasoning-parser qwen3 \
    --tool-call-parser qwen3_coder \
    --enable-auto-tool-choice \
    --media-io-kwargs '{"video": {"num_frames": -1}}' \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}' \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --compilation-config '{"cudagraph_mode": "PIECEWISE"}'

echo "started $NAME; tail with: docker logs -f $NAME"
