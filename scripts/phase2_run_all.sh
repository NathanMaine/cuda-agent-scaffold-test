#!/usr/bin/env bash
# Phase 2 counted runs, unattended. Sequence:
#   1. wait for any in-flight smoke to finish
#   2. record the run-day version block (prereg: start and end of each run day)
#   3. Driver A (Qwen) on the Spark, via setsid/nohup so it survives disconnects
#   4. Driver B (Claude, Opus tier) from this Mac
#   5. record the closing version block
# Run wrapped in caffeinate and keep this Mac on power:
#   nohup caffeinate -is bash scripts/phase2_run_all.sh > /tmp/phase2-run-all.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")"

SPARK="${SPARK:?set SPARK to user@host of your DGX Spark}"
RESULTS=../results/phase2
VERSIONS=$RESULTS/versions-$(date +%F).txt
mkdir -p "$RESULTS"

versions_snapshot() {
  local tag="$1"
  {
    echo "=== $tag $(date "+%Y-%m-%dT%H:%M:%S%z") ==="
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$SPARK" '
      export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$PATH
      python3 -c "import sys, torch; print(\"python\", sys.version.split()[0]); print(\"torch\", torch.__version__); print(\"cuda_runtime\", torch.version.cuda); print(\"gpu\", torch.cuda.get_device_name(0))" 2>&1
      echo "driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null)"
      echo "nvcc: $(nvcc --version 2>/dev/null | tail -1)"
      echo "ninja: $(ninja --version 2>/dev/null)"
      echo "endpoint: $(curl -s --max-time 5 http://127.0.0.1:8000/v1/models | head -c 300)"
      echo "model_revision: $(cat ~/qwen3.8localtest/vendor/Qwen3.8-27B-DGX-Spark-RTX-6000/.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-NVFP4/refs/main 2>/dev/null)"
    '
    echo "claude_code: $(claude --version 2>/dev/null)"
    echo "claude_model_flag: ${PHASE2_CLAUDE_MODEL:-opus}"
  } >> "$VERSIONS"
}

echo "PHASE2_RUN_ALL_START $(date "+%Y-%m-%dT%H:%M:%S%z")"

echo "STEP 1: waiting for any in-flight smoke to finish"
while pgrep -f phase2_driver_claude >/dev/null; do
  sleep 30
done
echo "smokes clear"

echo "STEP 2: recording run-day version block (start)"
versions_snapshot "RUN_DAY_START"

echo "STEP 3: launching Driver A (Qwen) on the Spark"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$SPARK" \
  'cd ~/cuda-agent-testbed/phase2 && setsid nohup bash phase2_run_qwen.sh > qwen-counted-run.log 2>&1 < /dev/null & echo LAUNCHED'
sleep 30
while true; do
  STATE=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$SPARK" \
    'pgrep -f phase2_run_qwen >/dev/null || pgrep -f phase2_driver_qwen >/dev/null; echo $?' 2>/dev/null || echo "sshfail")
  if [ "$STATE" = "1" ]; then
    break
  fi
  echo "Driver A still running ($(date "+%Y-%m-%dT%H:%M:%S%z"), state=$STATE)"
  sleep 120
done
echo "Driver A finished"

echo "STEP 4: running Driver B (Claude, Opus) locally"
bash phase2_run_claude.sh
echo "Driver B finished"

echo "STEP 5: recording closing version block"
versions_snapshot "RUN_DAY_END"

echo "PHASE2_RUN_ALL_DONE $(date "+%Y-%m-%dT%H:%M:%S%z")"
