#!/usr/bin/env bash
# Pull Phase 2 Driver A data from the Spark into results/phase2/ in this repo.
# Driver B data lands here directly. Safe to rerun; rsync is additive.
set -uo pipefail
cd "$(dirname "$0")/.."

SPARK="${SPARK:?set SPARK to user@host of your DGX Spark}"
mkdir -p results/phase2

rsync -a --exclude build --exclude __pycache__ --exclude claude_cwd \
  "$SPARK:~/cuda-agent-testbed/phase2/results/qwen/" results/phase2/qwen/
# Driver B data lands locally during the run; this merge picks up the Spark-side
# quiescent retime files written after the pass. axpby is the smoke workspace.
rsync -a --exclude build --exclude __pycache__ --exclude claude_cwd --exclude axpby \
  "$SPARK:~/cuda-agent-testbed/phase2/results/claude/" results/phase2/claude/
rsync -a "$SPARK:~/cuda-agent-testbed/phase2/results/run-log.jsonl" \
  results/phase2/run-log-spark.jsonl 2>/dev/null || true
rsync -a "$SPARK:~/cuda-agent-testbed/phase2/qwen-counted-run.log" \
  results/phase2/ 2>/dev/null || true
rsync -a "$SPARK:~/cuda-agent-testbed/phase2/qwen-rerun.log" \
  results/phase2/ 2>/dev/null || true
echo "PULL_DONE $(date '+%Y-%m-%dT%H:%M:%S%z')"
