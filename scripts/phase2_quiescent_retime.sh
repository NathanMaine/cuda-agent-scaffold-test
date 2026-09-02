#!/usr/bin/env bash
# Quiescent retime sweep. Runs AFTER all Phase 2 runs finish, when the only GPU
# load is the resident vLLM endpoint. For every completed (driver, task)
# workspace with a compiled extension and model_new.py, it runs the Phase 1
# official timing method and writes official_timing_quiescent.json next to the
# at-task-end measurement. Both files are kept; the results file states which
# is cited.
set -uo pipefail
cd "$(dirname "$0")"

for driver in qwen claude; do
  [ -d "results/$driver" ] || continue
  for d in results/$driver/*/; do
    task=$(basename "$d")
    ws="$d/workspace"
    [ "$task" = "axpby" ] && continue
    [ -f "$ws/cuda_extension.so" ] || continue
    [ -f "$ws/model_new.py" ] || continue
    echo "=== RETIME $driver/$task ==="
    python3 phase2_official_time.py --workspace "$ws" --task "$task.py" \
      > "$d/official_timing_quiescent.json"
    python3 -c "
import json
o = json.load(open('$d/official_timing_quiescent.json'))
print(json.dumps({k: o.get(k) for k in ('kernel_mean_ms', 'eager_mean_ms', 'max_abs_diff', 'error')}))"
  done
done
echo "QUIESCENT_SWEEP_DONE $(date '+%Y-%m-%dT%H:%M:%S%z')"
