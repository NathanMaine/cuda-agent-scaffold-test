#!/usr/bin/env bash
# One-shot rerun of the 8 Qwen tasks that hit the vLLM endpoint crash of
# 2026-09-01 ~17:22 UTC (during task 21). Per the prereg, infrastructure
# failures allow at most one restart from scratch per task; --force clears the
# failed attempts. These restarts are infra restarts; note it in the results
# file (the driver itself cannot distinguish).
set -uo pipefail
cd "$(dirname "$0")"

TASKS=(
  "21_Sigmoid.py"
  "31_ELU.py"
  "41_Max_Pooling_1D.py"
  "51_Argmax_over_a_dimension.py"
  "61_conv_transposed_3D__square_input__square_kernel.py"
  "71_conv_transposed_2D__asymmetric_input__square_kernel.py"
  "81_conv_transposed_2D_asymmetric_input_square_kernel___dilated____padded____strided__.py"
  "91_cumsum_reverse.py"
)

START=$(date +%s)
echo "PHASE2_QWEN_RERUN_START $(date '+%Y-%m-%dT%H:%M:%S%z')"
for t in "${TASKS[@]}"; do
  echo "=== RETRY TASK $t ==="
  python3 phase2_driver_qwen.py --task "$t" --force
  echo "=== EXIT $? for $t ==="
done
END=$(date +%s)
echo "PHASE2_QWEN_RERUN_DONE $((END - START))s"
