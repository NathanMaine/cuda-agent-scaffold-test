#!/usr/bin/env bash
# Phase 2 Driver A: run all 10 preregistered tasks sequentially on the Spark.
# A failing task must not stop the run; every outcome is data (prereg).
set -uo pipefail
cd "$(dirname "$0")"

TASKS=(
  "1_Square_matrix_multiplication_.py"
  "11_4D_tensor_matrix_multiplication.py"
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
echo "PHASE2_QWEN_START $(date -Is)"
for t in "${TASKS[@]}"; do
  echo "=== TASK $t ==="
  python3 phase2_driver_qwen.py --task "$t" "$@"
  echo "=== EXIT $? for $t ==="
done
END=$(date +%s)
echo "PHASE2_QWEN_DONE $((END - START))s"
