#!/usr/bin/env bash
# Phase 2 Driver B: run all 10 preregistered tasks sequentially from this Mac,
# Claude via headless Claude Code, model tier per --model (default opus, per
# the 2026-09-01 decision recorded in STATUS.md). A failing task must not stop
# the run; every outcome is data (prereg).
set -uo pipefail
cd "$(dirname "$0")"

MODEL="${PHASE2_CLAUDE_MODEL:-opus}"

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
echo "PHASE2_CLAUDE_START $(date "+%Y-%m-%dT%H:%M:%S%z") model=$MODEL"
for t in "${TASKS[@]}"; do
  echo "=== TASK $t ==="
  python3 phase2_driver_claude.py --task "$t" --model "$MODEL" "$@"
  echo "=== EXIT $? for $t ==="
done
END=$(date +%s)
echo "PHASE2_CLAUDE_DONE $((END - START))s"
