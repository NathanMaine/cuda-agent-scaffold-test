# Phase 1 preregistration: torch.compile baselines on GB10 (sm_121)

Frozen 2026-08-19 BEFORE any Phase 1 run. Commit hash of this file is the freeze proof.

## Hypotheses
- H1: torch.compile compiles and runs correctly (max abs diff < 1e-3 vs eager) on all 10
  selected KernelBench Level-1 tasks on sm_121/aarch64/CUDA 13. Any failure is a
  portability finding worth reporting on its own.
- H2 (weak prior): torch.compile is faster than eager on a majority of the 10 tasks.
  No numeric prediction; this phase establishes the denominators the CUDA Agent paper
  measures against.

## Task selection rule (no cherry-picking)
Every tenth problem by number from KernelBench level1: problems 1, 11, 21, 31, 41, 51,
61, 71, 81, 91. Exact files:
1_Square_matrix_multiplication_.py, 11_4D_tensor_matrix_multiplication.py, 21_Sigmoid.py,
31_ELU.py, 41_Max_Pooling_1D.py, 51_Argmax_over_a_dimension.py,
61_conv_transposed_3D__square_input__square_kernel.py,
71_conv_transposed_2D__asymmetric_input__square_kernel.py,
81_conv_transposed_2D_asymmetric_input_square_kernel___dilated____padded____strided__.py,
91_cumsum_reverse.py

## Method (scripts/phase1_baseline.py, run on the Spark)
- fp32 defaults as shipped by KernelBench; seed 42; torch.no_grad throughout.
- Same model instance for eager and compiled paths (weight-identical comparison).
- Timing: CUDA events, 10 warmup iters, then 3 reps of 100 timed iters; report all 3
  per-rep means. Compile wall time = duration of the first compiled call.
- Correctness: max abs diff of compiled output vs eager output on identical inputs.
- Per-task try/except; a task error is recorded, not retried.

## Decision rules
- A task counts as "compile works" iff no exception and max abs diff < 1e-3.
- "compile faster" iff mean(compile reps) < mean(eager reps).
- Report all 10 tasks regardless of outcome. No task substitution after the fact.
