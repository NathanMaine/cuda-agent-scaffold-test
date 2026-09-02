# Phase 1 results: torch.compile baselines on GB10 (sm_121)

Date: 2026-08-19. Prereg: preregistered/phase1-baselines-2026-08-19.md (frozen at 2f8274d)
plus amendment 1 (568c40c: COMPILE_THREADS=1, per-task subprocess, 900 s timeout).
Raw data: phase1-baselines-sm121-2026-08-19.jsonl. All 10 tasks ran; no errors, no timeouts.

## Environment
DGX Spark GB10 (sm_121, aarch64), driver 595.84, torch 2.11.0+cu130, CUDA 13.0,
python 3.12.3, ninja 1.13.0, TORCHINDUCTOR_COMPILE_THREADS=1, fp32 KernelBench defaults
(TF32 not enabled), seed 42, CUDA-event timing, 10 warmup + 3 reps x 100 iters,
same model instance for eager and compiled paths. KernelBench commit: see repo clone
(depth-1, 2026-08-19). Inductor warning on GEMM tasks: "Not enough SMs to use
max_autotune_gemm mode" (its strongest GEMM path self-disables on GB10).

## Per-task table (mean of 3 reps, ms/iter)

| Task | Eager | Compile | Ratio (eager/compile) | Max abs diff | Verdict |
|---|---|---|---|---|---|
| 1 square matmul | 7.582 | 7.654 | 0.99x | 0.0 | compile slower |
| 11 4D tensor matmul | 29.836 | 29.999 | 0.99x | 0.0 | compile slower |
| 21 sigmoid | 52.919 | 51.332 | 1.03x | 1.2e-07 | compile faster |
| 31 ELU | 53.014 | 51.429 | 1.03x | 0.0 | compile faster |
| 41 max pooling 1D | 54.266 | 26.185 | 2.07x | 0.0 | compile faster |
| 51 argmax | 43.885 | 44.788 | 0.98x | 0.0 | compile slower |
| 61 conv-t 3D | 23.174 | 23.184 | 1.00x | 0.0 | tie / slower |
| 71 conv-t 2D asym | 15.560 | 20.184 | 0.77x | 0.0 | compile 30% SLOWER |
| 81 conv-t 2D dilated | 12.312 | 12.586 | 0.98x | 0.0 | compile slower |
| 91 cumsum reverse | 113.866 | 73.403 | 1.55x | 7.2e-02 | fails correctness gate |

Geomean ratio 1.10x (dominated by the max-pool outlier); median ratio 1.00x.

## Decision-rule outcomes
- H1 (compile works, max abs diff < 1e-3, all 10): REJECTED. 9/10 pass. Task 91
  (cumsum_reverse) produced max abs diff 7.2e-02, over the preregistered gate by two
  orders of magnitude. Likely fp32 accumulation-order divergence in a long scan (a
  plausible benign cause), but the frozen rule does not care about plausible: on this
  stack, torch.compile changes cumsum numerics beyond 1e-3.
- H2 (compile faster on a majority): REJECTED. Compile is faster on 4/10 (3/9 if the
  correctness-failing task is excluded), slower on 6, including a 30% regression on
  transposed conv 71.

## Reading (relevance to the CUDA Agent paper)
The paper reports 100%/100%/92% "faster than torch.compile" on KernelBench. On GB10,
torch.compile is a weak baseline: median parity with eager, its best GEMM autotune
path disabled for lack of SMs, and outright regressions on some convs. Two implications,
stated carefully: (1) their headline faster-rates would likely be EASIER to achieve on
this hardware, so nothing here contradicts the paper; (2) "faster than torch.compile"
is not hardware-portable evidence of kernel quality, since the denominator varies this
much by architecture. Phase 2's agent runs will use these numbers as denominators.

## Limitations
Ten tasks of one hundred, one GPU, fp32 only, TF32 off, no TORCHINDUCTOR mode tuning
(default mode; max-autotune not attempted), 3 reps per cell, single process env per
task. The task-91 correctness failure has not been root-caused; do not cite it as an
inductor bug until reproduced with a minimal case.
