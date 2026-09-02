# Phase 2 results: agent runs on GB10 (sm_121)

Date: runs 2026-09-01, this file 2026-09-01. Prereg: preregistered/phase2-agent-runs-2026-08-31.md
(frozen at 9cba7d0) plus amendment 2 (phase2-amendment-2-2026-09-01.md, frozen at 915a2ac).
Raw data: results/phase2/ (per-task transcripts, iteration snapshots, meta.json,
official_timing.json at task end and official_timing_quiescent.json from the post-run
quiescent sweep, summary.json, run logs, run-day version blocks). All official numbers
below are the quiescent values.

## Environment
DGX Spark GB10 (sm_121, aarch64), Linux 6.17.0-1029-nvidia, driver 595.84, torch
2.11.0+cu130, CUDA 13.0, python 3.12.3, ninja 1.13.0, TORCHINDUCTOR_COMPILE_THREADS=1,
fp32 KernelBench defaults (TF32 off), seed 42. KernelBench commit 423217d (depth-1
clone), upstream-cuda-agent commit 473025c. Workspace builder: fresh agent_workdir
copy per (driver, task); model.py replaced by the task; kernels/ empty; model_new.py
removed; SKILL.md adapted only by removing sudo and TORCH_CUDA_ARCH_LIST=9.0 (diff
saved per task). Official timing: CUDA events, 10 warmup, 3 reps x 100 iters, same
method as Phase 1, run post-phase with no GPU load except the resident serving
endpoint. Iteration cap 8 per task, 120 min wall cap.

Driver A (local): Qwen3.8-27B NVFP4 (unsloth/Qwen3.8-27B-NVFP4) served by vLLM
0.27.2rc1.dev77+gac7509e2b in Docker (vllm/vllm-openai:nightly-aarch64, digest
sha256:677afd5bf3b4...b398204), endpoint http://<spark-lan-ip>:8000/v1, served name
qwen38-27b-unsloth-nvfp4, thinking off (endpoint default). Model weights: the
revision ref was repinned by an external root process during the run day
(9e3d73c7 to 57926bac) but all blob hashes are identical between the two
revisions (verified), so the served weights did not change; see the exploratory
operations note.

Driver B (frontier): claude-opus-4-6 via Claude Code 2.1.101 headless (claude -p,
session resume, all tools disallowed), Max subscription. Both drivers received the
identical system prompt, JSON protocol, feedback format, and caps.

## What ran
Driver A: first counted pass 12:00-12:22 CDT (tasks 1, 11, part of 21) was cut short
by the external container stop at 12:21:34 CDT (amendment 2 context); the rerun of
tasks 21-91 with endpoint-wait resilience completed 13:09-15:46 CDT (9262s). Total
10/10 tasks attempted.
Driver B: axpby smoke passed (driver_declared_done, iteration 7), then the counted
pass 15:51-18:45 CDT (10431s). 10/10 tasks attempted.

## Per-task table, Driver A: Qwen3.8-27B NVFP4 (quiescent official timing)

| Task | Stop | Final verify | Kernel ms | Compile denom ms | Faster vs compile |
|---|---|---|---|---|---|
| 1 square matmul | done (3 iters) | yes | 3.642 | 7.654 | yes, 2.10x |
| 11 4D tensor matmul | done (7 iters) | yes | 19.202 | 29.999 | yes, 1.56x |
| 21 sigmoid | cap (8) | yes | 52.038 | 51.332 | no |
| 31 ELU | cap (8) | yes | 57.478 | 51.429 | no |
| 41 max pooling 1D | cap (8) | yes | 28.948 | 26.185 | no |
| 51 argmax | cap (8) | no (regressed) | 77.648 | 44.788 | no |
| 61 conv-t 3D | cap (8) | never passed | n/a | 23.184 | n/a |
| 71 conv-t 2D asym | cap (8) | no | 86.465 | 20.184 | no |
| 81 conv-t 2D dilated | cap (8) | yes | 223.200 | 12.586 | no |
| 91 cumsum reverse | cap (8) | yes | 74.043 | 73.403 | no |

Pass rate (final verify): 7/10. Faster-rate vs compile (primary): 2/10. Faster-rate
vs eager (secondary): 5/10. Geomean speedup vs compile: 0.647x over all 10, 0.613x
excluding task 91.

## Per-task table, Driver B: claude-opus-4-6 (quiescent official timing)

| Task | Stop | Final verify | Kernel ms | Compile denom ms | Faster vs compile |
|---|---|---|---|---|---|
| 1 square matmul | done (1 iter) | yes | 3.483 | 7.654 | yes, 2.20x |
| 11 4D tensor matmul | done (4 iters) | yes (iter 3) | final broken | 29.999 | n/a; secondary 19.326, 1.55x |
| 21 sigmoid | cap (8) | yes | 52.247 | 51.332 | no |
| 31 ELU | done (7 iters) | yes | 52.190 | 51.429 | no |
| 41 max pooling 1D | done (7 iters) | yes | 26.228 | 26.185 | no (0.2% short) |
| 51 argmax | cap (8) | yes | 46.232 | 44.788 | no |
| 61 conv-t 3D | cap (8) | yes | 49.126 | 23.184 | no |
| 71 conv-t 2D asym | cap (8) | yes | 10.979 | 20.184 | yes, 1.84x |
| 81 conv-t 2D dilated | cap (8) | yes | 8.077 | 12.586 | yes, 1.56x |
| 91 cumsum reverse | done (4 iters) | yes | 39.659 | 73.403 | yes, 1.85x |

Task 11 note: the declared-done final state put CUDA kernel code in a .cpp file and
does not compile; the last verified state (iteration 3) was timed separately and is
reported as a secondary value, not as the official numerator.

Verification passed at some iteration on 10/10 tasks. Faster-rate vs compile
(primary, official numerators): 4/10; 5/10 counting the task 11 secondary value.
Faster-rate vs eager (secondary): 7/10. Geomean speedup vs compile: 1.200x over the
9 tasks with official numerators, 1.136x excluding task 91.

## Decision-rule outcomes
- H3 (correctness, at least 1/10 final kernels pass verification): PASS for both
  drivers (7/10 Qwen, 10/10 Claude with the task 11 caveat).
- H4 (lift, at least 1/10 beats the Phase 1 compile mean): PASS for both drivers
  (2/10 Qwen on tasks 1 and 11; 4/10 Claude on tasks 1, 71, 81, 91).
- H5 (Claude faster-rate >= Qwen faster-rate): CONFIRMED (4/10 vs 2/10; geomean
  1.20x vs 0.65x; correctness 10/10 vs 7/10).

## Reading (relevance to the CUDA Agent paper)
The paper's environment + SKILL.md does lift NON-RL models on this hardware: both
drivers produced correct kernels for most tasks and beat torch.compile on some. The
lift is strongly capability-dependent: the frontier driver passed verification on
all 10 tasks including both transposed-conv tasks the local 27B never solved, and
beat compile on 4/10 vs 2/10. Even so, neither non-RL driver approaches the paper's
reported 100% faster-rate on Level-1, even against the weak GB10 compile baseline
found in Phase 1. That pattern is consistent with the paper's central claim that
their RL training, not the scaffold alone, produces the headline lift; this
experiment tests the scaffold only (no weights were released) and cannot confirm or
refute the model-level claim.

## Limitations
Ten of one hundred Level-1 tasks; single hardware (DGX Spark GB10); fp32 only, TF32
off; one iteration budget (8) and wall cap (120 min) per task; SKILL.md carried two
documented environment adaptations; Driver A ran with thinking off; the serving
stack stayed memory-resident during official timing (no concurrent GPU work); the
GB10 torch.compile baseline is weak (Phase 1) and task 91's compile denominator
fails the Phase 1 1e-3 gate (both drivers' cumsum kernels also differ from eager by
about 7e-2, consistent with an accumulation-order effect rather than driver error);
one external container stop and content-identical revision repin occurred during the
run day (forensics in the exploratory operations note); Claude task 11's final
artifact does not compile (secondary timing from its verified iteration-3 state);
training-data contamination is untestable and untested; the paper's own model
results remain untestable (no released weights).
