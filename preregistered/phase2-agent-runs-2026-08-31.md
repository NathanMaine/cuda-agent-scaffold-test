# Phase 2 preregistration: agent runs on GB10 (sm_121)

Frozen 2026-08-31 BEFORE any Phase 2 run. The commit hash of this file is the freeze
proof. Builds on Phase 1 prereg 2f8274d, amendment 1 568c40c, Phase 1 results in
results/phase1-baselines-sm121-2026-08-19.md (+ .jsonl), and the harness review
recorded in STATUS.md (pickup guide items 5 and 6).

## What is tested
Whether the paper's environment (agent_workdir, SKILL.md, compile/verify/profile
harness) lifts a NON-RL model on KernelBench Level-1 tasks on GB10, and whether any
lift depends on the driver. The paper's model weights were not released; nothing here
tests their model.

## Hypotheses
- H3 (correctness): for EACH driver separately, at least 1 of the 10 tasks ends with
  a final kernel that passes harness verification.
- H4 (lift): for EACH driver separately, at least 1 of the 10 tasks beats its Phase 1
  torch.compile mean on the official timing method.
- H5 (driver comparison, weak prior): Claude faster-rate >= local Qwen faster-rate.
  Directional; the difference and the per-task table are reported either way.

## Tasks (no substitution, no reordering)
The same 10 files as Phase 1:
1_Square_matrix_multiplication_.py, 11_4D_tensor_matrix_multiplication.py,
21_Sigmoid.py, 31_ELU.py, 41_Max_Pooling_1D.py, 51_Argmax_over_a_dimension.py,
61_conv_transposed_3D__square_input__square_kernel.py,
71_conv_transposed_2D__asymmetric_input__square_kernel.py,
81_conv_transposed_2D_asymmetric_input_square_kernel___dilated____padded____strided__.py,
91_cumsum_reverse.py
Task 91 is included although its torch.compile denominator failed the Phase 1 1e-3
gate. Every aggregate metric is reported BOTH with and without task 91, declared here
in advance, not after seeing results.

## Drivers, budget, stopping
- Driver A (local): Qwen3.8-27B NVFP4 via vLLM on the Spark. Identity pinned:
  unsloth/Qwen3.8-27B-NVFP4, revision 9e3d73c76eddb75f795cc24ccfbc5affe41c66bd,
  served name qwen38-27b-unsloth-nvfp4, endpoint http://<spark-lan-ip>:8000/v1, vLLM
  version string and image digest per docs/spark-vllm-qwen38/RUNBOOK.md. Thinking
  off (the endpoint default).
- Driver B (frontier): Claude via Claude Code. Model id recorded in meta. Driver B
  executes the same loop commands on the Spark; only the driver's own compute is
  off-box.
- Iteration cap: 8 per (driver, task). One iteration = one driver code action + one
  compile attempt + (compile permitting) verification + profiling. A failed compile
  consumes the iteration.
- Stopping: cap reached, or the driver explicitly declares completion (SKILL.md's
  final cleanup step). The stop reason is recorded.
- Wall cap: 120 minutes per (driver, task). On timeout the task stops and is scored
  on its last state; all data collected to that point is kept.
- Retries: never for agent-caused failures. For infrastructure failures only (host
  crash, endpoint down, ssh drop): at most one restart from scratch per task, flagged
  infra_restart in meta.

## Workspace (per driver, per task)
Built by scripts/phase2_workspace.py:
- Copy of upstream-cuda-agent/agent_workdir.
- model.py replaced by the task file.
- kernels/ emptied; model_new.py removed.
- binding.cpp, binding_registry.h, utils/ untouched.
- SKILL.md adapted, minimal and documented: sudo removed from the loop commands, and
  TORCH_CUDA_ARCH_LIST=9.0 removed from the compile command (wrong on the Spark;
  Phase 0 compiled, loaded, and ran fine with nothing set). The diff between the
  adapted and upstream SKILL.md is saved with the transcripts. All other SKILL.md
  text stays verbatim.
- Environment: PATH=/usr/local/cuda/bin:$HOME/.local/bin:$PATH,
  CUDA_HOME=/usr/local/cuda, TORCHINDUCTOR_COMPILE_THREADS=1 (fork-pool deadlock).

## Metrics
- Pass rate: fraction of tasks whose final kernel passes harness verification
  (utils/verification.py, atol/rtol 1e-2, 5 checks).
- Faster-rate (primary): fraction of tasks with official kernel time < the Phase 1
  torch.compile mean for that task. Denominators come from
  results/phase1-baselines-sm121-2026-08-19.jsonl and are NOT re-measured.
- Faster-rate (secondary): same comparison against the Phase 1 eager means.
- Geomean speedup vs compile, over all 10 tasks and over the 9 tasks excluding
  task 91; both reported.
- Per task also recorded: iterations used, stop reason, wall time, compile attempts,
  max abs diff vs eager at official timing.

## Official timing method (the numerator)
Per (driver, task) with a final kernel: load the workspace's model.py and
model_new.py, initialize ModelNew with Model's state_dict as utils/verification.py
does, inputs from the task's get_inputs() under seed 42, fp32 KernelBench defaults,
torch.no_grad. Timing: CUDA events, 10 warmup iters, 3 reps x 100 timed iters, all
per-rep means recorded, as in scripts/phase1_baseline.py. Only the final kernel is
re-timed, never intermediate attempts. Max abs diff vs eager is computed there too
(Phase 1 style, alongside the harness 1e-2 gate; both numbers reported).
In-loop numbers from utils/profiling.py (torch.profiler device-time) are logged as
the feedback the driver saw, but are NOT the official metric: their method differs
from the Phase 1 denominators. Runs are bare-metal on the Spark (no container), same
stack as Phase 1.

## Data collection (keep everything)
Layout: results/phase2/<driver>/<task>/
- meta.json: driver id and version, task, cap, iterations used, stop reason, wall
  time, compile attempts, endpoint state at task start and before official timing,
  infra_restart flag.
- transcript.jsonl: every driver message and every tool/command result the driver
  saw, timestamped. For Driver A: full API payloads (messages, tokens, latency).
  For Driver B: the Claude Code session export.
- iteration-NN/: code snapshot (kernels/ + model_new.py), compile stdout + stderr +
  exit code + wall time, verification stdout + exit code, profiling stdout.
- final/: final kernels/, model_new.py, and the SKILL.md adaptation diff.
- official_timing.json: per-rep values, mean, std, max_abs_diff.
Plus results/phase2/run-log.jsonl (one summary line per task attempt) and
results/phase2/versions-<date>.txt (version blocks, start and end of each run day).
Failures are data: compile errors, verification failures, and timeouts are kept in
full and never discarded.

## Version freeze and endpoint state
No package upgrades on the Spark between the first and the last Phase 2 run. The
version block (torch, CUDA, driver, python, ninja, vLLM version string, image
digest, model revision) is recorded at the start and end of each run day. The vLLM
endpoint stays up during runs (the loop depends on it); its state is confirmed via
/v1/models at every task start and before every official timing run, and the result
is logged.

## Decision rules
- All 10 tasks are attempted by both drivers regardless of intermediate outcomes.
- H3 PASSES per driver iff pass rate >= 1/10, else REJECTED.
- H4 PASSES per driver iff faster-rate (primary) >= 1/10, else REJECTED.
- H5 CONFIRMED iff Claude faster-rate >= Qwen faster-rate, else VIOLATED; the
  per-task table is reported either way.
- The results file carries the full reproducibility disclosure block (README.md) and
  the mandatory limitations, including: single hardware, the weak GB10 compile
  baseline found in Phase 1, the task-91 denominator issue, the two documented
  SKILL.md adaptations, the thinking-off default, and GPU sharing between the
  serving stack and benchmark runs.
