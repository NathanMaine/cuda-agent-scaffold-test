# Outcomes: what could have happened, what did, and what you can claim

## The outcome space, defined before the runs

| Pattern | Meaning |
|---|---|
| Neither driver gets kernels through verification | The scaffold does not transfer at all; environment alone is not enough to operate the loop |
| Both drivers pass verification but neither beats compile | Scaffold buys correctness, not speed; the speed lift is what the RL training provides |
| Both drivers beat compile at similar rates | The scaffold is the main lever; model capability is secondary; the paper's environment does most of the work |
| Frontier driver beats compile much more than the local driver | Scaffold helps, but capability dominates; the environment is a multiplier on model quality, not a replacement for it |

## What actually happened

- Phase 0: harness ports to GB10 with zero code changes (only PATH + ninja).
  Stronger portability than expected.
- Phase 1: H1 REJECTED (task 91 cumsum deviates 7.2e-02 from eager under
  torch.compile, gate was 1e-3). H2 REJECTED (compile faster on 4/10, median
  parity, 30% regression on conv-t 71, strongest GEMM autotune path self-disables
  on GB10 for lack of SMs). torch.compile is a WEAK baseline on this hardware.
- Phase 2, Qwen 27B: verification 7/10 (both transposed-conv tasks never solved,
  argmax regressed at the end), faster than compile 2/10 (both matmuls: 2.10x and
  1.56x), geomean 0.65x. H3 PASS, H4 PASS.
- Phase 2, claude-opus-4-6: verification 10/10 including both transposed-conv
  tasks, faster than compile 4/10 (matmul 2.20x, conv-t asym 1.84x, dilated
  conv-t 1.56x, cumsum 1.85x), geomean 1.20x. H3 PASS, H4 PASS, H5 CONFIRMED.
- Pattern match: row 4. The scaffold lifts both, capability dominates.

## What you CAN claim (with the data behind each)

1. The released harness is portable to sm_121/aarch64/CUDA 13 with zero code
   changes (phase0 results file).
2. On GB10, torch.compile is a weak and uneven baseline: median parity with
   eager, task-dependent regressions, best GEMM path disabled (phase1 files).
   "Faster than torch.compile" is hardware-relative, not an absolute quality bar.
3. The scaffold lifts non-RL models: both drivers produced verified kernels and
   compile-beating kernels on a preregistered subset, with full transcripts
   (phase2 results + data tree).
4. The lift is capability-dependent: 10/10 vs 7/10 correctness, 4/10 vs 2/10
   faster-rate, geomean 1.20x vs 0.65x, same protocol, same caps (summary.json).
5. Even a frontier non-RL driver reaches 40% faster-rate against a weak compile
   baseline, far below the paper's reported 100% (phase2 results, reading section).
6. Task 91's deviation reproduces across three independent implementations
   (torch.compile, Qwen kernel, Claude kernel all ~7e-2 from eager), supporting
   accumulation-order divergence over any implementation error (exploratory note).

## What you CANNOT claim (guardrails for the writeup)

- Nothing about the paper's RL model. No weights were released; their model-level
  numbers are unconfirmed and unrefuted by this study.
- No reproduction of the 100%/100%/92% faster-rates. Different hardware, different
  models, 10-task subset.
- No contamination verdict. KernelBench is public; whether either driver saw it in
  training is untestable here; it belongs in limitations.
- No generality beyond Level-1 every-tenth tasks on one GPU.
- The 4/10 faster-rate uses the official numerators only; Claude task 11's final
  artifact does not compile and its 1.55x win exists only as the labeled
  secondary measure (best_verified_state_timing.json).

## Anomalies worth a paragraph each

1. GB10 compile weakness and max_autotune_gemm self-disabling (denominator story).
2. Transposed convs as the correctness wall for the local model (61, 71), solved
   for correctness but not speed by the frontier model.
3. Task 91 numerics (above).
4. The external root-level container stop at 12:21:34 CDT with a content-identical
   model repin in the same minute; how it was found; why it does not affect the
   data (exploratory ops note, docker-events log).
5. Claude task 11's kernel-code-in-a-.cpp failure mode and the compile.py behavior
   of deleting the previous .so before rebuilding (harness design note).
