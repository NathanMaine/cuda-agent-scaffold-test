# Thesis

## The claim under test

CUDA Agent: Large-Scale Agentic RL for High-Performance CUDA Kernel Generation
(ByteDance Seed + Tsinghua AIR, arXiv:2602.24286) reports that an RL-trained model,
operating inside their agent environment (SKILL.md plus compile/verify/profile
harness), beats torch.compile on 100% / 100% / 92% of KernelBench Level 1/2/3, and
leads Claude Opus 4.5 and Gemini 3 Pro by about 40 points on Level 3.

## The problem

They released the environment, the harness, and the 6K training dataset. They did
not release the model weights. The headline claim (their RL model beats frontier
models) is therefore untestable by anyone. What IS testable is everything around
the model:

1. **Portability (Testable A).** Does their harness work at all on hardware they
   never evaluated? Their results were measured on unnamed hardware; we run on
   NVIDIA DGX Spark GB10 (sm_121, aarch64, unified memory), a machine their paper
   almost certainly never touched.
2. **Baseline reproduction (Testable B).** Does torch.compile behave on this
   hardware the way the paper's denominators imply? The paper measures "faster
   than torch.compile"; the denominator is part of the claim.
3. **Scaffold lift (Testable C), the core of this study.** Does their environment
   + SKILL.md lift a NON-RL model? Drive the exact loop with (a) a local
   Qwen3.8-27B NVFP4 served by vLLM on the Spark and (b) a frontier Claude
   (claude-opus-4-6) through Claude Code, same tasks, same caps, same protocol.
   This isolates the transferable part of the paper: the scaffold, not the
   weights.

## Hypotheses as preregistered

Phase 1: H1 compile is numerically correct on all 10 tasks (1e-3 gate); H2
compile beats eager on a majority. Phase 2: H3 each driver gets at least 1/10
tasks through verification; H4 each driver beats the Phase 1 compile mean on at
least 1/10; H5 Claude faster-rate >= Qwen faster-rate (directional).

## Why this design

- **Preregistration before every run** (frozen files in preregistered/, amendments
  method-only and dated) so no cherry-picking after seeing data.
- **Every-tenth task subset** (1, 11, ..., 91) chosen before any agent run, no
  substitution ever.
- **Identical protocol for both drivers** so H5 compares models, not harnesses:
  same system prompt, same JSON protocol, same iteration and wall caps, same
  feedback format, same timing method.
- **Denominators measured once (Phase 1) and never re-measured**, so the moving
  target cannot move.
- **Full data retention**: every transcript, every iteration snapshot, every
  failure kept. Failures are results.

## The one-sentence thesis

If the paper's scaffold alone can lift non-RL models close to the reported
faster-rates, the environment is doing most of the work; if it cannot, the RL
training is the load-bearing part of their claim, and the released artifacts are
necessary but not sufficient to reproduce the headline numbers.
