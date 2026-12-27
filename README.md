# The Scaffold Is Not the Model

I ran an independent test of the **CUDA Agent** paper's released artifacts on
hardware the authors never evaluated: an NVIDIA DGX Spark (GB10, sm_121,
aarch64, unified memory).

**Full study, data, and reproduction assets:** https://github.com/NathanMaine/cuda-agent-scaffold-test

- Paper under test: CUDA Agent: Large-Scale Agentic RL for High-Performance CUDA
  Kernel Generation (ByteDance Seed + Tsinghua AIR, SIA-Lab),
  arXiv:2602.24286, https://arxiv.org/abs/2602.24286
  (local copy: [papers/cuda-agent-arxiv-2602.24286.pdf](papers/cuda-agent-arxiv-2602.24286.pdf))
- Project page: https://cuda-agent.github.io/
- Benchmark: KernelBench, https://github.com/ScalingIntelligence/KernelBench

<!-- current-status:start -->
## Current status

Last update applied: 2026-12-27.

**Changed in this update**

- The two Phase 2 runner scripts had a placeholder that was a shell syntax error. They now read the `SPARK` variable.
- Updated `.gitignore`.

**Checked**

- The shell and Python files parse, and the runners stop with a message when `SPARK` is not set.

**Not checked**

- The benchmark runs. They need an NVIDIA GPU.
<!-- current-status:end -->

## The claim, and the hole in it

The paper's headline is big: an RL-trained model that beats torch.compile on
100% / 100% / 92% of KernelBench Level 1/2/3, and leads Claude Opus 4.5 and
Gemini 3 Pro by about 40 points on Level 3.

Then comes the catch. The authors released the agent environment (SKILL.md,
the compile/verify/profile harness), the training dataset, and the paper. They
did **not** release the model weights. The part doing the winning is the one
part nobody can check.

So I tested everything that *can* be checked, and asked three questions:

1. Does their harness even run on hardware they never touched?
2. Does torch.compile behave on that hardware the way their denominators imply?
3. Does their environment + SKILL.md lift a model that was never RL-trained
   in it?

Question 3 is the heart of it. If the scaffold alone gets ordinary models
close to the headline numbers, the environment is doing most of the work. If
it does not, the RL training is the load-bearing part of the claim.

## The setup

Two drivers, one loop, one GPU, zero substitutions:

- **Driver A (local):** Qwen3.8-27B NVFP4, served by vLLM on the Spark itself
- **Driver B (frontier):** claude-opus-4-6 via Claude Code, headless

Both got the identical system prompt, JSON protocol, iteration cap (8), wall
cap (120 min), feedback format, and timing method. Ten tasks, KernelBench
Level 1, every-tenth subset (1, 11, ..., 91), frozen in a preregistration
before any agent ran. Hypotheses, metrics, and decision rules were written
down first; amendments are dated and method-only. The freeze proof is the git
history: [preregistered/](preregistered/).

## The twist: the baseline was already broken

Before any agent ran, I measured the denominator. Phase 1 found that
torch.compile is a *weak and uneven* baseline on GB10:

- Median parity with eager PyTorch, not a speedup
- A 30% regression on one transposed-conv task
- The strongest GEMM autotune path (max_autotune_gemm) silently disables
  itself on this GPU for lack of SMs
- And one numerical failure: reverse cumsum deviates 7.2e-02 from eager
  under compile, against a 1e-3 gate

"Faster than torch.compile" is a hardware-relative claim, not a quality bar.
Keep that in mind for every agentic-RL kernel paper you read.

## Results

| Metric | Qwen3.8-27B NVFP4 | claude-opus-4-6 |
|---|---|---|
| Tasks attempted | 10/10 | 10/10 |
| Verification passed | 7/10 | 10/10 |
| Faster than torch.compile | 2/10 | 4/10 |
| Faster than eager | 5/10 | 7/10 |
| Geomean speedup vs compile | 0.65x | 1.20x |

Preregistered verdicts: **H3 (correctness) PASS both drivers. H4 (lift vs
compile) PASS both drivers. H5 (Claude >= Qwen) CONFIRMED.**

Three things worth noticing:

1. **The scaffold transfers.** No RL weights anywhere in the loop, and both
   drivers produced verified kernels, some of them beating compile. That is a
   real lift from their released environment.
2. **Capability dominates.** The frontier model solved both transposed-conv
   tasks the 27B never solved, and beat compile twice as often, under the
   exact same protocol. The scaffold is a multiplier on model quality, not a
   replacement for it.
3. **Neither driver got anywhere near 100%.** Best case was 4/10 against an
   unusually weak compile baseline. That pattern is consistent with the RL
   training, not the scaffold, carrying the paper's headline numbers.

Full tables, environment, and limitations:
[results/phase2/phase2-agent-runs-sm121-2026-09-01.md](results/phase2/phase2-agent-runs-sm121-2026-09-01.md).

## What I cannot say

The credibility of a null-ish result depends on saying plainly what it does
not cover:

- Nothing about the paper's RL model. No weights were released; the
  model-level claim is unconfirmed and unrefuted by this study.
- No reproduction of the 100%/100%/92% faster-rates. Different hardware,
  different models, 10-task subset. That was the design, not an accident.
- No contamination verdict. KernelBench is public; whether either driver saw
  it in training is untestable here.
- No generality beyond Level-1 every-tenth tasks on one GPU.
- One scoring caveat: Claude's task 11 final artifact does not compile (the
  kernel code ended up in a .cpp file), so its 1.55x win on that task counts
  only as a labeled secondary value, not an official numerator.

## What's in this repo

Everything needed to check or rerun the study:

- [writeup/](writeup/) : thesis, outcome space, evidence map, report outline
- [preregistered/](preregistered/) : frozen hypotheses, tasks, metrics, decision
  rules, plus dated method-only amendments (freeze proof is the git history)
- [results/](results/) : Phase 0/1/2 results files and all machine-readable data
  - results/phase2/&lt;driver&gt;/&lt;task&gt;/transcript.jsonl : every message each driver saw
  - results/phase2/summary.json : computed metrics and verdicts
  - results/phase2/docker-events-2026-09-01.log : container tripwire log
  - per-task iteration snapshots, official timings, and the quiescent retime
- [exploratory/](exploratory/) : findings discovered along the way (an inductor
  fork-pool deadlock on this stack; run-day forensics including an external
  container stop with a content-identical model repin)
- [scripts/](scripts/) : every harness used (workspace builder, drivers, official
  timer, runners, summarizer)
- [docs/spark-vllm-qwen38/](docs/spark-vllm-qwen38/) : serving-stack runbook:
  identity table, restart/rebuild steps, launcher scripts
- [papers/](papers/) : local copy of the paper under test

## Reproduce it

Everything is here except two large artifacts, referenced by identity:

- Model weights: unsloth/Qwen3.8-27B-NVFP4 on Hugging Face (22 GB), revision
  recorded in the runbook and the run-day version blocks
- Serving image: vllm/vllm-openai:nightly-aarch64, build commit ac7509e2b,
  digest sha256:677afd5bf3b4bb9881f91e107af7098f8410726b4c05b25cb4a815900b398204
  (a docker-save archive with sha256 is kept offline)

Start with [docs/spark-vllm-qwen38/RUNBOOK.md](docs/spark-vllm-qwen38/RUNBOOK.md),
then the runners in [scripts/](scripts/).

The Phase 2 runners reach the Spark over SSH and stop at once unless `SPARK` is
set to the `user@host` of your own DGX Spark:

```bash
SPARK=user@spark-host bash scripts/phase2_run_all.sh
SPARK=user@spark-host bash scripts/phase2_pull_results.sh
```

## Limitations (short form)

Ten of one hundred Level-1 tasks; one GPU (DGX Spark GB10); fp32, TF32 off; one
iteration budget; two documented SKILL.md adaptations (sudo and an architecture
flag that does not apply to this GPU); Driver A ran with thinking off; the
serving stack stayed memory-resident during timing; KernelBench training-data
contamination is untestable; the paper's model-level results remain untested
because no weights were released. Full list in the Phase 2 results file.

## Status

Phases 0-2 complete, 2026-09-01. Phase 3 (cross-architecture) was descoped to
keep the study on the DGX Spark. Phase 4 (writeup) in progress.
