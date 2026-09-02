# The Scaffold Is Not the Model

An independent test of the **CUDA Agent** paper's released artifacts on hardware the
authors never evaluated: an NVIDIA DGX Spark (GB10, sm_121, aarch64, unified memory).

- Paper under test: CUDA Agent: Large-Scale Agentic RL for High-Performance CUDA
  Kernel Generation (ByteDance Seed + Tsinghua AIR, SIA-Lab),
  arXiv:2602.24286, https://arxiv.org/abs/2602.24286
  (local copy: [papers/cuda-agent-arxiv-2602.24286.pdf](papers/cuda-agent-arxiv-2602.24286.pdf))
- Project page: https://cuda-agent.github.io/
- Benchmark: KernelBench, https://github.com/ScalingIntelligence/KernelBench

## The question

The paper reports that its RL-trained model beats torch.compile on 100% / 100% / 92%
of KernelBench Level 1/2/3 and leads Claude Opus 4.5 and Gemini 3 Pro by about 40
points on Level 3. The authors released the agent environment (SKILL.md,
compile/verify/profile harness), but **not the model weights**. The model-level claim
is therefore untestable by anyone. What remains testable is everything around the
model:

1. Does their harness work at all on hardware they never evaluated?
2. Does torch.compile behave here the way their denominators imply?
3. Does their environment + SKILL.md lift a model that was never RL-trained in it?

We ran the exact loop with two non-RL drivers, on a preregistered every-tenth subset
of KernelBench Level 1 (tasks 1, 11, ..., 91):

- **Driver A (local):** Qwen3.8-27B NVFP4 served by vLLM on the Spark
- **Driver B (frontier):** claude-opus-4-6 via Claude Code, headless, same protocol

Both drivers received the identical system prompt, JSON protocol, iteration cap (8),
wall cap (120 min), feedback format, and timing method. Every hypothesis was
preregistered before any run (see [preregistered/](preregistered/)).

## Headline results

| Metric | Qwen3.8-27B NVFP4 | claude-opus-4-6 |
|---|---|---|
| Tasks attempted | 10/10 | 10/10 |
| Verification passed | 7/10 | 10/10 |
| Faster than torch.compile | 2/10 | 4/10 |
| Faster than eager | 5/10 | 7/10 |
| Geomean speedup vs compile | 0.65x | 1.20x |

Preregistered verdicts: **H3 (correctness) PASS both drivers. H4 (lift vs compile)
PASS both drivers. H5 (Claude >= Qwen) CONFIRMED.**

What this means, and what it does not:

- The scaffold **does transfer**: with no RL weights in the loop, both drivers
  produced verified kernels, and some of them beat torch.compile.
- The lift is **capability-dominated**: the frontier driver solved both
  transposed-conv tasks the local model never solved and beat compile twice as
  often, under the identical protocol.
- Neither driver approaches the paper's reported 100% faster-rate, even against an
  unusually weak torch.compile on this hardware (Phase 1: median parity with eager,
  best GEMM autotune path disabled for lack of SMs). That pattern is consistent
  with the RL training, not the scaffold, carrying the headline numbers. We cannot
  test the model claim itself and do not claim to.

Full tables, environment, and limitations:
[results/phase2/phase2-agent-runs-sm121-2026-09-01.md](results/phase2/phase2-agent-runs-sm121-2026-09-01.md).

## Repository map

- [writeup/](writeup/) : thesis, outcome space, evidence map, report outline
- [preregistered/](preregistered/) : frozen hypotheses, tasks, metrics, decision
  rules, plus dated method-only amendments (freeze proof is the git history)
- [results/](results/) : Phase 0/1/2 results files and all machine-readable data,
  including full driver transcripts, per-iteration code snapshots, and timings
  - results/phase2/<driver>/<task>/transcript.jsonl : every message each driver saw
  - results/phase2/summary.json : computed metrics and verdicts
  - results/phase2/docker-events-2026-09-01.log : container tripwire log
- [exploratory/](exploratory/) : findings discovered along the way (inductor
  fork-pool deadlock on this stack; run-day forensics including an external
  container stop with a content-identical model repin)
- [scripts/](scripts/) : every harness used (workspace builder, drivers, official
  timer, runners, summarizer)
- [docs/spark-vllm-qwen38/](docs/spark-vllm-qwen38/) : serving-stack runbook:
  identity table, restart/rebuild steps, launcher scripts
- [papers/](papers/) : local copy of the paper under test

## Reproduction

Everything needed to rerun the study is here except two large artifacts, referenced
by identity:

- Model weights: unsloth/Qwen3.8-27B-NVFP4 on Hugging Face (22 GB), revision
  recorded in the runbook and the run-day version blocks
- Serving image: vllm/vllm-openai:nightly-aarch64, build commit ac7509e2b, digest
  sha256:677afd5bf3b4bb9881f91e107af7098f8410726b4c05b25cb4a815900b398204 (a
  docker-save archive with sha256 is kept offline)

Start with [docs/spark-vllm-qwen38/RUNBOOK.md](docs/spark-vllm-qwen38/RUNBOOK.md),
then the runners in [scripts/](scripts/).

## Limitations (short form)

Ten of one hundred Level-1 tasks; one GPU (DGX Spark GB10); fp32, TF32 off; one
iteration budget; two documented SKILL.md adaptations (sudo and an architecture flag
that does not apply to this GPU); Driver A ran with thinking off; the serving stack
stayed memory-resident during timing; KernelBench training-data contamination is
untestable; the paper's model-level results remain untested because no weights were
released. Full list in the Phase 2 results file.

## Status

Phases 0-2 complete, 2026-09-01. Phase 3 (cross-architecture) was descoped to keep
the study on the DGX Spark. Phase 4 (writeup) in progress.
