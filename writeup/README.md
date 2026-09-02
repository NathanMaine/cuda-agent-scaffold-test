# Writeup package: CUDA Agent testbed on DGX Spark

Everything you need to review the study and write it up. Read in this order:
THESIS.md, OUTCOMES.md, EVIDENCE-MAP.md, REPORT-OUTLINE.md.

Status 2026-09-01: Phases 0, 1, 2 complete. Phase 3 descoped (DGX Spark only).
Phase 4 (writeup) is the only remaining phase. All claims below trace to committed
data in this repo.

## Data inventory (all local)

### Readable results (start here)
- results/phase0-smoke-sm121-2026-08-19.md : harness portability PASS
- results/phase1-baselines-sm121-2026-08-19.md : torch.compile baseline table
- results/phase2/phase2-agent-runs-sm121-2026-09-01.md : the main result
- exploratory/inductor-fork-worker-deadlock-sm121.md : Phase 1 deadlock finding
- exploratory/phase2-run-operations-sm121-2026-09-01.md : run-day forensics

### Machine-readable data
- results/phase1-baselines-sm121-2026-08-19.jsonl : Phase 1 denominators (the
  faster-rate comparison base for all of Phase 2)
- results/phase2/summary.json : computed metrics and H3/H4/H5 verdicts
- results/phase2/<driver>/<task>/ : per-task meta.json, transcript.jsonl (full
  driver conversations), iteration snapshots (code at every iteration),
  official_timing.json (at task end) and official_timing_quiescent.json
  (post-run, cited numbers), final/ (last workspace state)
- results/phase2/run-log.jsonl and run-log-spark.jsonl : one line per task attempt
- results/phase2/versions-2026-09-01.txt : start and end environment blocks
- results/phase2/docker-events-2026-09-01.log : container tripwire log snapshot
- results/phase2-smokes/ : axpby smoke runs (qwen-axpby, claude-opus-axpby)

### Preregistration and amendments (the protocol)
- preregistered/phase1-baselines-2026-08-19.md (frozen at 2f8274d)
- preregistered/phase1-amendment-1-2026-08-19.md (568c40c)
- preregistered/phase2-agent-runs-2026-08-31.md (frozen at 9cba7d0)
- preregistered/phase2-amendment-2-2026-09-01.md (915a2ac)

### Reproducibility assets
- docs/spark-vllm-qwen38/RUNBOOK.md : serving stack identity, restart, rebuild
- docs/spark-vllm-qwen38/ : launcher scripts, container specs, vendor recipe
- scripts/ : every harness used (builders, drivers, timers, runners, summarizer)

### Big artifacts (on the Spark, too big for git)
- Model weights, 22 GB: ~/qwen3.8localtest/vendor/Qwen3.8-27B-DGX-Spark-RTX-6000/
  .cache/huggingface/hub/models--unsloth--Qwen3.8-27B-NVFP4
  (unsloth/Qwen3.8-27B-NVFP4, also on Hugging Face)
- Serving image archive, ~20 GB: ~/cuda-agent-testbed/archive/
  vllm-openai-nightly-aarch64-ac7509e2b-2026-09-01.tar (+ sha256), manifest json.
  Reconstructible from docker.io by digest if lost; see the runbook.
