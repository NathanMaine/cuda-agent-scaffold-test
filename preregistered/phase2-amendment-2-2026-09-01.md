# Phase 2 amendment 2 (2026-09-01, during the Qwen rerun)

Amends METHOD only, not hypotheses, tasks, metrics, or decision rules.

Cause: at 2026-09-01 17:21:34 UTC the vLLM container received an external
graceful shutdown (container log shows launcher.py "shutdown triggered"; the
engine was healthy to that point, RestartCount went 0 to 1, cold reload took
about 4 minutes). The harness as frozen failed fast on an unavailable
endpoint, so task 21 took an infra_failure and tasks 31-91 failed instantly
inside the reload window.

1. At task start, the harness waits up to 15 minutes (30 s polls) for the
   endpoint to answer before declaring an infrastructure failure.
2. Mid-task, endpoint failures during a chat call retry for up to 10 minutes
   (30 s polls) before the task takes infra_failure. Wait time counts against
   the frozen 120-minute wall cap.
3. Bug fix, no behavior change intended: phase2_official_time.py now puts the
   workspace on sys.path so `import cuda_extension` resolves. Tasks 1 and 11
   are re-timed with the fixed script; the broken official_timing.json values
   (all null) are superseded.

Applies to all Phase 2 task attempts started after this commit.
