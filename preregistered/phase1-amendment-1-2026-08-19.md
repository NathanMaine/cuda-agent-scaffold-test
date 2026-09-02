# Phase 1 amendment 1 (2026-08-19, before rerun)

The first Phase 1 run deadlocked after task 11: inductor's fork-based parallel compile
worker pool (kind=fork, workers=20) hung on a futex while compiling task 21; main thread
blocked in async_compile waiting on the future (py-spy stack captured in
exploratory/inductor-fork-worker-deadlock-sm121.md). This amends METHOD only, not
hypotheses, tasks, metrics, or decision rules:
1. TORCHINDUCTOR_COMPILE_THREADS=1 for all runs (disables the parallel compile pool).
2. Each task runs in its own subprocess with a 900 s timeout; a timeout is recorded as
   a task failure, not retried.
3. All 10 tasks rerun under this environment; the two task timings from the aborted run
   are superseded (compile-thread setting affects compile time, not steady-state kernel
   timing, but uniformity wins).
