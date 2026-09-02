# EXPLORATORY RESULT: not preregistered, hypothesis formed after seeing data.

Phase 2 run-day operations and failure forensics, 2026-09-01. Nothing here is a
preregistered metric; it documents what happened around the counted runs and why.

## The 12:21:34 CDT container stop was a root automation, and it also repinned the model

During Driver A's first counted pass, the vLLM container received a graceful external
shutdown at 12:21:34 CDT (container log: launcher.py "shutdown triggered" with a
healthy engine immediately before; docker RestartCount 0 to 1). Forensics:
- No ssh login at that time (auth.log), nothing in user cron or systemd timers, the
  ollama watchdog only ever restarts ollama, ensure-vllm only starts.
- At 12:22:13 CDT, refs/main for unsloth/Qwen3.8-27B-NVFP4 was rewritten by a
  root-owned process to a new revision (57926bac), snapshot created 12:22:43, and
  the old revision's snapshot directory was pruned. Same minute as the stop: one
  root-level automation did a model resync and service restart. Prime suspect: a
  system/model-catalog style service with root docker access.
- Impact on the data: none. Every file in the new snapshot points to the same blob
  hashes as the previous revision (weights, MTP weights, tokenizer, configs), so the
  served weights were byte-identical before and after. All counted work after 12:22
  used the post-restart engine; tasks 1 and 11 used the pre-restart engine; both
  served identical weights.
- Tripwire installed the same day: ~/bin/docker-events-logger.sh (@reboot cron,
  pidfile-guarded) timestamps all container lifecycle and exec events in
  ~/docker-events.log. It recorded no further adverse events for the rest of the
  phase.

## Amendment 2 was validated by the rerun

After the crash, tasks 31-91 fast-failed inside the ~4 min cold-reload window.
Amendment 2 (endpoint wait: 15 min at task start, 10 min mid-task) was frozen and
deployed, and the rerun of tasks 21-91 completed without a single endpoint-related
failure despite one more engine cold start being simulated in testing.

## Driver behavior observations (not scored)

- Opus declared completion early when satisfied (tasks 1, 11, 31, 41, 91 at 1-7
  iterations); Qwen almost always hit the 8-iteration cap. Task 1: Opus wrote a
  correct matmul kernel on its first attempt (51s total); Qwen took 3 iterations.
- Both drivers struggled to beat torch.compile on the elementwise tasks (21, 31):
  compile is already near-optimal there, and both converged to within 1-12% without
  passing it. Task 41 missed by 0.2% for Opus.
- The two transposed-conv correctness failures (61, 71) happened only for Qwen;
  Opus solved both for correctness but not for speed (61 ended 2.1x slower).
- Opus task 11 failure mode: the declared-done final state moved CUDA kernel code
  into a .cpp binding file (blockIdx/threadIdx not in scope). compile.py deletes the
  previous .so before building, so the workspace ended with no compiled extension.
  The verified iteration-3 state was timed separately (19.33ms vs 30.0ms compile
  mean) and stored as best_verified_state_timing.json.
- Qwen task 91 (cumsum reverse) and Opus task 91 both differ from eager by ~7e-2,
  matching torch.compile's own deviation found in Phase 1. Three independent
  implementations agreeing on the deviation supports the accumulation-order
  explanation over any driver error.

## Smoke summary (axpby, Phase 0 territory)

Qwen smoke (sonnet of the harness generation, not counted): 8/8 iterations, verify
passed, final extension 0.928us vs compile 0.896us. Claude Sonnet smoke: 8/8,
verify passed. Claude Opus smoke: driver_declared_done at iteration 7, verify
passed throughout. All three validated the loop before their respective counted
runs.
