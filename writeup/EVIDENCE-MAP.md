# Evidence map: claim to file

Every load-bearing statement in the writeup should cite from this table. Paths are
relative to the repo root.

| Claim | Evidence | Files |
|---|---|---|
| Harness ports to sm_121 zero-change | Phase 0 gates all PASS | results/phase0-smoke-sm121-2026-08-19.md |
| Only friction was PATH + ninja | Phase 0 command log | results/phase0-smoke-sm121-2026-08-19.md |
| Compile numerics fail on cumsum | H1 verdict, 7.2e-02 vs 1e-3 | results/phase1-baselines-sm121-2026-08-19.md, .jsonl |
| Compile is weak on GB10 | H2 verdict, per-task ratios | results/phase1-baselines-sm121-2026-08-19.md, .jsonl |
| max_autotune_gemm self-disables | Inductor warning captured | results/phase1-baselines-sm121-2026-08-19.md |
| Fork-pool deadlock on this stack | py-spy stack, mitigation | exploratory/inductor-fork-worker-deadlock-sm121.md, preregistered/phase1-amendment-1-2026-08-19.md |
| Task subset frozen pre-run | Every-tenth rule | preregistered/phase1-baselines-2026-08-19.md, preregistered/phase2-agent-runs-2026-08-31.md |
| Protocol identical across drivers | Same prompt/caps imported from one source | scripts/phase2_driver_qwen.py (SYSTEM_PROMPT), scripts/phase2_driver_claude.py |
| Qwen 2/10, Claude 4/10, verdicts | Computed metrics | results/phase2/summary.json |
| All per-task numbers | Quiescent timings | results/phase2/<driver>/<task>/official_timing_quiescent.json |
| Qualitative driver behavior | Full transcripts | results/phase2/<driver>/<task>/transcript.jsonl |
| Code evolution per iteration | Snapshots | results/phase2/<driver>/<task>/iteration-*/ |
| Claude task 11 final broken | Compile error + secondary timing | results/phase2/claude/11_4D_tensor_matrix_multiplication/official_timing.json, best_verified_state_timing.json |
| Environment unchanged start/end | Version blocks | results/phase2/versions-2026-09-01.txt |
| One external stop, no data impact | Forensics + blob-hash comparison | exploratory/phase2-run-operations-sm121-2026-09-01.md, results/phase2/docker-events-2026-09-01.log |
| Endpoint wait fix validated | Amendment 2 + clean rerun | preregistered/phase2-amendment-2-2026-09-01.md, results/phase2/run-log.jsonl |
| Serving stack reproducible | Identity table, image archive | docs/spark-vllm-qwen38/RUNBOOK.md, Spark archive/ (image tar + manifest + sha256) |
| Weights identity | Revision + HF repo | docs/spark-vllm-qwen38/RUNBOOK.md, results/phase2/versions-2026-09-01.txt |
| Driver B model and interface | claude-opus-4-6 via Claude Code 2.1.101 | results/phase2/phase2-agent-runs-sm121-2026-09-01.md (environment section) |
