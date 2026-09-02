# Report outline: what the writeup should look like

Two artifacts: a research report (complete, citable) and a LinkedIn article
(narrative, honest, linking to the repo). Same facts, different compression.

## Research report structure

1. **Title candidates**
   - What Transfers When the Weights Do Not: Testing the CUDA Agent Scaffold on a DGX Spark
   - The Scaffold Is Not the Model: An Independent Test of CUDA Agent's Released Artifacts

2. **Abstract** (150 words): paper under test, weights absent, scaffold-only
   test on hardware the authors never evaluated, preregistered two-driver design,
   headline numbers (7/10 and 10/10 correctness, 2/10 and 4/10 faster-rate,
   geomean 0.65x and 1.20x), conclusion (scaffold lifts, capability dominates,
   headline rates unreached).

3. **Background**: the paper's claims; KernelBench; torch.compile as the
   denominator; why released-artifact testing matters.

4. **What is and is not testable** (from README.md): the weights gap, stated up
   front. This is the credibility move; lead with it.

5. **Testbed**: DGX Spark GB10 specs; why this hardware (the authors never
   touched it); serving stack (vLLM nightly, image digest, model revision,
   runbook); environment table from versions-2026-09-01.txt.

6. **Method**: preregistration discipline (freeze-before-run, amendments);
   task subset rule; identical driver protocol; caps; timing method; data
   retention policy. Cite the prereg commits.

7. **Phase 0 and 1 results**: portability PASS; the weak-baseline finding with
   the per-task ratio table. Frame: the denominator itself is a result.

8. **Phase 2 results**: both driver tables (from the phase2 results file);
   verdict block for H3/H4/H5; behavior observations (declared-done vs cap,
   first-iteration matmul, conv-t wall, task 91 agreement across three
   implementations).

9. **Anomalies and integrity notes**: the external container stop and
   content-identical repin (with forensics); Claude task 11 broken final
   artifact and how it is scored; the task 91 numerics.

10. **Discussion**: what transfers (the loop, the tooling, some lift); what
    does not (the 100% faster-rates); capability as the dominant factor;
    implications for reading agentic-RL kernel papers; GB10 as an evaluation
    platform (unified memory, weak compile, SM-starved autotune).

11. **Limitations** (mandatory, from the results file): subset size, single
    hardware, fp32, one budget, SKILL.md adaptations, thinking-off, resident
    serving stack during timing, contamination untested, weights untestable.

12. **Artifacts**: repo link; data tree map (writeup/README.md); image archive
    and weights identity; scripts; how to rerun (runbook + runners).

### Figures and tables to build
- T1: Phase 1 per-task eager/compile/ratio table (phase1 .jsonl)
- T2: Phase 2 driver A table, T3: driver B table (phase2 results file, already built)
- F1: grouped bars, kernel time vs compile denominator per task, both drivers
  (summary.json + denominators)
- F2: iterations-to-stop and stop-reason breakdown per driver (run-log.jsonl)
- F3: timeline of the run day including the 12:21 event (run logs + events log)
- Box: the protocol (system prompt + JSON schema), abbreviated

## LinkedIn article structure

- Hook: a concrete scene. Their paper claims 100% faster-than-compile. They
  released everything except the thing doing the winning. So I ran their
  scaffold with models they never trained, on hardware they never touched.
- Section 1, the setup: DGX Spark, the two drivers, preregistration in plain
  language (I wrote down what would count before anything ran).
- Section 2, the twist: the baseline itself was weak on this box; show 2-3
  numbers. The yardstick moves with the hardware.
- Section 3, the results: the two tables compressed to the headline; the
  frontier model did more; neither got close to 100%.
- Section 4, what I cannot say: no weights, no model-level verdict, no
  contamination check. Say it plainly; it is the strongest credibility beat.
- Section 5, takeaways for people reading agentic-RL kernel papers: ask what
  the denominator is, what hardware, and whether the scaffold alone transfers.
- Close: repo link, invitation to reproduce (runbook makes it real).
- Tone rules: no em dashes; every number traceable to the evidence map; no
  claim about the paper's model; name the hardware and the models exactly.

## Writing checklist before publishing
- Every number matches summary.json or a cited results file
- Limitations section present and complete
- No claim about the untestable model-level comparison
- Task 11 scored as broken-final with the labeled secondary value
- Repo public and the runbook actually works from a cold read
