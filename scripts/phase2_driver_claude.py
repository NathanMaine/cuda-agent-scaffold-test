#!/usr/bin/env python3
"""Phase 2 Driver B harness: Claude via headless Claude Code, loop on the Spark.

Mirror of phase2_driver_qwen.py with the model side swapped: same system prompt,
same one-JSON-object protocol, same caps, same data-collection layout
(preregistered/phase2-agent-runs-2026-08-31.md). The conversation runs through
`claude -p` (session resumed per turn); all workspace and GPU work runs on the
Spark over ssh via phase2_workspace.py, phase2_remote_step.py, and
phase2_official_time.py.

Usage:
  python3 phase2_driver_claude.py --task 21_Sigmoid.py [--model sonnet|opus]
  python3 phase2_driver_claude.py --task axpby                # smoke mode
  python3 phase2_driver_claude.py --selftest

Transcript and meta land in results/phase2/claude/<task>/ (this repo, relative to
--repo-results). Spark-side artifacts (workspace, iteration snapshots, final) are
rsynced into the same directory at task end.

Exit 0 task scored, 1 infrastructure failure, 2 usage.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase2_workspace as ws                      # noqa: E402
import phase2_driver_qwen as qd                    # noqa: E402  (shared protocol + guards)

CAP = qd.CAP
WALL_CAP_S = qd.WALL_CAP_S
MAX_NONCOMPILE = qd.MAX_NONCOMPILE
DRIVER_ID = "claude"

SPARK = "<user>@<spark-lan-ip>"
# Absolute on purpose: these paths travel inside JSON payloads to remote python,
# which does not expand tildes.
SPARK_PHASE2 = "~/cuda-agent-testbed/phase2"
CLAUDE_TIMEOUT_S = 900
SSH_TIMEOUT_S = 2400
DISALLOWED_TOOLS = "Bash Edit Write Read Glob Grep WebFetch WebSearch NotebookEdit TodoWrite SlashCommand"

DEFAULT_RESULTS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "phase2"
)


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def ssh(spark, remote_cmd, timeout_s, stdin_text=None):
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", spark, remote_cmd]
    return subprocess.run(
        cmd, input=stdin_text, capture_output=True, text=True, timeout=timeout_s,
        start_new_session=True,
    )


def claude_turn(prompt, session_id, model, cwd, transcript):
    cmd = ["claude", "-p", prompt, "--output-format", "json", "--model", model]
    if session_id:
        cmd += ["--resume", session_id]
    else:
        cmd += ["--append-system-prompt", qd.SYSTEM_PROMPT]
    cmd += ["--disallowedTools", *DISALLOWED_TOOLS.split()]
    t0 = time.time()
    proc = subprocess.run(
        cmd, cwd=cwd, capture_output=True, text=True, timeout=CLAUDE_TIMEOUT_S,
        start_new_session=True,
    )
    latency = round(time.time() - t0, 2)
    transcript.log(
        "claude_cli",
        exit=proc.returncode,
        latency_s=latency,
        resumed=bool(session_id),
        stdout_bytes=len(proc.stdout),
        stderr_tail=proc.stderr[-500:],
    )
    if proc.returncode != 0:
        return None, {"error": f"claude exit {proc.returncode}", "stderr_tail": proc.stderr[-500:]}
    try:
        obj = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return None, {"error": f"claude stdout not JSON: {exc}", "stdout_tail": proc.stdout[-500:]}
    transcript.log("claude_result", **obj)
    return obj.get("result") or "", obj


def spark_build(spark, task, spark_taskdir, transcript):
    remote = (
        f"cd {SPARK_PHASE2} && python3 phase2_workspace.py --task {task} "
        f"--dest {spark_taskdir}/workspace --force"
    )
    proc = ssh(spark, remote, 300)
    transcript.log("spark_build", exit=proc.returncode, stdout_tail=proc.stdout[-800:], stderr_tail=proc.stderr[-400:])
    if proc.returncode != 0:
        raise RuntimeError(f"workspace build failed: {proc.stdout[-300:]} {proc.stderr[-300:]}")


def spark_step(spark, spark_taskdir, it, files, transcript):
    payload = json.dumps(
        {"workspace": f"{spark_taskdir}/workspace", "taskdir": spark_taskdir, "iter": it, "files": files}
    )
    remote = f"cd {SPARK_PHASE2} && python3 phase2_remote_step.py"
    proc = ssh(spark, remote, SSH_TIMEOUT_S, stdin_text=payload)
    transcript.log("spark_step_io", exit=proc.returncode, iter=it, stderr_tail=proc.stderr[-400:])
    if proc.returncode != 0:
        raise RuntimeError(
            f"remote step failed (exit {proc.returncode}): "
            f"stdout={proc.stdout[-300:]!r} stderr={proc.stderr[-300:]!r}"
        )
    return json.loads(proc.stdout)


def spark_official_timing(spark, task, spark_taskdir, transcript):
    remote = (
        f"cd {SPARK_PHASE2} && python3 phase2_official_time.py "
        f"--workspace {spark_taskdir}/workspace --task {task}"
    )
    proc = ssh(spark, remote, SSH_TIMEOUT_S)
    transcript.log("official_timing_io", exit=proc.returncode, stderr_tail=proc.stderr[-400:])
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"error": "unparseable official timing output", "raw_tail": proc.stdout[-800:]}


def run_task(args):
    task_stem = args.task[:-3] if args.task.endswith(".py") else args.task
    taskdir = os.path.join(args.repo_results, DRIVER_ID, task_stem)
    spark_taskdir = f"{SPARK_PHASE2}/results/{DRIVER_ID}/{task_stem}"

    if os.path.isfile(os.path.join(taskdir, "meta.json")) and not args.force:
        print(json.dumps({"task": args.task, "error": "taskdir has a prior attempt (meta.json); use --force"}))
        return 2
    if args.force and os.path.isdir(taskdir):
        shutil.rmtree(taskdir)
    os.makedirs(taskdir, exist_ok=True)
    transcript = qd.Transcript(os.path.join(taskdir, "transcript.jsonl"))
    claude_cwd = os.path.join(taskdir, "claude_cwd")
    os.makedirs(claude_cwd, exist_ok=True)

    meta = {
        "task": args.task,
        "driver": DRIVER_ID,
        "interface": "Claude Code headless (claude -p), subscription auth",
        "model_flag": args.model,
        "endpoint": "Anthropic via Claude Code subscription",
        "start_ts": now_iso(),
        "cap": CAP,
        "wall_cap_s": WALL_CAP_S,
        "infra_restart": False,
        "prereg": "preregistered/phase2-agent-runs-2026-08-31.md frozen at 9cba7d0",
    }
    try:
        ver = subprocess.run(["claude", "--version"], capture_output=True, text=True, timeout=60)
        meta["claude_code_version"] = ver.stdout.strip()
    except Exception as exc:
        meta["claude_code_version"] = f"error: {exc}"

    t0 = time.time()
    try:
        spark_build(args.spark, args.task, spark_taskdir, transcript)
        proc = ssh(args.spark, f"cat {spark_taskdir}/workspace/model.py", 120)
        model_src = proc.stdout
        proc = ssh(args.spark, f"cat {spark_taskdir}/workspace/SKILL.md", 120)
        skill_src = proc.stdout

        iterations = 0
        noncompile = 0
        stop_reason = None
        verify_ever_passed = False
        last_profiling = None
        session_id = None
        total_cost_usd = 0.0
        prompt = (
            f"Task: {args.task}\n\n"
            f"model.py:\n```python\n{model_src}\n```\n\n"
            f"SKILL.md:\n{skill_src}\n\n"
            f"Begin. Reply with exactly one JSON object."
        )

        while iterations < CAP:
            elapsed = time.time() - t0
            if elapsed >= WALL_CAP_S:
                stop_reason = "wall_cap"
                break

            try:
                content, raw = claude_turn(prompt, session_id, args.model, claude_cwd, transcript)
            except Exception as exc:
                transcript.log("claude_error", error=str(exc))
                time.sleep(60)
                try:
                    content, raw = claude_turn(prompt, session_id, args.model, claude_cwd, transcript)
                except Exception as exc2:
                    transcript.log("claude_error", error=str(exc2), retry=True)
                    stop_reason = "infra_failure"
                    break
            if content is None:
                transcript.log("claude_error", **raw)
                time.sleep(60)
                try:
                    content, raw = claude_turn(prompt, session_id, args.model, claude_cwd, transcript)
                except Exception:
                    stop_reason = "infra_failure"
                    break
                if content is None:
                    stop_reason = "infra_failure"
                    break
            if session_id is None and isinstance(raw, dict):
                session_id = raw.get("session_id")
                meta["session_id"] = session_id
            if isinstance(raw, dict) and raw.get("total_cost_usd") is not None:
                total_cost_usd += float(raw.get("total_cost_usd") or 0.0)

            obj, err = qd.extract_json(content)
            if obj is None:
                noncompile += 1
                transcript.log("parse_error", error=err, noncompile_streak=noncompile, content_tail=content[-500:])
                if noncompile >= MAX_NONCOMPILE:
                    stop_reason = "no_code_action"
                    break
                prompt = (
                    f"Your last reply was not a single valid JSON object ({err}). "
                    f"Reply with exactly one JSON object as specified. "
                    f"This does not consume an iteration, but {MAX_NONCOMPILE - noncompile} "
                    f"more such replies abort the task."
                )
                continue

            noncompile = 0
            action = obj.get("action")
            files = obj.get("files") or {}
            if action == "done":
                stop_reason = "driver_declared_done"
                transcript.log("driver_done", thought=obj.get("thought"))
                break
            if action != "run" or not isinstance(files, dict):
                noncompile += 1
                transcript.log("bad_action", action=action)
                if noncompile >= MAX_NONCOMPILE:
                    stop_reason = "no_code_action"
                    break
                prompt = 'Unrecognized action. Use action "run" (with your files) or "done".'
                continue

            iterations += 1
            step = spark_step(args.spark, spark_taskdir, iterations, files, transcript)
            transcript.log("step_result", **step)

            comp = step.get("compile") or {}
            ver = step.get("verify")
            prof = step.get("profile")
            elapsed = time.time() - t0
            feedback = [
                f"ITERATION {iterations}/{CAP} RESULTS. Elapsed {int(elapsed // 60)}m of "
                f"{WALL_CAP_S // 60}m budget. Files written: {step.get('written') or 'none'}. "
                f"Rejected writes: {step.get('rejected') or 'none'}."
            ]
            feedback.append(f"\n=== COMPILE exit={comp.get('exit')} wall={comp.get('wall_s')}s ===")
            feedback.append(comp.get("stdout_tail") or comp.get("stderr_tail") or "")
            if ver is not None:
                verify_ever_passed = verify_ever_passed or bool(ver.get("passed"))
                feedback.append(f"\n=== VERIFICATION exit={ver.get('exit')} passed={ver.get('passed')} ===")
                feedback.append(ver.get("stdout_tail") or ver.get("stderr_tail") or "")
                feedback.append(f"\n=== PROFILING exit={(prof or {}).get('exit')} ===")
                feedback.append((prof or {}).get("stdout_tail") or "")
                last_profiling = (prof or {}).get("stdout_tail")
            else:
                feedback.append("\nCompile failed; verification and profiling skipped.")
            feedback.append(f"\nContinue: reply with exactly one JSON object. {CAP - iterations} iteration(s) left.")
            prompt = "\n".join(feedback)

        if stop_reason is None:
            stop_reason = "cap_reached"

        ssh(args.spark, f"cd {spark_taskdir} && mkdir -p final && cp -r workspace/kernels final/ 2>/dev/null; cp workspace/model_new.py workspace/SKILL.md.diff final/ 2>/dev/null; true", 300)

        official = {"skipped": None}
        chk = ssh(args.spark, f"test -f {spark_taskdir}/workspace/cuda_extension.so && test -f {spark_taskdir}/workspace/model_new.py && echo PRESENT || echo MISSING", 120)
        if "PRESENT" in chk.stdout and args.task in ws.TASKS:
            official = spark_official_timing(args.spark, args.task, spark_taskdir, transcript)
        elif "PRESENT" not in chk.stdout:
            official = {"skipped": "no compiled extension or model_new.py at task end"}
        else:
            official = {"skipped": "smoke mode has no Phase 1 denominator"}
        with open(os.path.join(taskdir, "official_timing.json"), "w", encoding="utf-8") as fh:
            json.dump(official, fh, indent=1)

        pull = subprocess.run(
            ["rsync", "-a", f"{args.spark}:{spark_taskdir}/", taskdir + "/"],
            capture_output=True, text=True, timeout=600,
            start_new_session=True,
        )
        transcript.log("rsync_pull", exit=pull.returncode, stderr_tail=pull.stderr[-300:])

        meta.update(
            {
                "stop_reason": stop_reason,
                "iterations_used": iterations,
                "compile_attempts": iterations,
                "verify_ever_passed": verify_ever_passed,
                "last_profiling_output": last_profiling,
                "wall_s": round(time.time() - t0, 1),
                "end_ts": now_iso(),
                "total_cost_usd_reported": total_cost_usd,
                "official_timing": official.get("error") or official.get("skipped") or "collected",
                "spark_taskdir": spark_taskdir,
            }
        )
        with open(os.path.join(taskdir, "meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=1)
        transcript.log("task_summary", stop_reason=stop_reason, iterations=iterations)
        transcript.close()

        run_log = os.path.join(args.repo_results, "run-log.jsonl")
        with open(run_log, "a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "ts": now_iso(),
                        "driver": DRIVER_ID,
                        "task": args.task,
                        "model_flag": args.model,
                        "stop_reason": stop_reason,
                        "iterations": iterations,
                        "wall_s": meta["wall_s"],
                        "verify_ever_passed": verify_ever_passed,
                        "taskdir": taskdir,
                    }
                )
                + "\n"
            )
        print(json.dumps({"task": args.task, "stop_reason": stop_reason, "iterations": iterations, "taskdir": taskdir}))
        return 0 if stop_reason != "infra_failure" else 1
    except Exception as exc:
        meta["stop_reason"] = meta.get("stop_reason") or "infra_failure"
        meta["error"] = f"{type(exc).__name__}: {exc}"
        meta["wall_s"] = round(time.time() - t0, 1)
        try:
            with open(os.path.join(taskdir, "meta.json"), "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=1)
            transcript.log("task_error", error=meta["error"])
            transcript.close()
        except Exception:
            pass
        print(json.dumps({"task": args.task, "error": meta["error"]}))
        return 1


def selftest():
    ok = True
    if shutil.which("claude") is None:
        ok = False
        print("FAIL: claude CLI not on PATH")
    obj, err = qd.extract_json('prefix {"thought": "x", "files": {}, "action": "run"} suffix')
    if obj is None:
        ok = False
        print(f"FAIL: extract_json shared helper: {err}")
    if not qd.allowed_path("kernels/a.cu") or qd.allowed_path("model.py"):
        ok = False
        print("FAIL: shared path guard")
    print("SELFTEST PASS" if ok else "SELFTEST FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", help="KernelBench task filename, or 'axpby' for smoke mode")
    ap.add_argument("--model", default="sonnet", help="claude --model flag (sonnet, opus, or exact id)")
    ap.add_argument("--spark", default=SPARK)
    ap.add_argument("--repo-results", default=DEFAULT_RESULTS)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if not args.task:
        ap.error("--task required (or --selftest)")
    if args.task not in ws.TASKS and args.task != "axpby":
        ap.error(f"unknown task {args.task!r}")
    return run_task(args)


if __name__ == "__main__":
    sys.exit(main())
