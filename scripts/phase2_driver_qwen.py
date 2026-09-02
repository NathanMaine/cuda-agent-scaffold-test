#!/usr/bin/env python3
"""Phase 2 Driver A harness: local Qwen3.8-27B-NVFP4 via vLLM.

Implements the preregistered loop (preregistered/phase2-agent-runs-2026-08-31.md):
  - one fresh workspace per task (phase2_workspace.py)
  - structured one-JSON-object-per-turn protocol with the endpoint
  - one iteration = driver code action + compile attempt + (compile permitting)
    verification + profiling; failed compiles consume the iteration
  - caps: 8 iterations, 120 min wall, 3 consecutive non-code messages aborts
  - all data kept: full API payloads, tool outputs, per-iteration code snapshots,
    meta.json, official timing of the final kernel

Usage:
  python3 phase2_driver_qwen.py --task 21_Sigmoid.py
  python3 phase2_driver_qwen.py --task axpby                # smoke mode
  python3 phase2_driver_qwen.py --selftest                  # parser/guard tests, no GPU
  python3 phase2_driver_qwen.py --task 21_Sigmoid.py --dry-run

Exit 0 task scored (whatever the outcome), 1 infrastructure failure, 2 usage.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phase2_workspace as ws  # noqa: E402

CAP = 8
WALL_CAP_S = 120 * 60
MAX_NONCOMPILE = 3
# Amendment 2: the endpoint may be cold-reloading (~4 min) after an external
# restart; wait instead of failing fast. Waits count against the wall cap.
TASK_START_WAIT_S = 15 * 60
CHAT_RETRY_S = 10 * 60
ENDPOINT_POLL_S = 30
MAX_TOKENS = 8192
TEMPERATURE = 0.0
COMPILE_TIMEOUT_S = 900
STEP_TIMEOUT_S = 600
CHAT_TIMEOUT_S = 1800
TAIL_CHARS = 3000

DEFAULT_ENDPOINT = "http://127.0.0.1:8000/v1"
DEFAULT_MODEL = "qwen38-27b-unsloth-nvfp4"
DEFAULT_OUT = os.path.expanduser("~/cuda-agent-testbed/phase2/results")
DRIVER_ID = "qwen"

SYSTEM_PROMPT = """You are driving an automated CUDA kernel optimization loop on an NVIDIA DGX Spark (GB10, sm_121).

Your goal: make the PyTorch model in model.py faster by writing raw CUDA kernels, following SKILL.md (provided in the first message).

Every reply must be EXACTLY ONE JSON object and nothing else:
{
  "thought": "<your analysis and plan, 1-3 sentences>",
  "files": {
    "kernels/<name>.cu": "<full file content>",
    "kernels/<name>_binding.cpp": "<full file content>",
    "model_new.py": "<full file content>"
  },
  "action": "run"
}

Rules:
- "files" may only write paths under kernels/ or the single file model_new.py. Writes to model.py, utils/, binding.cpp, or binding_registry.h are rejected.
- Always provide FULL file contents, never diffs or placeholders.
- action "run": your files are written, then the loop runs bash utils/compile.sh, python3 -m utils.verification, python3 -m utils.profiling. You receive all outputs and should improve the kernel next turn.
- action "done": declare completion. Only use it after verification passes. Reply {"thought": "...", "files": {}, "action": "done"} in that case.
- You have a limited number of iterations. A failed compile consumes an iteration.
- Priorities: correctness first (verification PASS), then beat the Torch Compile time reported by profiling. The minimum bar is 5 percent faster than Torch Compile; keep improving after that.
- No prose outside the JSON object. No markdown fences around it."""


def now_iso():
    return datetime.now(timezone.utc).isoformat()


class Transcript:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.fh = open(path, "a", encoding="utf-8")

    def log(self, kind, **fields):
        rec = {"ts": now_iso(), "kind": kind}
        rec.update(fields)
        self.fh.write(json.dumps(rec) + "\n")
        self.fh.flush()

    def close(self):
        self.fh.close()


def http_json(url, payload=None, timeout=CHAT_TIMEOUT_S):
    t0 = time.time()
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"} if data else {}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body, time.time() - t0


def extract_json(text):
    """Return (dict, None) or (None, error). Tolerates fences and surrounding prose."""
    if not isinstance(text, str) or not text.strip():
        return None, "empty response"
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj, None
        return None, "top-level JSON is not an object"
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj, None
        except json.JSONDecodeError as exc:
            return None, f"fenced block invalid: {exc}"
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : i + 1])
                        if isinstance(obj, dict):
                            return obj, None
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None, "no valid JSON object found"


def allowed_path(path):
    if not isinstance(path, str) or not path:
        return False
    if os.path.isabs(path) or ".." in path.split("/"):
        return False
    norm = os.path.normpath(path)
    if norm != path:
        return False
    if path == "model_new.py":
        return True
    return path.startswith("kernels/") and len(path) > len("kernels/")


def apply_files(workspace, files, transcript):
    written, rejected = [], []
    for path, content in files.items():
        if not allowed_path(path):
            rejected.append(path)
            transcript.log("write_rejected", path=path)
            continue
        if not isinstance(content, str):
            rejected.append(path)
            transcript.log("write_rejected", path=path, reason="content not a string")
            continue
        dest = os.path.join(workspace, path)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "w", encoding="utf-8") as fh:
            fh.write(content)
        written.append(path)
    return written, rejected


def run_cmd(workspace, cmd, timeout_s, transcript):
    env = os.environ.copy()
    env["PATH"] = "/usr/local/cuda/bin:" + os.path.expanduser("~/.local/bin") + ":" + env.get("PATH", "")
    env["CUDA_HOME"] = "/usr/local/cuda"
    env["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd, cwd=workspace, env=env, capture_output=True, text=True, timeout=timeout_s
        )
        rec = {
            "cmd": cmd,
            "exit": proc.returncode,
            "wall_s": round(time.time() - t0, 2),
            "stdout_tail": proc.stdout[-TAIL_CHARS:],
            "stderr_tail": proc.stderr[-TAIL_CHARS:],
            "stdout_bytes": len(proc.stdout),
            "stderr_bytes": len(proc.stderr),
            "timeout": False,
        }
    except subprocess.TimeoutExpired as exc:
        rec = {
            "cmd": cmd,
            "exit": None,
            "wall_s": round(time.time() - t0, 2),
            "stdout_tail": (exc.stdout or "")[-TAIL_CHARS:] if isinstance(exc.stdout, str) else "",
            "stderr_tail": (exc.stderr or "")[-TAIL_CHARS:] if isinstance(exc.stderr, str) else "",
            "stdout_bytes": 0,
            "stderr_bytes": 0,
            "timeout": True,
        }
    transcript.log("tool_result", **rec)
    return rec


def snapshot(taskdir, name, workspace):
    dest = os.path.join(taskdir, name)
    os.makedirs(dest, exist_ok=True)
    kernels = os.path.join(workspace, "kernels")
    if os.path.isdir(kernels):
        shutil.copytree(kernels, os.path.join(dest, "kernels"), dirs_exist_ok=True)
    for fname in ("model_new.py", "SKILL.md.diff"):
        src = os.path.join(workspace, fname)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(dest, fname))


def endpoint_state(endpoint, transcript, when):
    try:
        body, _ = http_json(endpoint + "/models", timeout=30)
        transcript.log("endpoint_state", when=when, ok=True, models=body)
        return {"ok": True, "models": body}
    except Exception as exc:
        transcript.log("endpoint_state", when=when, ok=False, error=str(exc))
        return {"ok": False, "error": str(exc)}


def versions_block():
    v = {"python": sys.version.split()[0]}
    try:
        import torch

        v["torch"] = torch.__version__
        v["cuda_runtime"] = torch.version.cuda
        v["gpu"] = torch.cuda.get_device_name(0)
    except Exception as exc:
        v["torch_error"] = str(exc)
    for key, cmd in (("nvcc", ["nvcc", "--version"]), ("ninja", ["ninja", "--version"])):
        try:
            txt = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
            v[key] = txt.splitlines()[-1] if txt else "no output"
        except Exception as exc:
            v[key] = f"error: {exc}"
    return v


def chat(endpoint, model, messages, transcript):
    body = {
        "model": model,
        "messages": messages,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
    }
    transcript.log("api_request", endpoint=endpoint, body=body)
    resp, latency = http_json(endpoint + "/chat/completions", payload=body)
    transcript.log("api_response", latency_s=round(latency, 2), response=resp)
    content = resp["choices"][0]["message"].get("content") or ""
    usage = resp.get("usage", {})
    return content, usage


def run_task(args):
    task_stem = args.task[:-3] if args.task.endswith(".py") else args.task
    taskdir = os.path.join(args.out, DRIVER_ID, task_stem)
    workspace = os.path.join(taskdir, "workspace")
    if os.path.isfile(os.path.join(taskdir, "meta.json")) and not args.force:
        print(json.dumps({"task": args.task, "error": "taskdir has a prior attempt (meta.json); use --force to wipe and rerun"}))
        return 2
    if args.force and os.path.isdir(taskdir):
        shutil.rmtree(taskdir)
    transcript = Transcript(os.path.join(taskdir, "transcript.jsonl"))

    meta = {
        "task": args.task,
        "driver": DRIVER_ID,
        "served_model": args.model,
        "endpoint": args.endpoint,
        "start_ts": now_iso(),
        "cap": CAP,
        "wall_cap_s": WALL_CAP_S,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "infra_restart": False,
        "prereg": "preregistered/phase2-agent-runs-2026-08-31.md frozen at 9cba7d0",
    }
    t0 = time.time()
    try:
        meta["versions"] = versions_block()
        state = endpoint_state(args.endpoint, transcript, "task_start")
        wait_deadline = time.time() + TASK_START_WAIT_S
        while not state.get("ok") and time.time() < wait_deadline:
            transcript.log("endpoint_wait", sleeping_s=ENDPOINT_POLL_S)
            time.sleep(ENDPOINT_POLL_S)
            state = endpoint_state(args.endpoint, transcript, "task_start_retry")
        meta["endpoint_state_start"] = state
        if not state.get("ok"):
            raise RuntimeError("endpoint down at task start after wait: " + str(state))

        # Workspace is disposable; the meta.json guard above protects prior run data.
        build_meta = ws.build(args.task, args.template, args.level1, workspace, force=True)
        transcript.log("workspace_built", **build_meta)
        meta["workspace_meta"] = build_meta

        with open(os.path.join(workspace, "model.py"), "r", encoding="utf-8") as fh:
            model_src = fh.read()
        with open(os.path.join(workspace, "SKILL.md"), "r", encoding="utf-8") as fh:
            skill_src = fh.read()

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Task: {args.task}\n\n"
                    f"model.py:\n```python\n{model_src}\n```\n\n"
                    f"SKILL.md:\n{skill_src}\n\n"
                    f"Begin. Reply with exactly one JSON object."
                ),
            },
        ]

        iterations = 0
        compile_attempts = 0
        noncompile = 0
        stop_reason = None
        verify_ever_passed = False
        last_profiling = None

        while iterations < CAP:
            elapsed = time.time() - t0
            if elapsed >= WALL_CAP_S:
                stop_reason = "wall_cap"
                break

            content = None
            chat_deadline = time.time() + CHAT_RETRY_S
            while True:
                try:
                    content, usage = chat(args.endpoint, args.model, messages, transcript)
                    break
                except Exception as exc:
                    transcript.log("endpoint_error", error=str(exc))
                    if time.time() >= chat_deadline:
                        transcript.log("endpoint_error", giving_up=True)
                        stop_reason = "infra_failure"
                        break
                    transcript.log("endpoint_wait", sleeping_s=ENDPOINT_POLL_S)
                    time.sleep(ENDPOINT_POLL_S)
            if content is None:
                break

            messages.append({"role": "assistant", "content": content})
            obj, err = extract_json(content)
            if obj is None:
                noncompile += 1
                transcript.log("parse_error", error=err, noncompile_streak=noncompile)
                if noncompile >= MAX_NONCOMPILE:
                    stop_reason = "no_code_action"
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your last reply was not a single valid JSON object ({err}). "
                            f"Reply with exactly one JSON object as specified. "
                            f"This does not consume an iteration, but {MAX_NONCOMPILE - noncompile} "
                            f"more such replies abort the task."
                        ),
                    }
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
                transcript.log("bad_action", action=action)
                noncompile += 1
                if noncompile >= MAX_NONCOMPILE:
                    stop_reason = "no_code_action"
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": 'Unrecognized action. Use action "run" (with your files) or "done".',
                    }
                )
                continue

            written, rejected = apply_files(workspace, files, transcript)
            iterations += 1
            compile_attempts += 1
            snap_name = f"iteration-{iterations:02d}"
            snapshot(taskdir, snap_name, workspace)

            elapsed = time.time() - t0
            remaining = WALL_CAP_S - elapsed
            feedback = [
                f"ITERATION {iterations}/{CAP} RESULTS. Elapsed {int(elapsed // 60)}m of "
                f"{WALL_CAP_S // 60}m budget. Files written: {written or 'none'}. "
                f"Rejected writes: {rejected or 'none'}."
            ]

            comp = run_cmd(
                workspace,
                ["bash", "utils/compile.sh"],
                min(COMPILE_TIMEOUT_S, max(1, remaining)),
                transcript,
            )
            feedback.append(f"\n=== COMPILE exit={comp['exit']} wall={comp['wall_s']}s ===")
            feedback.append(comp["stdout_tail"] or comp["stderr_tail"])

            if comp["exit"] == 0:
                ver = run_cmd(
                    workspace,
                    ["python3", "-m", "utils.verification"],
                    min(STEP_TIMEOUT_S, max(1, WALL_CAP_S - (time.time() - t0))),
                    transcript,
                )
                passed = ver["exit"] == 0 and "[PASS] verify success" in ver["stdout_tail"]
                verify_ever_passed = verify_ever_passed or passed
                feedback.append(f"\n=== VERIFICATION exit={ver['exit']} passed={passed} ===")
                feedback.append(ver["stdout_tail"] or ver["stderr_tail"])

                prof = run_cmd(
                    workspace,
                    ["python3", "-m", "utils.profiling"],
                    min(STEP_TIMEOUT_S, max(1, WALL_CAP_S - (time.time() - t0))),
                    transcript,
                )
                last_profiling = prof["stdout_tail"]
                feedback.append(f"\n=== PROFILING exit={prof['exit']} ===")
                feedback.append(prof["stdout_tail"] or prof["stderr_tail"])
            else:
                feedback.append("\nCompile failed; verification and profiling skipped.")

            feedback.append(
                f"\nContinue: reply with exactly one JSON object. "
                f"{CAP - iterations} iteration(s) left."
            )
            messages.append({"role": "user", "content": "\n".join(feedback)})

        if stop_reason is None:
            stop_reason = "cap_reached"

        snapshot(taskdir, "final", workspace)
        meta["endpoint_state_before_official_timing"] = endpoint_state(
            args.endpoint, transcript, "before_official_timing"
        )

        official = {"skipped": None}
        if os.path.isfile(os.path.join(workspace, "cuda_extension.so")) and os.path.isfile(
            os.path.join(workspace, "model_new.py")
        ):
            if args.task in ws.TASKS:
                ot = run_cmd(
                    os.path.dirname(os.path.abspath(__file__)),
                    [
                        "python3",
                        "phase2_official_time.py",
                        "--workspace",
                        workspace,
                        "--task",
                        args.task,
                        "--level1",
                        args.level1,
                    ],
                    STEP_TIMEOUT_S,
                    transcript,
                )
                try:
                    official = json.loads(ot["stdout_tail"])
                except json.JSONDecodeError:
                    official = {"error": "official timing output unparseable", "raw": ot}
            else:
                official = {"skipped": "smoke mode has no Phase 1 denominator"}
        else:
            official = {"skipped": "no compiled extension or model_new.py at task end"}
        with open(os.path.join(taskdir, "official_timing.json"), "w", encoding="utf-8") as fh:
            json.dump(official, fh, indent=1)

        meta.update(
            {
                "stop_reason": stop_reason,
                "iterations_used": iterations,
                "compile_attempts": compile_attempts,
                "verify_ever_passed": verify_ever_passed,
                "last_profiling_output": last_profiling,
                "wall_s": round(time.time() - t0, 1),
                "end_ts": now_iso(),
                "official_timing": official.get("error")
                or official.get("skipped")
                or "collected",
            }
        )
        with open(os.path.join(taskdir, "meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=1)
        transcript.log("task_summary", stop_reason=stop_reason, iterations=iterations)
        transcript.close()

        run_log = os.path.join(args.out, "run-log.jsonl")
        with open(run_log, "a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "ts": now_iso(),
                        "driver": DRIVER_ID,
                        "task": args.task,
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
    cases = [
        ('{"thought": "x", "files": {}, "action": "run"}', True),
        ('Sure!\n```json\n{"thought": "x", "files": {}, "action": "run"}\n```\nDone.', True),
        ('prefix {"thought": "x", "action": "done"} suffix', True),
        ('{"thought": "x", "files": {"kernels/a.cu": "__global__ void k() {}"}, "action": "run"}', True),
        ("no json here", False),
        ('{"broken": ', False),
        ('[1, 2, 3]', False),
    ]
    ok = True
    for text, should_parse in cases:
        obj, err = extract_json(text)
        parsed = obj is not None
        if parsed != should_parse:
            ok = False
            print(f"FAIL extract_json: {text[:50]!r} parsed={parsed} err={err}")
    guard_cases = [
        ("model_new.py", True),
        ("kernels/a.cu", True),
        ("kernels/sub/a.cu", True),
        ("utils/x.py", False),
        ("binding.cpp", False),
        ("binding_registry.h", False),
        ("model.py", False),
        ("../evil.py", False),
        ("kernels/../model.py", False),
        ("/etc/passwd", False),
        ("kernels/", False),
        ("", False),
    ]
    for path, expected in guard_cases:
        if allowed_path(path) != expected:
            ok = False
            print(f"FAIL allowed_path: {path!r}")
    print("SELFTEST PASS" if ok else "SELFTEST FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", help="KernelBench task filename, or 'axpby' for smoke mode")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    ap.add_argument("--template", default=ws.DEFAULT_TEMPLATE)
    ap.add_argument("--level1", default=ws.DEFAULT_LEVEL1)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--force", action="store_true", help="rebuild an existing workspace")
    ap.add_argument("--dry-run", action="store_true", help="build workspace and show prompts, no endpoint calls")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if not args.task:
        ap.error("--task required (or --selftest)")
    if args.task not in ws.TASKS and args.task != "axpby":
        ap.error(f"unknown task {args.task!r}")

    if args.dry_run:
        task_stem = args.task[:-3] if args.task.endswith(".py") else args.task
        workspace = os.path.join(args.out, DRIVER_ID, task_stem, "workspace")
        meta = ws.build(args.task, args.template, args.level1, workspace, force=args.force)
        print(json.dumps({"dry_run": True, "workspace": workspace, "build": meta}, indent=1))
        print("SYSTEM PROMPT:\n" + SYSTEM_PROMPT)
        return 0
    return run_task(args)


if __name__ == "__main__":
    sys.exit(main())
