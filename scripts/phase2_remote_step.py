#!/usr/bin/env python3
"""Phase 2 remote step executor (runs on the Spark).

Reads one JSON blob on stdin, applies the driver's files to the workspace with the
same write-path guard as the local harnesses, snapshots the iteration, runs the
compile + verification + profiling loop, and prints one JSON blob on stdout.

stdin:  {"workspace": "...", "taskdir": "...", "iter": 3,
         "files": {"kernels/a.cu": "...", "model_new.py": "..."}}
stdout: {"written": [...], "rejected": [...],
         "compile": {"exit": 0, "wall_s": 6.1, "stdout_tail": "...", ...},
         "verify":  {"exit": 0, "passed": true, ...} | null,
         "profile": {"exit": 0, ...} | null}

Never imports torch. Exit 0 if the step ran (whatever the compile outcome), 1 on
infrastructure error.
"""

import json
import os
import shutil
import subprocess
import sys
import time

TAIL_CHARS = 3000
COMPILE_TIMEOUT_S = 900
STEP_TIMEOUT_S = 600


def allowed_path(path):
    if not isinstance(path, str) or not path:
        return False
    if os.path.isabs(path) or ".." in path.split("/"):
        return False
    if os.path.normpath(path) != path:
        return False
    if path == "model_new.py":
        return True
    return path.startswith("kernels/") and len(path) > len("kernels/")


def run_cmd(workspace, cmd, timeout_s):
    env = os.environ.copy()
    env["PATH"] = "/usr/local/cuda/bin:" + os.path.expanduser("~/.local/bin") + ":" + env.get("PATH", "")
    env["CUDA_HOME"] = "/usr/local/cuda"
    env["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd, cwd=workspace, env=env, capture_output=True, text=True, timeout=timeout_s
        )
        return {
            "cmd": cmd,
            "exit": proc.returncode,
            "wall_s": round(time.time() - t0, 2),
            "stdout_tail": proc.stdout[-TAIL_CHARS:],
            "stderr_tail": proc.stderr[-TAIL_CHARS:],
            "timeout": False,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "cmd": cmd,
            "exit": None,
            "wall_s": round(time.time() - t0, 2),
            "stdout_tail": (exc.stdout or "")[-TAIL_CHARS:] if isinstance(exc.stdout, str) else "",
            "stderr_tail": (exc.stderr or "")[-TAIL_CHARS:] if isinstance(exc.stderr, str) else "",
            "timeout": True,
        }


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


def main():
    try:
        req = json.load(sys.stdin)
    except Exception as exc:
        print(json.dumps({"error": f"bad stdin JSON: {exc}"}))
        return 1
    workspace = req.get("workspace")
    taskdir = req.get("taskdir")
    it = int(req.get("iter", 0))
    files = req.get("files") or {}
    if not workspace or not os.path.isdir(workspace):
        print(json.dumps({"error": f"workspace missing: {workspace}"}))
        return 1

    out = {"iter": it}
    written, rejected = [], []
    for path, content in files.items():
        if not allowed_path(path) or not isinstance(content, str):
            rejected.append(path)
            continue
        dest = os.path.join(workspace, path)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "w", encoding="utf-8") as fh:
            fh.write(content)
        written.append(path)
    out["written"] = written
    out["rejected"] = rejected

    if taskdir:
        snapshot(taskdir, f"iteration-{it:02d}", workspace)

    comp = run_cmd(workspace, ["bash", "utils/compile.sh"], COMPILE_TIMEOUT_S)
    out["compile"] = comp
    if comp["exit"] == 0:
        ver = run_cmd(workspace, ["python3", "-m", "utils.verification"], STEP_TIMEOUT_S)
        ver["passed"] = ver["exit"] == 0 and "[PASS] verify success" in ver["stdout_tail"]
        out["verify"] = ver
        out["profile"] = run_cmd(workspace, ["python3", "-m", "utils.profiling"], STEP_TIMEOUT_S)
    else:
        out["verify"] = None
        out["profile"] = None
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
