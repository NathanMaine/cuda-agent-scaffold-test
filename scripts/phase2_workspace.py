#!/usr/bin/env python3
"""Phase 2 workspace builder.

Builds one fresh agent workspace per (driver, task) exactly as ruled in
preregistered/phase2-agent-runs-2026-08-31.md, section "Workspace":
  - fresh copy of upstream-cuda-agent/agent_workdir
  - model.py replaced by the KernelBench task file (kept as-is for the axpby smoke)
  - kernels/ emptied, model_new.py removed, build artifacts removed
  - SKILL.md adapted (no sudo, no TORCH_CUDA_ARCH_LIST=9.0), diff saved alongside
  - binding.cpp, binding_registry.h, utils/ untouched

Usage:
  python3 phase2_workspace.py --task 21_Sigmoid.py --dest /path/to/workspace
  python3 phase2_workspace.py --task axpby --dest /path/to/workspace   # smoke mode

Prints a JSON summary on success. Exit 0 ok, 1 error, 2 usage.
"""

import argparse
import difflib
import json
import os
import shutil
import sys
from datetime import datetime, timezone

TASKS = [
    "1_Square_matrix_multiplication_.py",
    "11_4D_tensor_matrix_multiplication.py",
    "21_Sigmoid.py",
    "31_ELU.py",
    "41_Max_Pooling_1D.py",
    "51_Argmax_over_a_dimension.py",
    "61_conv_transposed_3D__square_input__square_kernel.py",
    "71_conv_transposed_2D__asymmetric_input__square_kernel.py",
    "81_conv_transposed_2D_asymmetric_input_square_kernel___dilated____padded____strided__.py",
    "91_cumsum_reverse.py",
]

DEFAULT_TEMPLATE = os.path.expanduser("~/cuda-agent-testbed/agent_workdir")
DEFAULT_LEVEL1 = os.path.expanduser("~/cuda-agent-testbed/phase1/level1")

# The two documented SKILL.md adaptations from the prereg. Exact upstream strings
# first, adapted strings second. Build fails if an upstream string is missing
# (guards against upstream drift).
SKILL_SUBSTITUTIONS = [
    ("sudo python3 -m utils.verification", "python3 -m utils.verification"),
    ("sudo python3 -m utils.profiling", "python3 -m utils.profiling"),
    ("TORCH_CUDA_ARCH_LIST=9.0 bash utils/compile.sh", "bash utils/compile.sh"),
]

IGNORE = shutil.ignore_patterns("build", "cuda_extension.so", "__pycache__", ".DS_Store")


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def adapt_skill(text):
    out = text
    applied = []
    for old, new in SKILL_SUBSTITUTIONS:
        if old in out:
            out = out.replace(old, new)
            applied.append({"from": old, "to": new})
        else:
            raise RuntimeError(f"SKILL.md adaptation target not found: {old!r}")
    return out, applied


def build(task, template, level1, dest, force=False):
    if task != "axpby" and task not in TASKS:
        raise ValueError(f"unknown task {task!r}; must be one of TASKS or 'axpby'")
    template = os.path.abspath(template)
    dest = os.path.abspath(dest)
    if not os.path.isdir(template):
        raise FileNotFoundError(f"template not found: {template}")
    if os.path.exists(dest):
        if not force:
            raise FileExistsError(f"dest exists (use force to rebuild): {dest}")
        shutil.rmtree(dest)

    shutil.copytree(template, dest, ignore=IGNORE, symlinks=False)

    kernels_dir = os.path.join(dest, "kernels")
    os.makedirs(kernels_dir, exist_ok=True)
    for name in os.listdir(kernels_dir):
        path = os.path.join(kernels_dir, name)
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)

    for stale in ("model_new.py", "cuda_extension.so"):
        path = os.path.join(dest, stale)
        if os.path.exists(path):
            os.remove(path)
    for stale_dir in ("build", "__pycache__"):
        path = os.path.join(dest, stale_dir)
        if os.path.isdir(path):
            shutil.rmtree(path)

    task_source = None
    if task == "axpby":
        if not os.path.isfile(os.path.join(dest, "model.py")):
            raise FileNotFoundError("smoke mode needs the template model.py (axpby)")
    else:
        task_source = os.path.join(level1, task)
        if not os.path.isfile(task_source):
            raise FileNotFoundError(f"task file not found: {task_source}")
        shutil.copyfile(task_source, os.path.join(dest, "model.py"))

    skill_path = os.path.join(dest, "SKILL.md")
    with open(skill_path, "r", encoding="utf-8") as fh:
        upstream_skill = fh.read()
    adapted, applied = adapt_skill(upstream_skill)
    with open(skill_path, "w", encoding="utf-8") as fh:
        fh.write(adapted)
    diff = "".join(
        difflib.unified_diff(
            upstream_skill.splitlines(keepends=True),
            adapted.splitlines(keepends=True),
            fromfile="SKILL.md.upstream",
            tofile="SKILL.md.adapted",
        )
    )
    with open(os.path.join(dest, "SKILL.md.diff"), "w", encoding="utf-8") as fh:
        fh.write(diff)

    meta = {
        "built_ts": now_iso(),
        "task": task,
        "task_source": task_source,
        "template": template,
        "level1": os.path.abspath(level1),
        "skill_adaptations": applied,
        "builder": "phase2_workspace.py",
    }
    with open(os.path.join(dest, "workspace_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True, help="KernelBench task filename, or 'axpby' for smoke mode")
    ap.add_argument("--template", default=DEFAULT_TEMPLATE)
    ap.add_argument("--level1", default=DEFAULT_LEVEL1)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--force", action="store_true", help="rebuild over an existing dest")
    args = ap.parse_args()
    try:
        meta = build(args.task, args.template, args.level1, args.dest, args.force)
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
