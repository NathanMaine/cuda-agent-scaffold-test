#!/usr/bin/env python3
"""Phase 2 official timing for one final workspace.

Reuses the Phase 1 method exactly (preregistered/phase2-agent-runs-2026-08-31.md,
section "Official timing method"): CUDA events, 10 warmup iters, 3 reps x 100 timed
iters, seed 42, fp32 KernelBench defaults, torch.no_grad. ModelNew is initialized
with Model's state_dict exactly as utils/verification.py does.

RNG fidelity: Phase 1 seeded once and consumed the RNG in task order
(get_init_inputs, Model.__init__, get_inputs per task). To give task N the same
input draws its Phase 1 denominator used, this script replays that consumption for
all earlier tasks in the frozen order before measuring task N.

Usage:
  python3 phase2_official_time.py --workspace /path/to/workspace --task 21_Sigmoid.py

Prints one JSON object. Exit 0 ok, 1 error.
"""

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback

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

SEED = 42
WARMUP = 10
ITERS = 100
REPS = 3


def load_mod(path):
    spec = importlib.util.spec_from_file_location("task_mod", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def to_cuda(xs):
    import torch
    if torch.is_tensor(xs):
        return xs.cuda()
    if isinstance(xs, (list, tuple)):
        return [to_cuda(x) for x in xs]
    return xs


def bench(fn, inputs, warmup=WARMUP, iters=ITERS, reps=REPS):
    import torch
    times = []
    with torch.no_grad():
        for _ in range(warmup):
            fn(*inputs)
        torch.cuda.synchronize()
        for _ in range(reps):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(iters):
                fn(*inputs)
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e) / iters)
    return times


def max_abs_diff(actual, expected):
    import torch
    if torch.is_tensor(actual) and torch.is_tensor(expected):
        return float((actual - expected).abs().max().item())
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        vals = [max_abs_diff(a, b) for a, b in zip(actual, expected)]
        return max(v for v in vals if v is not None) if any(v is not None for v in vals) else None
    if isinstance(actual, dict) and isinstance(expected, dict):
        vals = [max_abs_diff(actual[k], expected[k]) for k in expected]
        return max(v for v in vals if v is not None) if any(v is not None for v in vals) else None
    return None


def replay_rng(level1, upto_task):
    """Consume the RNG exactly as phase1_baseline.py did for tasks before upto_task."""
    for t in TASKS:
        if t == upto_task:
            return
        m = load_mod(os.path.join(level1, t))
        model = m.Model(*m.get_init_inputs()).cuda()
        _ = to_cuda(m.get_inputs())
        del model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--level1", default=os.path.expanduser("~/cuda-agent-testbed/phase1/level1"))
    args = ap.parse_args()

    if args.task not in TASKS:
        print(json.dumps({"error": f"unknown task {args.task!r}"}))
        return 1

    # model_new.py does `import cuda_extension`; the built .so sits in the
    # workspace root, which is not on sys.path when this script is invoked
    # from the phase2 tooling directory.
    sys.path.insert(0, os.path.abspath(args.workspace))

    import torch

    out = {
        "task": args.task,
        "seed": SEED,
        "method": "cuda_events, warmup 10, 3 reps x 100 iters (Phase 1 method)",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "measured_ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    try:
        torch.manual_seed(SEED)
        replay_rng(args.level1, args.task)

        model_mod = load_mod(os.path.join(args.workspace, "model.py"))
        new_mod = load_mod(os.path.join(args.workspace, "model_new.py"))

        init_inputs = model_mod.get_init_inputs()
        if not isinstance(init_inputs, (list, tuple)):
            init_inputs = [init_inputs]
        model = model_mod.Model(*init_inputs).cuda()
        inputs = to_cuda(model_mod.get_inputs())
        if not isinstance(inputs, (list, tuple)):
            inputs = [inputs]

        new_model = new_mod.ModelNew(*init_inputs).eval().cuda()
        new_model.load_state_dict(model.state_dict())

        with torch.no_grad():
            ref = model(*inputs)
            out_new = new_model(*inputs)
        out["max_abs_diff"] = max_abs_diff(out_new, ref)

        out["eager_ms"] = bench(model, inputs)
        out["kernel_ms"] = bench(new_model, inputs)
        out["eager_mean_ms"] = sum(out["eager_ms"]) / REPS
        out["kernel_mean_ms"] = sum(out["kernel_ms"]) / REPS
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["trace"] = traceback.format_exc()[-2000:]
        print(json.dumps(out))
        return 1
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
