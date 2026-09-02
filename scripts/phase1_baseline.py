import importlib.util, json, os, sys, time, traceback, torch

SEED = 42
TASKS = [
 "1_Square_matrix_multiplication_.py","11_4D_tensor_matrix_multiplication.py",
 "21_Sigmoid.py","31_ELU.py","41_Max_Pooling_1D.py","51_Argmax_over_a_dimension.py",
 "61_conv_transposed_3D__square_input__square_kernel.py",
 "71_conv_transposed_2D__asymmetric_input__square_kernel.py",
 "81_conv_transposed_2D_asymmetric_input_square_kernel___dilated____padded____strided__.py",
 "91_cumsum_reverse.py",
]
BASE = os.path.dirname(os.path.abspath(__file__))
LEVEL = os.path.join(BASE, "level1")

def load_mod(path):
    spec = importlib.util.spec_from_file_location("task_mod", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def to_cuda(xs):
    return [x.cuda() if torch.is_tensor(x) else x for x in xs]

def bench(fn, inputs, warmup=10, iters=100, reps=3):
    times = []
    with torch.no_grad():
        for _ in range(warmup):
            fn(*inputs)
        torch.cuda.synchronize()
        for _ in range(reps):
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(iters):
                fn(*inputs)
            e.record(); torch.cuda.synchronize()
            times.append(s.elapsed_time(e) / iters)
    return times

results = {"env": {"torch": torch.__version__, "cuda": torch.version.cuda,
                   "gpu": torch.cuda.get_device_name(0), "seed": SEED}, "tasks": []}
if len(sys.argv) > 1:
    TASKS = [sys.argv[1]]
print(json.dumps(results["env"]), flush=True)
torch.manual_seed(SEED)
for t in TASKS:
    entry = {"task": t}
    try:
        m = load_mod(os.path.join(LEVEL, t))
        model = m.Model(*m.get_init_inputs()).cuda()
        inputs = to_cuda(m.get_inputs())
        with torch.no_grad():
            ref = model(*inputs)
        entry["eager_ms"] = bench(model, inputs)
        cmodel = torch.compile(model)
        t0 = time.time()
        with torch.no_grad():
            out = cmodel(*inputs)
        entry["compile_wall_s"] = round(time.time() - t0, 2)
        entry["max_abs_diff"] = float((out - ref).abs().max().item()) if torch.is_tensor(out) else None
        entry["compile_ms"] = bench(cmodel, inputs)
    except Exception as ex:
        entry["error"] = f"{type(ex).__name__}: {ex}"
        entry["trace"] = traceback.format_exc()[-2000:]
    results["tasks"].append(entry)
    print(json.dumps({k: v for k, v in entry.items() if k != "trace"}), flush=True)
json.dump(results, open(os.path.join(BASE, "phase1_results.json"), "w"), indent=1)
print("PHASE1_DONE", flush=True)
