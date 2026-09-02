#!/usr/bin/env python3
"""Phase 2 summarizer.

Reads results/phase2/<driver>/<task>/ (meta.json, transcripts, official timing)
plus the Phase 1 denominators from results/phase1-baselines-sm121-2026-08-19.jsonl,
computes the preregistered metrics, and evaluates H3/H4/H5 per
preregistered/phase2-agent-runs-2026-08-31.md. Writes results/phase2/summary.json
and prints a compact table.

Official timing preference per task: official_timing_quiescent.json (post-run
quiescent sweep) if present, else official_timing.json (at task end).
"""

import json
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PHASE2 = os.path.join(REPO, "results", "phase2")
DENOMS = os.path.join(REPO, "results", "phase1-baselines-sm121-2026-08-19.jsonl")
TASK91 = "91_cumsum_reverse"


def load_denominators():
    den = {}
    with open(DENOMS, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line.startswith("{"):
                continue
            rec = json.loads(line)
            den[rec["task"][:-3]] = {
                "eager_mean": sum(rec["eager_ms"]) / len(rec["eager_ms"]),
                "compile_mean": sum(rec["compile_ms"]) / len(rec["compile_ms"]),
            }
    return den


def last_verify_passed(taskdir):
    best = None
    tpath = os.path.join(taskdir, "transcript.jsonl")
    if not os.path.isfile(tpath):
        return None
    with open(tpath, encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = rec.get("kind")
            if kind == "step_result":
                ver = rec.get("verify")
                if isinstance(ver, dict):
                    best = bool(ver.get("passed"))
            elif kind == "tool_result":
                cmd = rec.get("cmd") or []
                if "utils.verification" in " ".join(cmd):
                    best = rec.get("exit") == 0 and "[PASS] verify success" in (rec.get("stdout_tail") or "")
    return best


def load_official(taskdir):
    for name in ("official_timing_quiescent.json", "official_timing.json"):
        path = os.path.join(taskdir, name)
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    obj = json.load(fh)
            except json.JSONDecodeError:
                continue
            if obj.get("kernel_mean_ms") is not None:
                obj["_source"] = name
                return obj
    return None


def geomean(vals):
    if not vals:
        return None
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def summarize_driver(driver, den):
    ddir = os.path.join(PHASE2, driver)
    rows = []
    if not os.path.isdir(ddir):
        return rows
    for task in sorted(os.listdir(ddir)):
        taskdir = os.path.join(ddir, task)
        if not os.path.isdir(taskdir) or task == "axpby":
            continue
        meta = {}
        mpath = os.path.join(taskdir, "meta.json")
        if os.path.isfile(mpath):
            with open(mpath, encoding="utf-8") as fh:
                meta = json.load(fh)
        official = load_official(taskdir)
        d = den.get(task, {})
        kernel = official.get("kernel_mean_ms") if official else None
        row = {
            "task": task,
            "stop_reason": meta.get("stop_reason"),
            "iterations": meta.get("iterations_used"),
            "wall_s": meta.get("wall_s"),
            "infra_restart": meta.get("infra_restart", False),
            "verify_final": last_verify_passed(taskdir),
            "verify_ever": meta.get("verify_ever_passed"),
            "kernel_mean_ms": kernel,
            "max_abs_diff": official.get("max_abs_diff") if official else None,
            "timing_source": official.get("_source") if official else None,
            "eager_denom_ms": d.get("eager_mean"),
            "compile_denom_ms": d.get("compile_mean"),
            "faster_vs_compile": (kernel < d["compile_mean"]) if (kernel is not None and d.get("compile_mean")) else None,
            "faster_vs_eager": (kernel < d["eager_mean"]) if (kernel is not None and d.get("eager_mean")) else None,
        }
        rows.append(row)
    return rows


def aggregate(rows):
    n = len(rows)
    passed = [r for r in rows if r["verify_final"]]
    timed = [r for r in rows if r["kernel_mean_ms"] is not None]
    fc = [r for r in timed if r["faster_vs_compile"]]
    fe = [r for r in timed if r["faster_vs_eager"]]
    pairs = [
        (r["task"], r["compile_denom_ms"] / r["kernel_mean_ms"])
        for r in timed
        if r.get("compile_denom_ms")
    ]
    ratios = [x for _, x in pairs]
    ratios9 = [x for t, x in pairs if not t.startswith("91_")]
    return {
        "tasks": n,
        "pass_rate_final_verify": len(passed) / n if n else None,
        "faster_rate_vs_compile": len(fc) / n if n else None,
        "faster_rate_vs_eager": len(fe) / n if n else None,
        "geomean_speedup_vs_compile_10": geomean(ratios),
        "geomean_speedup_vs_compile_excl91": geomean(ratios9),
        "pass_tasks": [r["task"] for r in passed],
        "faster_compile_tasks": [r["task"] for r in fc],
        "faster_eager_tasks": [r["task"] for r in fe],
    }


def main():
    den = load_denominators()
    out = {"denominators_from": os.path.basename(DENOMS), "drivers": {}}
    for driver in ("qwen", "claude"):
        rows = summarize_driver(driver, den)
        if not rows:
            continue
        out["drivers"][driver] = {"rows": rows, "aggregate": aggregate(rows)}

    q = out["drivers"].get("qwen", {}).get("aggregate")
    c = out["drivers"].get("claude", {}).get("aggregate")
    hyp = {}
    if q:
        hyp["H3_qwen"] = "PASS" if (q["pass_rate_final_verify"] or 0) >= 0.1 else "REJECT"
        hyp["H4_qwen"] = "PASS" if (q["faster_rate_vs_compile"] or 0) >= 0.1 else "REJECT"
    if c:
        hyp["H3_claude"] = "PASS" if (c["pass_rate_final_verify"] or 0) >= 0.1 else "REJECT"
        hyp["H4_claude"] = "PASS" if (c["faster_rate_vs_compile"] or 0) >= 0.1 else "REJECT"
    if q and c:
        hyp["H5_claude_ge_qwen"] = (
            "CONFIRMED" if (c["faster_rate_vs_compile"] or 0) >= (q["faster_rate_vs_compile"] or 0)
            else "VIOLATED"
        )
    out["hypotheses"] = hyp

    os.makedirs(PHASE2, exist_ok=True)
    with open(os.path.join(PHASE2, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)

    for driver, data in out["drivers"].items():
        agg = data["aggregate"]
        print(f"--- {driver} ---")
        print(
            "pass {}/{}  faster-vs-compile {}/{}  faster-vs-eager {}/{}  "
            "geomean(x10) {}  geomean(excl91) {}".format(
                len(agg["pass_tasks"]), agg["tasks"],
                len(agg["faster_compile_tasks"]), agg["tasks"],
                len(agg["faster_eager_tasks"]), agg["tasks"],
                round(agg["geomean_speedup_vs_compile_10"], 3) if agg["geomean_speedup_vs_compile_10"] else None,
                round(agg["geomean_speedup_vs_compile_excl91"], 3) if agg["geomean_speedup_vs_compile_excl91"] else None,
            )
        )
        for r in data["rows"]:
            print(
                "  {:>3} {:<58} stop={:<20} ver={} kernel={} compile_denom={}".format(
                    r["task"].split("_")[0], r["task"][:58],
                    str(r["stop_reason"]), r["verify_final"],
                    round(r["kernel_mean_ms"], 3) if r["kernel_mean_ms"] else None,
                    round(r["compile_denom_ms"], 3) if r["compile_denom_ms"] else None,
                )
            )
    print("hypotheses:", json.dumps(hyp))
    print("summary written to results/phase2/summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
