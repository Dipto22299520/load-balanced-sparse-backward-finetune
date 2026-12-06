#!/usr/bin/env python3
"""
run_overnight.py - long unattended validation of the Phase 0 numbers.

  python run_overnight.py                                     # Llama-3.2-1B + Qwen2.5-1.5B, 12 repeats each
  python run_overnight.py --models meta-llama/Llama-3.2-1B --repeats 20 --hours 8
  python run_overnight.py --models tiny --repeats 2 --steps 3 --wave-reps 5     # 5-minute dry run

What it does:
  1. selftest.py (correctness of every mode, the profiler and the report).
  2. The full Phase 0 sweep (run_phase0.py) repeated --repeats times per model, models alternating.
     Rep 1 picks the batch / grad-ckpt setting for each model; every later rep is forced to the same
     setting, so all repeats are comparable.
  3. Variants on the first model, at the same setting:
       ckpt     gradient checkpointing on (how much it pulls full / dx_only toward 1)
       block64  64x64 tiles instead of 128x128 (tile census and wave sweep)
       math     SDPA math attention (how much a slow attention path would distort the ratios)
  4. overnight_summary.md: mean / std / min / max of every step time and ratio across repeats, how
     often each go / no-go check passed, drift over the night, and the variants against the main runs.

It stops starting new runs once --hours is used up. On Windows it keeps the PC awake while it runs
(the display may still turn off). Output: <out>/<gpu>/<timestamp>/.
"""

import argparse
import glob
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_phase0 as rp  # noqa: E402  (slug, Runner)

STEP_MODES = ["full", "dense_linears", "dx_only", "lora", "top_k_k4", "masked_d0.01", "masked_d0.05",
              "masked_d0.1"]


def keep_awake():
    if os.name != "nt":
        return False
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
    except Exception:
        return False


def _k32():
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t),
                                         ctypes.POINTER(ctypes.c_size_t)]
    k.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    k.GetSystemCpuSetInformation.argtypes = [ctypes.c_void_p, wintypes.ULONG, ctypes.POINTER(wintypes.ULONG),
                                             wintypes.HANDLE, wintypes.ULONG]
    return ctypes, wintypes, k


def performance_cores():
    """Windows on a hybrid CPU (Intel 12th gen and later: performance + efficiency cores): the logical
    processors of the fastest core type (highest EfficiencyClass in GetSystemCpuSetInformation),
    processor group 0. None elsewhere, or when every core is of one type."""
    if os.name != "nt":
        return None
    try:
        ctypes, wintypes, k = _k32()
        n = wintypes.ULONG(0)
        k.GetSystemCpuSetInformation(None, 0, ctypes.byref(n), None, 0)
        buf = (ctypes.c_ubyte * n.value)()
        if not n.value or not k.GetSystemCpuSetInformation(buf, n, ctypes.byref(n), None, 0):
            return None
        raw, off, cpus = bytes(buf), 0, []
        while off + 20 <= n.value:                # SYSTEM_CPU_SET_INFORMATION, one entry per logical processor
            size = int.from_bytes(raw[off:off + 4], "little")
            if size == 0:
                break
            if int.from_bytes(raw[off + 4:off + 8], "little") == 0:          # CpuSetInformation
                group = int.from_bytes(raw[off + 12:off + 14], "little")
                cpus.append((group, raw[off + 14], raw[off + 18]))           # group, logical index, efficiency class
            off += size
        classes = {e for g, _, e in cpus if g == 0}
        if len(classes) < 2:
            return None
        return sorted(lp for g, lp, e in cpus if g == 0 and e == max(classes))
    except Exception:
        return None


def process_affinity():
    """The logical processors this process may run on (Windows, group 0), or None."""
    if os.name != "nt":
        return None
    try:
        ctypes, _, k = _k32()
        proc, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not k.GetProcessAffinityMask(k.GetCurrentProcess(), ctypes.byref(proc), ctypes.byref(system)):
            return None
        return [i for i in range(64) if proc.value >> i & 1]
    except Exception:
        return None


def set_affinity(cpus=None):
    """Restrict this process to `cpus` (logical processors, group 0); None = every processor. Processes
    it starts afterwards inherit the mask. Windows only; returns True when the mask was set."""
    if os.name != "nt":
        return False
    try:
        ctypes, _, k = _k32()
        h = k.GetCurrentProcess()
        proc, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not k.GetProcessAffinityMask(h, ctypes.byref(proc), ctypes.byref(system)):
            return False
        mask = system.value if not cpus else sum(1 << c for c in cpus) & system.value
        return bool(mask) and bool(k.SetProcessAffinityMask(h, mask))
    except Exception:
        return False


def gpu_name():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        return out[0] if out else "gpu"
    except Exception:
        return "gpu"


def model_slug(m):
    return "tiny" if m == "tiny" else rp.slug(m.split("/")[-1])


def stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    m = statistics.mean(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return {"n": len(xs), "mean": m, "std": sd, "min": min(xs), "max": max(xs),
            "cv_pct": 100 * sd / m if m else 0.0}


def load_run(d):
    """Numbers from one run_phase0 result folder (None where a run is missing)."""
    if not d or not os.path.isdir(d):
        return None
    steps = {}
    for mode in STEP_MODES:
        f = os.path.join(d, f"step_{mode}.json")
        if os.path.exists(f):
            with open(f) as fh:
                steps[mode] = json.load(fh)
    ms = {k: v["step_ms_median"] for k, v in steps.items()}
    r = {"ms": ms, "verdict": None, "checks": {}, "setting": None, "wave_mean": None, "wave_at_sms": None,
         "sdpa": steps.get("full", {}).get("sdpa_backend"), "spread": {k: v.get("step_spread") for k, v in steps.items()}}
    full, dx = ms.get("full"), ms.get("dx_only")
    ratio = lambda a, b: (a / b) if a and b else None   # noqa: E731
    r["ratios"] = {"full / dx_only": ratio(full, dx),
                   "masked 0.05 / full": ratio(ms.get("masked_d0.05"), full),
                   "masked 0.01 / full": ratio(ms.get("masked_d0.01"), full),
                   "masked 0.1 / full": ratio(ms.get("masked_d0.1"), full),
                   "full / lora": ratio(full, ms.get("lora")),
                   "lora / dx_only": ratio(ms.get("lora"), dx),
                   "top_k 4 / full": ratio(ms.get("top_k_k4"), full),
                   "dense_linears / full": ratio(ms.get("dense_linears"), full),
                   "masked 0.05 / dense_linears": ratio(ms.get("masked_d0.05"), ms.get("dense_linears")),
                   "masked 0.05 / dx_only": ratio(ms.get("masked_d0.05"), dx)}
    waves = glob.glob(os.path.join(d, "wave_*.json"))
    if waves:
        with open(waves[0]) as fh:
            w = json.load(fh)
        under = [x["frac_of_dense_peak"] for x in w["rows"] if x["active_tiles"] <= w["sms"]]
        r["wave_mean"] = statistics.mean(under) if under else None
        r["wave_at_sms"] = next((x["frac_of_dense_peak"] for x in w["rows"] if x["active_tiles"] == w["sms"]), None)
    sf = os.path.join(d, "summary.json")
    if os.path.exists(sf):
        with open(sf) as fh:
            s = json.load(fh)
        r["verdict"] = s.get("verdict", "").split(":")[0]
        r["checks"] = {c["check"].split(":")[0]: c["result"] for c in s.get("checks", [])}
        # 1b / 2b rows: counted too, but they don't change the verdict
        r["checks"].update({c["check"].split(":")[0]: c["result"] for c in s.get("info", [])
                            if c.get("result") in ("pass", "fail")})
    cf = os.path.join(d, "run_config.json")
    if os.path.exists(cf):
        with open(cf) as fh:
            c = json.load(fh)
        r["setting"] = (c.get("batch"), c.get("grad_ckpt"))
    return r


def fmt_stat(s, nd=3, pct=False):
    if not s:
        return "| n/a | | | | |"
    f = (lambda v: f"{100 * v:.1f}%") if pct else (lambda v: f"{v:.{nd}f}")
    return f"| {f(s['mean'])} | {f(s['std'])} | {f(s['min'])} | {f(s['max'])} | {s['cv_pct']:.1f}% |"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["meta-llama/Llama-3.2-1B", "Qwen/Qwen2.5-1.5B"],
                    help="Hugging Face ids, or 'tiny'")
    ap.add_argument("--repeats", type=int, default=12)
    ap.add_argument("--hours", type=float, default=9.0, help="stop starting new runs after this long")
    ap.add_argument("--steps", type=int, default=20, help="timed steps per run (default 20)")
    ap.add_argument("--wave-reps", type=int, default=50)
    ap.add_argument("--variants", nargs="+", default=["ckpt", "block64", "math"],
                    choices=["ckpt", "block64", "math", "none"])
    ap.add_argument("--skip", nargs="+", default=[],
                    choices=["dense_linears", "dx_only", "lora", "top_k", "masked", "wave"],
                    help="runs to leave out of every sweep (passed to run_phase0.py)")
    ap.add_argument("--skip-selftest", action="store_true")
    ap.add_argument("--out", default=os.path.join("results", "overnight"))
    args = ap.parse_args()

    t_start = time.time()
    deadline = t_start + args.hours * 3600
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    gname = gpu_name()
    root = os.path.join(args.out, rp.slug(gname), stamp)
    os.makedirs(root, exist_ok=True)
    run = rp.Runner()
    run.set_log(os.path.join(root, "overnight.log"))
    awake = keep_awake()
    run.note(f"overnight validation on {gname} -> {root}")
    run.write(f"models {args.models} | repeats {args.repeats} | budget {args.hours} h | steps {args.steps} | "
              f"wave reps {args.wave_reps} | variants {args.variants} | skip {args.skip or 'nothing'} | "
              f"keep-awake {'on' if awake else 'n/a'}\n")
    py = sys.executable
    log = {"started": datetime.now().isoformat(timespec="seconds"), "gpu": gname, "runs": [], "selftest": None}

    def save_log():
        with open(os.path.join(root, "overnight_runs.json"), "w") as f:
            json.dump(log, f, indent=2)

    # 1. selftest
    if not args.skip_selftest:
        run.note("selftest")
        rc = run([py, os.path.join(HERE, "selftest.py"), "--json", os.path.join(root, "selftest.json")])
        log["selftest"] = "pass" if rc == 0 else f"FAILED (exit {rc})"
        save_log()

    def sweep(model, out, extra, variant=None):
        cmd = [py, os.path.join(HERE, "run_phase0.py"), "--out", out, "--steps", str(args.steps),
               "--wave-reps", str(args.wave_reps)] + (["--tiny"] if model == "tiny" else ["--model", model]) + \
              (["--skip", *args.skip] if args.skip else []) + extra
        t0 = time.time()
        rc = run(cmd)
        d = os.path.join(out, rp.slug(gname), model_slug(model))
        entry = {"model": model, "out": d, "extra": extra, "exit": rc, "minutes": round((time.time() - t0) / 60, 1),
                 "finished": datetime.now().isoformat(timespec="seconds")}
        if variant:
            entry["variant"] = variant
        log["runs"].append(entry)
        save_log()
        return entry

    # 2. repeats
    setting = {}          # model -> (batch, grad_ckpt) chosen in rep 1
    stopped_early = False
    for r in range(1, args.repeats + 1):
        for m in args.models:
            if time.time() > deadline:
                stopped_early = True
                break
            extra = []
            if m in setting:
                b, ck = setting[m]
                extra = ["--batch", str(b), "--oom-fallback", "none"] + (["--grad-ckpt"] if ck else [])
            run.note(f"rep {r}/{args.repeats}  {m}  {' '.join(extra)}  "
                     f"({(time.time() - t_start) / 3600:.1f} h elapsed)")
            e = sweep(m, os.path.join(root, f"rep{r:02d}"), extra)
            if m not in setting:
                res = load_run(e["out"])
                if res and res["setting"]:
                    setting[m] = res["setting"]
                    run.write(f"setting for every later {m} repeat: batch {setting[m][0]}, "
                              f"grad-ckpt {'on' if setting[m][1] else 'off'}\n")
        if stopped_early:
            run.write("time budget used up: no more repeats\n")
            break

    # 3. variants on the first model
    m0 = args.models[0]
    variants = [v for v in args.variants if v != "none"]
    if variants and m0 in setting:
        b, ck = setting[m0]
        base = ["--batch", str(b), "--oom-fallback", "none"] + (["--grad-ckpt"] if ck else [])
        spec = {"ckpt": None if ck else ["--batch", str(b), "--oom-fallback", "none", "--grad-ckpt"],
                "block64": base + ["--block", "64"],
                "math": base + ["--sdpa", "math"]}
        for v in variants:
            if time.time() > deadline:
                run.write(f"time budget used up: variant {v} skipped\n")
                continue
            if spec[v] is None:
                run.write(f"variant {v} skipped: the main runs already use grad-ckpt\n")
                continue
            run.note(f"variant {v}  {m0}")
            sweep(m0, os.path.join(root, "variants", v), spec[v], variant=v)

    # 4. summary
    run.note("summary")
    text, summary = summarize(root, args, log, setting, gname, t_start, stopped_early)
    with open(os.path.join(root, "overnight_summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(root, "overnight_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    run.write(text + "\n")
    run.write(f"\nsaved {os.path.join(root, 'overnight_summary.md')}\n")


def summarize(root, args, log, setting, gname, t_start, stopped_early):
    L = []
    out = L.append
    hours = (time.time() - t_start) / 3600
    out("# Overnight Phase 0 validation")
    out("")
    out(f"- GPU: **{gname}**")
    out(f"- started {log['started']}, ran {hours:.1f} h" + (" (stopped at the time budget)" if stopped_early else ""))
    out(f"- selftest: **{log['selftest'] or 'skipped'}**")
    out(f"- {args.steps} timed steps per run, wave sweep with {args.wave_reps} reps per point")
    failed = [r for r in log["runs"] if r["exit"] != 0]
    out(f"- runs: {len(log['runs'])} sweeps, {len(failed)} with a failed stage")
    out("")
    summary = {"gpu": gname, "hours": hours, "selftest": log["selftest"], "models": {}, "variants": {}}

    for m in args.models:
        reps = [load_run(r["out"]) for r in log["runs"] if r["model"] == m and "variant" not in r]
        reps = [x for x in reps if x]
        if not reps:
            continue
        out(f"## {m}")
        out("")
        s = setting.get(m)
        settings_seen = {x["setting"] for x in reps}
        out(f"{len(reps)} repeats | setting: batch {s[0] if s else '?'}, grad-ckpt "
            f"{'on' if s and s[1] else 'off'} | attention: {', '.join(sorted({str(x['sdpa']) for x in reps}))}"
            + ("" if len(settings_seen) <= 1 else f" | **WARNING: settings differ between repeats {settings_seen}**"))
        out("")
        out("| metric | mean | std | min | max | CV |")
        out("|---|---:|---:|---:|---:|---:|")
        msum = {}
        for k in STEP_MODES:
            st = stats([x["ms"].get(k) for x in reps])
            msum[f"{k} ms"] = st
            out(f"| {k} step ms " + fmt_stat(st, 1))
        for k in reps[0]["ratios"]:
            st = stats([x["ratios"].get(k) for x in reps])
            msum[k] = st
            out(f"| **{k}** " + fmt_stat(st, 3))
        for k, lab in (("wave_mean", "wave mean over 1..SMs tiles"), ("wave_at_sms", "wave at exactly SMs tiles")):
            st = stats([x[k] for x in reps])
            msum[lab] = st
            out(f"| {lab} " + fmt_stat(st, pct=True))
        out("")
        # check pass counts and verdicts
        checks = {}
        for x in reps:
            for c, res in x["checks"].items():
                checks.setdefault(c, {}).setdefault(res, 0)
                checks[c][res] += 1
        verdicts = {}
        for x in reps:
            verdicts[x["verdict"]] = verdicts.get(x["verdict"], 0) + 1
        out("| check | results across repeats |")
        out("|---|---|")
        for c, res in checks.items():
            out(f"| {c} | " + ", ".join(f"{k} x{v}" for k, v in sorted(res.items())) + " |")
        out(f"| **verdict** | " + ", ".join(f"**{k}** x{v}" for k, v in verdicts.items()) + " |")
        out("")
        fulls = [x["ms"].get("full") for x in reps]
        noisy = sum(1 for x in reps for v in x["spread"].values() if v and v > 1.5)
        out(f"full-FT step ms in run order (drift / throttling check): {', '.join(f'{v:.0f}' for v in fulls if v)}")
        out(f"runs with a noisy stage (slowest step > 1.5x median): {noisy}")
        out("")
        summary["models"][m] = {"repeats": len(reps), "setting": s, "metrics": msum, "checks": checks,
                                "verdicts": verdicts, "full_ms_in_order": fulls}

    vruns = [r for r in log["runs"] if "variant" in r]
    if vruns:
        m0 = args.models[0]
        main = summary["models"].get(m0, {}).get("metrics", {})
        out(f"## Variants ({m0}, compared with the mean of the main repeats)")
        out("")
        out("| variant | exit | full / dx_only | masked 0.05 / full | masked 0.05 / dense_linears | full / lora "
            "| wave mean | verdict |")
        out("|---|---|---:|---:|---:|---:|---:|---|")
        mm = lambda k: main.get(k, {}) or {}   # noqa: E731
        out(f"| main (mean) | | {mm('full / dx_only').get('mean', 0):.3f} | {mm('masked 0.05 / full').get('mean', 0):.3f} | "
            f"{mm('masked 0.05 / dense_linears').get('mean', 0):.3f} | "
            f"{mm('full / lora').get('mean', 0):.3f} | {100 * mm('wave mean over 1..SMs tiles').get('mean', 0):.1f}% | |")
        for r in vruns:
            x = load_run(r["out"])
            if not x:
                out(f"| {r['variant']} | {r['exit']} | n/a | n/a | n/a | n/a | n/a | n/a |")
                continue
            g = lambda k: f"{x['ratios'][k]:.3f}" if x["ratios"].get(k) else "n/a"   # noqa: E731
            wm = f"{100 * x['wave_mean']:.1f}%" if x["wave_mean"] is not None else "n/a"
            out(f"| {r['variant']} | {r['exit']} | {g('full / dx_only')} | {g('masked 0.05 / full')} | "
                f"{g('masked 0.05 / dense_linears')} | {g('full / lora')} | {wm} | {x['verdict']} |")
            summary["variants"][r["variant"]] = {"exit": r["exit"], "ratios": x["ratios"], "wave_mean": x["wave_mean"],
                                                 "verdict": x["verdict"]}
        out("")
    if failed:
        out("## Runs with a failed stage")
        out("")
        for r in failed:
            out(f"- {r['model']} {' '.join(r['extra'])} (exit {r['exit']}): `{r['out']}`")
        out("")
    return "\n".join(L), summary


if __name__ == "__main__":
    main()
