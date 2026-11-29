#!/usr/bin/env python3
"""
run_sparse_opt.py - how much of the masked-FT step does a tile-sparse optimizer recover?

  python run_sparse_opt.py                                   # Llama-3.2-1B + Qwen2.5-1.5B, 3 repeats
  python run_sparse_opt.py --models tiny --repeats 1 --steps 3   # 1-minute smoke test

Arms, each a separate profile_step.py process at the same batch / seq-len:
  dx_only          no weight gradients at all (the floor)
  dense_linears    dense FT of exactly the weights masked mode trains
  masked d         today's sparse FT: dense dW, mask hook, dense AdamW over every linear weight
  sparse_opt d     the same tiles and the same update, but AdamW state and update only for the
                   active tiles (TileAdamW) and no mask hook; the dense dW is still computed

The order of the arms rotates every repeat, so slow drift does not favour one arm.
Output: <out>/<gpu>/<timestamp>/  (repNN/<model>/step_*.json, run logs, summary.md, summary.json)
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime

from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_phase0 as rp  # noqa: E402  (slug)
from run_overnight import gpu_name, model_slug  # noqa: E402

PROFILE = os.path.join(HERE, "profile_step.py")


def arms(densities):
    out = [("dx_only", None), ("dense_linears", None)]
    for d in densities:
        out += [("masked", d), ("sparse_opt", d)]
    return out


def tag(mode, d):
    return f"{mode}_d{d}" if d is not None else mode


def stat(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"n": len(xs), "mean": statistics.mean(xs), "std": statistics.stdev(xs) if len(xs) > 1 else 0.0}


def fmt(s, nd=1, pct=False):
    if not s:
        return "n/a"
    if pct:
        return f"{100 * s['mean']:.1f}% ± {100 * s['std']:.1f}"
    return f"{s['mean']:.{nd}f} ± {s['std']:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["meta-llama/Llama-3.2-1B", "Qwen/Qwen2.5-1.5B"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--densities", type=float, nargs="+", default=[0.01, 0.05, 0.10])
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", default=os.path.join("results", "sparse_opt"))
    args = ap.parse_args()

    root = os.path.join(args.out, rp.slug(gpu_name()), datetime.now().strftime("%Y%m%d-%H%M"))
    os.makedirs(root, exist_ok=True)
    plan = []
    A = arms(args.densities)
    for r in range(1, args.repeats + 1):
        for m in args.models:
            k = (r - 1) % len(A)
            for mode, d in A[k:] + A[:k]:          # rotate the order every repeat
                plan.append((r, m, mode, d))
    print(f"{len(plan)} runs -> {root}")

    results, failed = {}, []          # (model, tag) -> {repeat: result json}
    bar = tqdm(plan, unit="run", dynamic_ncols=True, desc="sparse-opt sweep")
    for r, m, mode, d in bar:
        t = tag(mode, d)
        bar.set_postfix_str(f"rep {r} {model_slug(m)} {t}")
        out = os.path.join(root, f"rep{r:02d}", model_slug(m))
        os.makedirs(out, exist_ok=True)
        cmd = [sys.executable, PROFILE, "step", *(["--tiny"] if m == "tiny" else ["--model", m]),
               "--mode", mode, "--batch", str(args.batch), "--seq-len", str(args.seq_len),
               "--steps", str(args.steps), "--warmup", str(args.warmup), "--out", out]
        if d is not None:
            cmd += ["--density", str(d)]
        with open(os.path.join(out, f"log_{t}.txt"), "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, PYTHONUNBUFFERED="1")).returncode
        f = os.path.join(out, f"step_{t}.json")
        if rc != 0 or not os.path.exists(f):
            failed.append(f"rep {r} {m} {t} (exit {rc})")
            tqdm.write(f"FAILED  rep {r}  {m}  {t}  exit {rc}  (see {out}/log_{t}.txt)")
            continue
        with open(f) as fh:
            res = json.load(fh)
        results.setdefault((m, t), {})[r] = res
        opt = res.get("breakdown_ms_per_step", {}).get("optimizer")
        tqdm.write(f"rep {r}  {model_slug(m):<14} {t:<17} {res['step_ms_median']:7.1f} ms   "
                   f"optimizer {opt if opt is not None else 'n/a':>6} ms   peak {res['peak_mem_gib']} GiB")
    bar.close()

    text, summary = summarize(args, results, failed, root)
    with open(os.path.join(root, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(root, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n" + text)
    print(f"saved {os.path.join(root, 'summary.md')}")
    sys.exit(1 if failed else 0)


def summarize(args, results, failed, root):
    L = []
    out = L.append
    out("# Tile-sparse optimizer (sparse_opt) vs masked FT")
    out("")
    out(f"- GPU: **{gpu_name()}** | batch {args.batch} x seq {args.seq_len} | {args.steps} timed steps | "
        f"{args.repeats} repeats, arm order rotated each repeat")
    out("- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)")
    out("- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active "
        "tiles and no mask hook. The dense dW is still computed.")
    out("- mean ± std across repeats")
    out("")
    summary = {"models": {}, "failed": failed, "root": root}
    for m in args.models:
        runs = lambda t: results.get((m, t), {})                                      # noqa: E731
        get = lambda t, key: [r.get(key) for r in runs(t).values()]                  # noqa: E731
        opt_ms = lambda t: [r.get("breakdown_ms_per_step", {}).get("optimizer") for r in runs(t).values()]  # noqa: E731
        ms = lambda t: {rep: r["step_ms_median"] for rep, r in runs(t).items()}      # noqa: E731
        if not any(k[0] == m for k in results):
            continue
        out(f"## {m}")
        out("")
        out("| arm | step ms | optimizer ms | peak GiB |")
        out("|---|---:|---:|---:|")
        msum = {}
        for mode, d in arms(args.densities):
            t = tag(mode, d)
            s, o, p = stat(get(t, "step_ms_median")), stat(opt_ms(t)), stat(get(t, "peak_mem_gib"))
            msum[t] = {"step_ms": s, "optimizer_ms": o, "peak_gib": p}
            out(f"| {t} | {fmt(s)} | {fmt(o)} | {fmt(p, 2)} |")
        out("")
        out("| density | sparse_opt / masked | gap recovered | sparse_opt / dx_only | masked / dx_only | "
            "sparse_opt / dense_linears |")
        out("|---:|---:|---:|---:|---:|---:|")
        dx, dl = ms("dx_only"), ms("dense_linears")
        ratios = {}
        for d in args.densities:
            ms_m, ms_s = ms(tag("masked", d)), ms(tag("sparse_opt", d))
            common = sorted(set(ms_m) & set(ms_s) & set(dx) & set(dl))    # pair within each repeat
            pair = lambda a, b: stat([a[i] / b[i] for i in common])                      # noqa: E731
            gap = stat([(ms_m[i] - ms_s[i]) / (ms_m[i] - dx[i]) for i in common if ms_m[i] != dx[i]])
            row = {"sparse_opt / masked": pair(ms_s, ms_m), "gap recovered": gap,
                   "sparse_opt / dx_only": pair(ms_s, dx), "masked / dx_only": pair(ms_m, dx),
                   "sparse_opt / dense_linears": pair(ms_s, dl)}
            ratios[d] = row
            out(f"| {d:g} | {fmt(row['sparse_opt / masked'], 3)} | {fmt(gap, pct=True)} | "
                f"{fmt(row['sparse_opt / dx_only'], 3)} | {fmt(row['masked / dx_only'], 3)} | "
                f"{fmt(row['sparse_opt / dense_linears'], 3)} |")
        out("")
        out("gap recovered = (masked - sparse_opt) / (masked - dx_only): the share of everything a sparse "
            "backward could save that the optimizer change alone already saves. sparse_opt / dx_only is what "
            "is left for a sparse W-pass. Ratios are paired within each repeat.")
        out("")
        summary["models"][m] = {"arms": msum, "ratios": {str(k): v for k, v in ratios.items()}}
    if failed:
        out("## Failed runs")
        out("")
        out("\n".join(f"- {f}" for f in failed))
        out("")
    return "\n".join(L), summary


if __name__ == "__main__":
    main()
