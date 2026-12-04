#!/usr/bin/env python3
"""
run_sparse_opt.py - how much of the masked-FT step do a tile-sparse optimizer and a sparse dW recover?

  python run_sparse_opt.py                                   # Llama-3.2-1B + Qwen2.5-1.5B, 3 repeats
  python run_sparse_opt.py --batch 2 1                       # one batch size per model (16 GB cards)
  python run_sparse_opt.py --models tiny --repeats 1 --steps 3   # 1-minute smoke test

Arms, each a separate profile_step.py process at the same batch / seq-len:
  dx_only          no weight gradients at all (the floor)
  dense_linears    dense FT of exactly the weights masked mode trains
  masked d         today's sparse FT: dense dW, mask hook, dense AdamW over every linear weight
  sparse_opt d     the same tiles and the same update, but AdamW state and update only for the
                   active tiles (TileAdamW) and no mask hook; the dense dW is still computed
  sparse_dw d      sparse_opt without the dense dW: frozen weights, backward computes dX plus only
                   the active dW tiles (one batched cuBLAS matmul per weight, no pooling or balancing)
  sparse_dw_fused d
                   sparse_dw with the fused Triton kernel (tile_kernels.py): tiles read in place, no
                   gathered copies, split-K load balancing for weights with few tiles. One launch per
                   weight. Needs Triton.
  sparse_dw_layer d
                   sparse_dw_fused with the W pass deferred: one grouped launch per decoder layer
  sparse_dw_model d
                   the same with one grouped launch for the whole backward (more memory: every
                   linear's X and dY stay alive until the end of backward). The default sparse dW
                   arm when Triton is installed; without Triton the default is sparse_dw.
The tile arms' optimizer writes the updated tiles back with one Triton launch when Triton works
(--writeback auto, the default; --writeback loop for one indexed copy per weight).

The order of the arms rotates every repeat, so slow drift does not favour one arm.
Output: <out>/<gpu>/<timestamp>/  (repNN/<model>/step_*.json, run logs, summary.md, summary.json)
"""

import argparse
import importlib.util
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


PLAIN_ARMS = ("dx_only", "dense_linears", "full", "lora")       # no density
TRITON_ARMS = ("sparse_dw_fused", "sparse_dw_layer", "sparse_dw_model")
DW_ARMS = ("sparse_dw",) + TRITON_ARMS                          # no dense dW
TILE_ARMS = ("masked", "sparse_opt") + DW_ARMS
# paired "a / b" step-time ratios between the sparse dW arms, shown when both arms ran
DW_PAIRS = [("sparse_dw_fused", "sparse_dw"), ("sparse_dw_layer", "sparse_dw_fused"),
            ("sparse_dw_model", "sparse_dw_fused"), ("sparse_dw_model", "sparse_dw_layer")]
ALL_ARMS = list(PLAIN_ARMS + TILE_ARMS)
# The default sparse dW arm: one grouped Triton launch per backward, or the cuBLAS path without Triton.
# (find_spec only looks for the package: the parent process never touches CUDA.)
DEFAULT_DW_ARM = "sparse_dw_model" if importlib.util.find_spec("triton") is not None else "sparse_dw"
DEFAULT_ARMS = ["dx_only", "dense_linears", "masked", "sparse_opt", DEFAULT_DW_ARM]


def arms(densities, chosen=DEFAULT_ARMS):
    out = [(a, None) for a in PLAIN_ARMS if a in chosen]
    for d in densities:
        out += [(a, d) for a in TILE_ARMS if a in chosen]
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
    ap.add_argument("--arms", nargs="+", default=DEFAULT_ARMS, choices=ALL_ARMS,
                    help=f"default: {' '.join(DEFAULT_ARMS)} (sparse_dw_model needs Triton, else sparse_dw); "
                         "full, lora and the other sparse dW arms are optional")
    ap.add_argument("--block", type=int, default=128, help="tile size for masked / sparse_opt / sparse_dw")
    ap.add_argument("--batch", type=int, nargs="+", default=[2],
                    help="batch size, one value for every model or one per model (in --models order)")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--writeback", default="auto", choices=["auto", "grouped", "loop"],
                    help="tile arms' optimizer write-back (profile_step.py step --writeback)")
    ap.add_argument("--out", default=os.path.join("results", "sparse_opt"))
    args = ap.parse_args()
    if len(args.batch) not in (1, len(args.models)):
        sys.exit(f"--batch needs 1 value or {len(args.models)} (one per model), got {len(args.batch)}")
    args.batch_of = {m: args.batch[0] if len(args.batch) == 1 else args.batch[i] for i, m in enumerate(args.models)}

    root = os.path.join(args.out, rp.slug(gpu_name()), datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(root, exist_ok=True)
    plan = []
    A = arms(args.densities, args.arms)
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
               "--mode", mode, "--batch", str(args.batch_of[m]), "--seq-len", str(args.seq_len),
               "--steps", str(args.steps), "--warmup", str(args.warmup), "--block", str(args.block),
               "--writeback", args.writeback, "--out", out]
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
    out("# Tile-sparse optimizer (sparse_opt) and sparse dW (" + ", ".join(a for a in DW_ARMS if a in args.arms)
        + ") vs masked FT")
    out("")
    out(f"- GPU: **{gpu_name()}** | seq {args.seq_len} | tile {args.block} | {args.steps} timed steps | "
        f"{args.repeats} repeats, arm order rotated each repeat")
    out("- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)")
    out("- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active "
        "tiles and no mask hook. The dense dW is still computed.")
    out("- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, "
        "one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).")
    if "sparse_dw_fused" in args.arms:
        out("- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered "
            "copies), split-K load balancing for weights with few tiles, configs tuned per tile count. "
            "One launch per weight.")
    if "sparse_dw_layer" in args.arms:
        out("- `sparse_dw_layer`: the W pass deferred: dX at once, then one grouped Triton launch per decoder "
            "layer for all of its weights' tiles.")
    if "sparse_dw_model" in args.arms:
        out("- `sparse_dw_model`: the whole W pass deferred to the end of backward: one grouped launch for every "
            "tile of the model (every linear's X and dY stay alive until then).")
    wbs = sorted({r["writeback"] for runs in results.values() for r in runs.values() if r.get("writeback")})
    if wbs:
        out(f"- tile optimizer write-back: {', '.join(wbs)} (grouped: one Triton launch for every weight; loop: "
            "one indexed copy per weight)")
    out("- mean ± std across repeats; matmul ms is profiled GPU kernel time")
    out("")
    summary = {"models": {}, "failed": failed, "root": root, "writeback": wbs}
    for m in args.models:
        runs = lambda t: results.get((m, t), {})                                      # noqa: E731
        get = lambda t, key: [r.get(key) for r in runs(t).values()]                  # noqa: E731
        opt_ms = lambda t: [r.get("breakdown_ms_per_step", {}).get("optimizer") for r in runs(t).values()]  # noqa: E731
        ms = lambda t: {rep: r["step_ms_median"] for rep, r in runs(t).items()}      # noqa: E731
        if not any(k[0] == m for k in results):
            continue
        mm_ms = lambda t: {rep: r.get("breakdown_ms_per_step", {}).get("matmul")   # noqa: E731
                           for rep, r in runs(t).items()}
        out(f"## {m}")
        out("")
        out(f"batch {args.batch_of[m]} x seq {args.seq_len}")
        out("")
        out("| arm | step ms | matmul ms | optimizer ms | peak GiB |")
        out("|---|---:|---:|---:|---:|")
        msum = {}
        for mode, d in arms(args.densities, args.arms):
            t = tag(mode, d)
            s, o, p = stat(get(t, "step_ms_median")), stat(opt_ms(t)), stat(get(t, "peak_mem_gib"))
            mmt = stat(list(mm_ms(t).values()))
            msum[t] = {"step_ms": s, "matmul_ms": mmt, "optimizer_ms": o, "peak_gib": p}
            out(f"| {t} | {fmt(s)} | {fmt(mmt)} | {fmt(o)} | {fmt(p, 2)} |")
        out("")
        opt_lines = ["| density | sparse_opt / masked | gap recovered | sparse_opt / dx_only | masked / dx_only | "
                     "sparse_opt / dense_linears |", "|---:|---:|---:|---:|---:|---:|"]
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
            # sparse_dw and sparse_dw_fused, paired the same way
            mx, ml = mm_ms("dx_only"), mm_ms("dense_linears")
            for v in DW_ARMS:
                ms_w = ms(tag(v, d))
                cw = sorted(set(ms_w) & set(dx))
                cm = sorted(set(ms_m) & set(ms_w) & set(dx))
                row[f"{v} / masked"] = stat([ms_w[i] / ms_m[i] for i in cm])
                row[f"{v} gap recovered"] = stat([(ms_m[i] - ms_w[i]) / (ms_m[i] - dx[i]) for i in cm
                                                  if ms_m[i] != dx[i]])
                row[f"{v} / dx_only"] = stat([ms_w[i] / dx[i] for i in cw])
                # tile dW kernel time = matmul(arm) - matmul(dx_only) (the fused kernel counts as matmul;
                # its split-K sums count as other). density x (matmul(dense_linears) - matmul(dx_only)) is
                # the same work at dense matmul efficiency.
                mw = mm_ms(tag(v, d))
                ct = [i for i in sorted(set(mw) & set(mx)) if None not in (mw[i], mx[i])]
                row["tile dW ms" if v == "sparse_dw" else f"{v} tile dW ms"] = stat([mw[i] - mx[i] for i in ct])
            ci = [i for i in sorted(set(mx) & set(ml)) if None not in (mx[i], ml[i])]
            row["ideal tile dW ms"] = stat([d * (ml[i] - mx[i]) for i in ci])
            for a_, b_ in DW_PAIRS:
                ms_a, ms_b = ms(tag(a_, d)), ms(tag(b_, d))
                row[f"{a_} / {b_}"] = stat([ms_a[i] / ms_b[i] for i in sorted(set(ms_a) & set(ms_b))])
            ratios[d] = row
            opt_lines.append(f"| {d:g} | {fmt(row['sparse_opt / masked'], 3)} | {fmt(gap, pct=True)} | "
                             f"{fmt(row['sparse_opt / dx_only'], 3)} | {fmt(row['masked / dx_only'], 3)} | "
                             f"{fmt(row['sparse_opt / dense_linears'], 3)} |")
        if "sparse_opt" in args.arms:
            L.extend(opt_lines)
            out("")
            out("gap recovered = (masked - sparse_opt) / (masked - dx_only): the share of everything a sparse "
                "backward could save that the optimizer change alone already saves. sparse_opt / dx_only is "
                "what is left for a sparse W-pass. Ratios are paired within each repeat.")
            out("")
        for v in [a for a in DW_ARMS if a in args.arms]:
            tk = "tile dW ms" if v == "sparse_dw" else f"{v} tile dW ms"
            out(f"| density | {v} / masked | gap recovered | {v} / dx_only | tile dW ms | ideal tile dW ms |")
            out("|---:|---:|---:|---:|---:|---:|")
            for d in args.densities:
                row = ratios[d]
                out(f"| {d:g} | {fmt(row[f'{v} / masked'], 3)} | {fmt(row[f'{v} gap recovered'], pct=True)} | "
                    f"{fmt(row[f'{v} / dx_only'], 3)} | {fmt(row[tk], 2)} | {fmt(row['ideal tile dW ms'], 2)} |")
            out("")
            out(f"{v} / dx_only is what is left after both changes (the tile optimizer and the tile dW"
                + (", with its gathers" if v == "sparse_dw" else "") + f"). tile dW ms = matmul({v}) - "
                "matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the "
                "same work at dense matmul efficiency.")
            out("")
        pairs = [f"{a_} / {b_}" for a_, b_ in DW_PAIRS if a_ in args.arms and b_ in args.arms]
        if pairs:
            out("| density | " + " | ".join(pairs) + " |")
            out("|---:|" + "---:|" * len(pairs))
            for d in args.densities:
                out(f"| {d:g} | " + " | ".join(fmt(ratios[d][k], 3) for k in pairs) + " |")
            out("")
            out("The sparse dW variants against each other, paired within each repeat. Below 1 is faster.")
            out("")
        if "lora" in args.arms:
            lo = ms("lora")
            shown = [a for a in ("sparse_dw_model", "sparse_dw_layer", "sparse_dw_fused", "sparse_dw", "sparse_opt",
                                 "masked") if a in args.arms]
            out("| density | " + " | ".join(f"{a} / lora" for a in shown) + " |")
            out("|---:|" + "---:|" * len(shown))
            for d in args.densities:
                vs = {}
                for a in TILE_ARMS:
                    x = ms(tag(a, d))
                    vs[a] = stat([x[i] / lo[i] for i in sorted(set(x) & set(lo))])
                    ratios[d][f"{a} / lora"] = vs[a]
                out(f"| {d:g} | " + " | ".join(fmt(vs[a], 3) for a in shown) + " |")
            out("")
            out("LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.")
            out("")
        summary["models"][m] = {"arms": msum, "ratios": {str(k): v for k, v in ratios.items()},
                                "batch": args.batch_of[m], "seq_len": args.seq_len, "block": args.block}
    if failed:
        out("## Failed runs")
        out("")
        out("\n".join(f"- {f}" for f in failed))
        out("")
    return "\n".join(L), summary


if __name__ == "__main__":
    main()
