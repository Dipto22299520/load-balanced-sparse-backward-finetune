#!/usr/bin/env python3
"""
run_phase0.py - the whole Phase 0 sweep (plan, section 5) in one command.

  python run_phase0.py --tiny                                # smoke test, a few minutes, no download
  python run_phase0.py --model meta-llama/Llama-3.2-1B       # the real sweep
  python run_phase0.py --model Qwen/Qwen2.5-1.5B             # if Llama access is a problem
  python run_phase0.py --model meta-llama/Llama-3.2-1B --nsys    # plus an Nsight Systems timeline

What it does:
  1. `profile_step.py env` checks the GPU, the software and access to the model. Stops on problems.
  2. Runs full FT first. Full FT needs the most memory, so if it runs out of memory the runner
     retries with a smaller setting (see --oom-fallback). It then uses that SAME setting for
     every other run, as the plan requires.
  3. Runs dx_only, lora, top_k and masked at each density, then the wave sweep at
     M = batch x seq_len tokens.
  4. Optionally records an Nsight Systems timeline of full FT (--nsys).
  5. `profile_step.py report` writes summary.md with the go / no-go checks.

Each run is a separate process, so GPU memory starts clean every time.
Output: <out>/<gpu>/<model>/  (step_*.json, wave_*.json, summary.md, run.log, run_config.json)
"""

import argparse
import codecs
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime

try:
    from tqdm import tqdm       # installed with transformers / huggingface_hub
except ImportError:
    tqdm = None

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILE = os.path.join(HERE, "profile_step.py")
EXIT_OOM = 3            # must match profile_step.EXIT_OOM


def slug(s):
    s = re.sub(r"^\s*(nvidia\s+)?(geforce\s+)?", "", s, flags=re.I)
    return re.sub(r"[^a-z0-9.]+", "-", s.lower()).strip("-") or "unknown"


class Runner:
    """Runs a command, streams its output to the console and to run.log.

    Output is passed through in raw chunks, not lines, so the children's tqdm bars (which redraw
    with \\r) update live. run.log gets only the final state of each redrawn line. Each note()
    starts a stage of the sweep and prints an overall progress bar; the stage ("4/10") is passed to
    the children in PHASE0_STAGE so their own bars show it too."""

    def __init__(self, total_stages):
        self.buffer, self.log, self.partial = [], None, ""
        self.total, self.done, self.t_start = total_stages, 0, time.time()
        self.cols = min(shutil.get_terminal_size(fallback=(100, 24)).columns, 120)

    def set_log(self, path):
        self.log = open(path, "a", encoding="utf-8")
        self.log.write(f"\n##### run_phase0.py started {datetime.now().isoformat(timespec='seconds')}\n")
        self.log.write("".join(self.buffer))
        self.buffer = []

    def write(self, s):
        sys.stdout.write(s)
        sys.stdout.flush()
        self.partial += s
        *lines, self.partial = self.partial.split("\n")
        for line in lines:
            # a tqdm line is many \r-separated redraws: keep the last non-blank one
            line = next((seg for seg in reversed(line.split("\r")) if seg.strip()), "") + "\n"
            if self.log:
                self.log.write(line)
                self.log.flush()
            else:
                self.buffer.append(line)

    def overall_bar(self, n):
        if tqdm is None:
            return f"Phase 0: {n}/{self.total} stages done, {time.time() - self.t_start:.0f} s elapsed"
        return tqdm.format_meter(n, self.total, time.time() - self.t_start, ncols=self.cols,
                                 prefix="Phase 0 overall", unit="stage")

    def note(self, s, new_stage=True):
        if new_stage:
            self.done += 1
        self.write(f"\n{'=' * 72}\n>>> [{self.done}/{self.total}] {s}\n{self.overall_bar(self.done - 1)}\n")

    def finish(self):
        self.write(f"\n{'=' * 72}\n{self.overall_bar(self.total)}\n")

    def __call__(self, cmd):
        shown = " ".join(f'"{c}"' if " " in c else c for c in cmd)
        self.write(f"$ {shown}\n")
        t0 = time.time()
        env = dict(os.environ, PYTHONUNBUFFERED="1", PHASE0_STAGE=f"{self.done}/{self.total}",
                   COLUMNS=str(self.cols), LINES="24")    # tqdm sizes its bar from these on a pipe
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while True:
            chunk = os.read(p.stdout.fileno(), 65536)
            if not chunk:
                break
            self.write(dec.decode(chunk))
        self.write(dec.decode(b"", final=True))
        rc = p.wait()
        if self.partial:
            self.write("\n")
        self.write(f"[exit {rc}, {time.time() - t0:.0f} s]\n")
        return rc


def settings_chain(args):
    """(batch, grad_ckpt) settings to try for full FT, in order."""
    b, ck = args.batch, args.grad_ckpt
    chain = {"batch1": [(b, ck), (1, ck), (b, True), (1, True)],
             "ckpt": [(b, ck), (b, True), (1, True)],
             "none": [(b, ck)]}[args.oom_fallback]
    seen, out = set(), []
    for c in chain:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--tiny", action="store_true", help="random tiny Llama, no download (smoke test)")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--grad-ckpt", action="store_true", help="start with gradient checkpointing on")
    ap.add_argument("--oom-fallback", default="batch1", choices=["batch1", "ckpt", "none"],
                    help="what to try when full FT runs out of memory. batch1 (default): batch 1 first, "
                         "then grad-ckpt. ckpt: grad-ckpt first. Checkpointing adds a forward recompute "
                         "to every mode, which pulls full/dx_only toward 1, so batch1 keeps the go/no-go "
                         "ratio closer to the uncheckpointed one.")
    ap.add_argument("--sdpa", default="auto", choices=["auto", "flash", "cudnn", "efficient", "math"],
                    help="attention backend for every run (auto = first that works: flash > cudnn > "
                         "efficient > math). Force one to use identical kernels on two GPUs.")
    ap.add_argument("--densities", type=float, nargs="+", default=[0.01, 0.05, 0.10])
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--skip", nargs="+", default=[], choices=["dx_only", "lora", "top_k", "masked", "wave"],
                    help="runs to leave out")
    ap.add_argument("--nsys", action="store_true", help="also record an Nsight Systems timeline of full FT")
    ap.add_argument("--out", default="results", help="root folder; results go to <out>/<gpu>/<model>/")
    ap.add_argument("--force-env", action="store_true", help="continue even if the env check finds problems")
    args = ap.parse_args()

    py = sys.executable
    todo = []
    if "dx_only" not in args.skip:
        todo.append(("dx_only", []))
    if "lora" not in args.skip:
        todo.append(("lora", ["--lora-r", str(args.lora_r)]))
    if "top_k" not in args.skip:
        todo.append(("top_k", ["--top-k", str(args.top_k)]))
    if "masked" not in args.skip:
        for d in args.densities:
            todo.append(("masked", ["--density", str(d), "--block", str(args.block)]))
    # env + full FT + the other modes + wave + nsys + report
    run = Runner(2 + len(todo) + ("wave" not in args.skip) + args.nsys + 1)
    os.makedirs(args.out, exist_ok=True)

    # 1. environment ----------------------------------------------------------------------------
    run.note("environment check")
    env_json = os.path.join(args.out, ".env_latest.json")
    rc = run([py, PROFILE, "env", "--json", env_json] +
             (["--skip-model"] if args.tiny else ["--model", args.model]))
    if rc != 0 and not args.force_env:
        sys.exit("\nThe environment check found problems (listed above). Fix them, or pass --force-env.")
    env = {}
    if os.path.exists(env_json):
        with open(env_json) as f:
            env = json.load(f)
    gpu = env.get("gpu", {}).get("name", "cpu")
    out = os.path.join(args.out, slug(gpu), "tiny" if args.tiny else slug(args.model.split("/")[-1]))
    os.makedirs(out, exist_ok=True)
    if os.path.exists(env_json):
        shutil.move(env_json, os.path.join(out, "env.json"))
    run.set_log(os.path.join(out, "run.log"))
    run.write(f"results folder: {out}\n")

    model_args = ["--tiny"] if args.tiny else ["--model", args.model]

    def step_cmd(mode, batch, ckpt, extra=(), steps=None, outdir=None):
        return [py, PROFILE, "step", *model_args, "--mode", mode, "--batch", str(batch),
                "--seq-len", str(args.seq_len), *(["--grad-ckpt"] if ckpt else []),
                "--steps", str(steps or args.steps), "--warmup", str(args.warmup), "--sdpa", args.sdpa,
                "--out", outdir or out, *extra]

    # 2. full FT first, to pick one setting for every run -----------------------------------------
    tried, chosen = [], None
    for b, ck in settings_chain(args):
        run.note(f"full FT  (batch {b}, seq {args.seq_len}, grad-ckpt {'on' if ck else 'off'})",
                 new_stage=not tried)        # an out-of-memory retry stays in the same stage
        rc = run(step_cmd("full", b, ck))
        tried.append({"batch": b, "grad_ckpt": ck, "exit": rc})
        if rc == 0:
            chosen = (b, ck)
            break
        if rc != EXIT_OOM:
            sys.exit(f"\nfull FT failed (exit {rc}) and it was not an out-of-memory error, so the runner "
                     f"stops here. See the output above or {os.path.join(out, 'run.log')}.")
        run.write("out of memory -> trying the next setting\n")
    if chosen is None:
        sys.exit("\nfull FT ran out of memory with every setting tried. Try --seq-len 512 (for every run).")
    b, ck = chosen
    with open(os.path.join(out, "run_config.json"), "w") as f:
        json.dump({"model": "tiny" if args.tiny else args.model, "gpu": gpu, "batch": b,
                   "seq_len": args.seq_len, "grad_ckpt": ck, "tokens": b * args.seq_len, "sdpa": args.sdpa,
                   "densities": args.densities, "top_k": args.top_k, "lora_r": args.lora_r,
                   "block": args.block, "steps": args.steps, "warmup": args.warmup,
                   "full_ft_attempts": tried, "started": datetime.now().isoformat(timespec="seconds")},
                  f, indent=2)
    run.write(f"\nsetting for every run: batch {b}, seq {args.seq_len}, grad-ckpt {'on' if ck else 'off'}\n")

    # 3. the other modes, then the wave sweep ------------------------------------------------------
    failed = []
    for mode, extra in todo:
        run.note(f"{mode} {' '.join(extra)}".strip())
        rc = run(step_cmd(mode, b, ck, extra))
        if rc != 0:
            failed.append(f"{mode} {' '.join(extra)}".strip() + f" (exit {rc}"
                          + (", out of memory" if rc == EXIT_OOM else "") + ")")

    if "wave" not in args.skip:
        run.note(f"wave sweep (M = {b * args.seq_len} tokens)")
        rc = run([py, PROFILE, "wave", "--tokens", str(b * args.seq_len), "--block", str(args.block),
                  "--out", out])
        if rc != 0:
            failed.append(f"wave (exit {rc})")

    # 4. Nsight Systems ---------------------------------------------------------------------------
    if args.nsys:
        run.note("Nsight Systems timeline of full FT")
        nsys = shutil.which("nsys")
        if not nsys:
            run.write("nsys is not on PATH, so this is skipped. Install Nsight Systems (it comes with the "
                      "CUDA toolkit) or add it to PATH.\n")
            failed.append("nsys (not found)")
        else:
            rc = run([nsys, "profile", "-o", os.path.join(out, "full_ft"), "--force-overwrite", "true",
                      "--trace", "cuda,nvtx"] + step_cmd("full", b, ck, ["--nvtx"], steps=5,
                                                         outdir=os.path.join(out, "nsys")))
            if rc != 0:
                failed.append(f"nsys (exit {rc})")
            else:
                run.write(f"open {os.path.join(out, 'full_ft.nsys-rep')} in the Nsight Systems GUI\n")

    # 5. report -----------------------------------------------------------------------------------
    run.note("report")
    run([py, PROFILE, "report", "--dir", out])

    run.finish()
    run.write(f"setting: batch {b}, seq {args.seq_len}, grad-ckpt {'on' if ck else 'off'}\n")
    run.write(f"results: {out}\n")
    if failed:
        run.write("runs that failed (re-run them by hand with the SAME setting):\n")
        for f_ in failed:
            run.write(f"   - {f_}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
