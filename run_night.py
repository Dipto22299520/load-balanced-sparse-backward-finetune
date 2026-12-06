#!/usr/bin/env python3
"""
run_night.py - an unattended night of measurements (default: no new job starts after 7 h).

  python run_night.py                 # the full plan on the real models
  python run_night.py --hours 9       # a longer budget (more core rounds at the end)
  python run_night.py --dry-run       # print the plan and the estimated times, run nothing
  python run_night.py --smoke         # 2-minute check of the driver on the tiny model
  python run_night.py --plan fused --hours 3     # the fused tile kernel study (~2.2 h + core rounds)
  python run_night.py --plan grouped --hours 3   # the deferred W pass, grouped launches (~1.7 h + core rounds)
  python run_night.py --plan wpass --hours 6     # sparse_dw_model as the default path, host CPU cost (~2.3 h + core)
  python run_night.py --plan pinned --hours 6    # the CPU-sensitive comparisons on the performance cores (~1.2 h + core)

Jobs run one after another in priority order, each as its own process. A job that fails is logged
and the night goes on. After the main plan, "core" rounds (a tilebench and the paired 5% comparison
on Llama-3.2-1B) repeat until the time budget is used up, which gives a drift / noise series.
While it runs, Windows is kept awake. nvidia-smi logs clocks, temperature, power and utilization
every 5 s (gpu_log.csv) and the compute processes on the GPU every 60 s (gpu_apps.csv), and on
Windows typeperf logs the CPU's load and clock (cpu_log.csv) every 10 s, with the power plan noted at
the start, to explain noisy runs. The summary shows both per job.

On a hybrid CPU (Windows, Intel 12th gen and later) every job is pinned to the performance cores
(--pin auto, the default; jobs inherit the driver's affinity). The 6 h wpass run on an i7-14700K showed
why: Windows moved the jobs onto the efficiency cores for much of the night, CPU-bound steps (Qwen-1.5B
at batch 1) slowed down by ~25%, and the GPU, starved, lowered its clocks. Jobs marked unpinned run on
every core, as controls. Ctrl+C stops it cleanly: everything finished so far is kept and summarized.

Output: results/night/<gpu>/<timestamp>/
  night_summary.md   read this first: every job's exit code and summary, the core series, GPU log
  night.log          the full console output
  night_runs.json    job list with exit codes and times
  <job>/             each job's own results
"""

import argparse
import csv
import glob
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_phase0 as rp  # noqa: E402  (slug, Runner)
from run_overnight import gpu_name, keep_awake, performance_cores, set_affinity  # noqa: E402

PY = sys.executable
PROFILE = os.path.join(HERE, "profile_step.py")
SPARSE = os.path.join(HERE, "run_sparse_opt.py")
OVERNIGHT = os.path.join(HERE, "run_overnight.py")
SELFTEST = os.path.join(HERE, "selftest.py")

LLAMA, QWEN, QWEN3B = "meta-llama/Llama-3.2-1B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B"
WIDE = ["0.005", "0.01", "0.02", "0.05", "0.1", "0.2"]
PAIR_ARMS = ["dx_only", "dense_linears", "lora", "masked", "sparse_opt", "sparse_dw"]
FUSED_ARMS = ["dx_only", "dense_linears", "lora", "masked", "sparse_dw", "sparse_dw_fused"]
NO_MASK_ARMS = ["dx_only", "lora", "sparse_dw", "sparse_dw_fused"]      # fits where the dense dW does not
GROUPED_ARMS = ["dx_only", "dense_linears", "lora", "sparse_dw_fused", "sparse_dw_layer", "sparse_dw_model"]
# The grouped plan left sparse_dw_model out of Qwen-1.5B batch 2 and Qwen-3B, expecting it not to fit (it
# keeps every linear's X and dY until the end of backward). Its measured peak equals sparse_dw_fused's, so the
# wpass plan runs it there.
GROUPED_NO_MODEL = ["dx_only", "lora", "sparse_dw_fused", "sparse_dw_layer"]
# The wpass plan: sparse_dw_model (one launch per backward) as the default sparse dW path.
WPASS_ARMS = ["dx_only", "dense_linears", "lora", "sparse_dw_fused", "sparse_dw_model"]
WPASS_SMALL = ["dx_only", "lora", "sparse_dw_fused", "sparse_dw_model"]
# Runs that fit just under the free VRAM on a 16 GB Windows card (README, "Out of memory").
SPILL_OK = {"LBSB_SPILL_MARGIN": "1.0"}


class Job:
    def __init__(self, name, args, minutes, kind, env=None, core=False, what="", pin=True):
        self.name, self.args, self.minutes, self.kind = name, args, minutes, kind
        self.env, self.core, self.what = env or {}, core, what
        self.pin = pin                        # False: run on every core even when the night is pinned


def tilebench(name, model, tokens, block=128, densities=WIDE, minutes=2, core=False):
    src = ["--tiny"] if model == "tiny" else ["--model", model]
    return Job(name, [PY, PROFILE, "tilebench", *src, "--tokens", str(tokens), "--block", str(block),
                      "--densities", *densities], minutes, "tilebench", core=core,
               what=f"tilebench {model.split('/')[-1]} M={tokens} B={block}")


def launchcost(name, core=False, what="launch cost: CPU time per call of a step's small operations", pin=True):
    return Job(name, [PY, PROFILE, "launchcost"], 1, "launchcost", core=core, what=what, pin=pin)


def sparse(name, model, batch, repeats, minutes, extra=(), env=None, core=False, what="", pin=True):
    return Job(name, [PY, SPARSE, "--models", model, "--batch", str(batch), "--repeats", str(repeats), *extra],
               minutes, "sparse", env=env, core=core, what=what, pin=pin)


def plan(smoke, which="night"):
    """(main jobs in priority order, core(i) -> the jobs of core round i)."""
    if which == "fused":
        return plan_fused(smoke)
    if which == "grouped":
        return plan_grouped(smoke)
    if which == "wpass":
        return plan_wpass(smoke)
    if which == "pinned":
        return plan_pinned(smoke)
    if smoke:
        main = [Job("selftest", [PY, SELFTEST], 1, "selftest", what="self-test"),
                tilebench("tilebench_tiny", "tiny", 128, 64, ["0.1", "0.25"], minutes=1),
                sparse("sparse_tiny", "tiny", 2, 1, 1, ["--steps", "2", "--warmup", "1", "--densities", "0.25",
                                                      "--arms", "dx_only", "lora", "masked", "sparse_dw"],
                       what="sparse study, tiny")]

        def core(i):
            return [tilebench(f"core{i:02d}_tilebench", "tiny", 128, 64, ["0.25"], minutes=1, core=True),
                    sparse(f"core{i:02d}_pair", "tiny", 2, 1, 1, ["--steps", "2", "--warmup", "1", "--densities",
                                                                  "0.05", "--arms", *PAIR_ARMS], core=True,
                           what="paired 5% comparison, tiny")]
        return main, core

    def tb_round(tag):
        return [tilebench(f"{tag}_llama_M2048_B128", LLAMA, 2048),
                tilebench(f"{tag}_llama_M2048_B64", LLAMA, 2048, 64),
                tilebench(f"{tag}_llama_M1024_B128", LLAMA, 1024),
                tilebench(f"{tag}_llama_M4096_B128", LLAMA, 4096),
                tilebench(f"{tag}_qwen_M1024_B128", QWEN, 1024),
                tilebench(f"{tag}_qwen_M1024_B64", QWEN, 1024, 64)]

    main = [
        Job("selftest", [PY, SELFTEST], 1, "selftest", what="self-test"),
        *tb_round("tb1"),
        sparse("llama_wide", LLAMA, 2, 10, 70,
               ["--densities", *WIDE, "--arms", "dx_only", "dense_linears", "full", *PAIR_ARMS[2:]],
               what="Llama, 6 densities 0.5-20%, with full FT and LoRA, 10 repeats"),
        sparse("qwen_clean", QWEN, 1, 10, 45, ["--arms", *PAIR_ARMS], env=SPILL_OK,
               what="Qwen-1.5B batch 1, clean rerun with LoRA, 10 repeats"),
        Job("phase0_llama", [PY, OVERNIGHT, "--models", LLAMA, "--repeats", "6", "--variants", "ckpt", "block64",
                             "--skip-selftest"], 25, "overnight",
            what="Phase 0 Llama, 6 more repeats (check 3 was 49.1%) + ckpt and block64 variants"),
        Job("phase0_qwen", [PY, OVERNIGHT, "--models", QWEN, "--repeats", "4", "--variants", "none",
                            "--skip-selftest"], 22, "overnight", env=SPILL_OK,
            what="Phase 0 Qwen-1.5B, rerun with the spill margin off"),
        sparse("llama_block64", LLAMA, 2, 6, 20, ["--block", "64"], what="Llama, 64x64 tiles"),
        sparse("llama_b4_seq512", LLAMA, 4, 6, 12, ["--seq-len", "512", "--densities", "0.05", "--arms", *PAIR_ARMS],
               what="Llama, batch 4 x seq 512 (same tokens, shorter sequences)"),
        sparse("llama_b1_seq2048", LLAMA, 1, 6, 12, ["--seq-len", "2048", "--densities", "0.05", "--arms", *PAIR_ARMS],
               what="Llama, batch 1 x seq 2048 (same tokens, longer sequences)"),
        sparse("qwen3b", QWEN3B, 1, 5, 35, ["--arms", "dx_only", "lora", "sparse_opt", "sparse_dw"], env=SPILL_OK,
               what="Qwen-3B (6 GB download): does sparse_dw fit where the dense dW does not?"),
        *tb_round("tb2"),
    ]

    def core(i):
        return [tilebench(f"core{i:02d}_tilebench_llama", LLAMA, 2048, densities=["0.01", "0.05", "0.1"],
                          minutes=1, core=True),
                sparse(f"core{i:02d}_pair_llama", LLAMA, 2, 2, 5, ["--densities", "0.05", "--arms", *PAIR_ARMS],
                       core=True, what="Llama 5% paired comparison (drift check)")]
    return main, core


def plan_fused(smoke):
    """The fused tile kernel (sparse_dw_fused, tile_kernels.py) against the cuBLAS path and LoRA."""
    if smoke:
        main = [Job("selftest", [PY, SELFTEST], 2, "selftest", what="self-test"),
                tilebench("tilebench_tiny", "tiny", 128, 64, ["0.1", "0.25"], minutes=1),
                sparse("fused_tiny", "tiny", 2, 1, 1, ["--steps", "2", "--warmup", "1", "--densities", "0.25",
                                                     "--arms", *FUSED_ARMS], what="fused study, tiny")]

        def core(i):
            return [sparse(f"core{i:02d}_pair", "tiny", 2, 1, 1, ["--steps", "2", "--warmup", "1", "--densities",
                                                                  "0.05", "--arms", *FUSED_ARMS], core=True,
                           what="paired 5% comparison, tiny")]
        return main, core

    def tb_round(tag):
        return [tilebench(f"{tag}_llama_M2048_B128", LLAMA, 2048, minutes=3),
                tilebench(f"{tag}_llama_M2048_B64", LLAMA, 2048, 64, minutes=3),
                tilebench(f"{tag}_qwen_M1024_B128", QWEN, 1024, minutes=3)]

    dens3 = ["--densities", "0.01", "0.05", "0.1"]
    main = [
        Job("selftest", [PY, SELFTEST], 4, "selftest", what="self-test (first Triton compiles)"),
        *tb_round("tb1"),
        tilebench("tb1_llama_M1024_B128", LLAMA, 1024, minutes=2),
        tilebench("tb1_llama_M4096_B128", LLAMA, 4096, minutes=3),
        sparse("fused_llama", LLAMA, 2, 5, 45, ["--densities", *WIDE, "--arms", *FUSED_ARMS],
               what="Llama, 6 densities 0.5-20%: fused vs cuBLAS sparse_dw vs LoRA, 5 repeats"),
        sparse("fused_qwen_b2", QWEN, 2, 4, 15, [*dens3, "--arms", *NO_MASK_ARMS], env=SPILL_OK,
               what="Qwen-1.5B batch 2 (GPU-bound, unlike batch 1), 4 repeats"),
        sparse("fused_qwen_b1", QWEN, 1, 3, 8, [*dens3, "--arms", *NO_MASK_ARMS], env=SPILL_OK,
               what="Qwen-1.5B batch 1 (CPU-bound: fewer launches with the fused kernel?), 3 repeats"),
        sparse("fused_qwen3b", QWEN3B, 1, 4, 22, [*dens3, "--arms", *NO_MASK_ARMS], env=SPILL_OK,
               what="Qwen-3B batch 1, 4 repeats"),
        sparse("fused_llama_block64", LLAMA, 2, 3, 11, [*dens3, "--block", "64", "--arms", "dx_only",
                                                        "dense_linears", "masked", "sparse_dw", "sparse_dw_fused"],
               what="Llama, 64x64 tiles: does reading in place rescue small tiles?"),
        *tb_round("tb2"),
    ]

    def core(i):
        return [tilebench(f"core{i:02d}_tilebench_llama", LLAMA, 2048, densities=["0.01", "0.05", "0.1"],
                          minutes=2, core=True),
                sparse(f"core{i:02d}_pair_llama", LLAMA, 2, 2, 5, ["--densities", "0.05", "--arms", *FUSED_ARMS],
                       core=True, what="Llama 5% paired comparison (drift check)")]
    return main, core


def plan_grouped(smoke):
    """The deferred W pass: one grouped Triton launch per decoder layer (sparse_dw_layer) or per backward
    (sparse_dw_model), against one launch per weight (sparse_dw_fused) and LoRA."""
    if smoke:
        main = [Job("selftest", [PY, SELFTEST], 2, "selftest", what="self-test"),
                tilebench("tilebench_tiny", "tiny", 128, 64, ["0.1", "0.25"], minutes=1),
                sparse("grouped_tiny", "tiny", 2, 1, 1, ["--steps", "2", "--warmup", "1", "--densities", "0.25",
                                                       "--arms", *GROUPED_ARMS], what="grouped study, tiny")]

        def core(i):
            return [sparse(f"core{i:02d}_pair", "tiny", 2, 1, 1, ["--steps", "2", "--warmup", "1", "--densities",
                                                                  "0.05", "--arms", *GROUPED_ARMS], core=True,
                           what="paired 5% comparison, tiny")]
        return main, core

    def tb_round(tag):
        return [tilebench(f"{tag}_llama_M2048_B128", LLAMA, 2048, minutes=3),
                tilebench(f"{tag}_llama_M2048_B64", LLAMA, 2048, 64, minutes=3),
                tilebench(f"{tag}_qwen_M1024_B128", QWEN, 1024, minutes=3)]

    dens3 = ["--densities", "0.01", "0.05", "0.1"]
    main = [
        Job("selftest", [PY, SELFTEST], 4, "selftest", what="self-test (first grouped-kernel compiles)"),
        *tb_round("tb1"),
        tilebench("tb1_llama_M1024_B128", LLAMA, 1024, minutes=2),
        tilebench("tb1_llama_M4096_B128", LLAMA, 4096, minutes=3),
        sparse("grouped_llama", LLAMA, 2, 5, 30, ["--densities", *WIDE, "--arms", *GROUPED_ARMS],
               what="Llama, 6 densities 0.5-20%: per-weight vs per-layer vs per-backward launches vs LoRA, 5 repeats"),
        sparse("grouped_qwen_b1", QWEN, 1, 3, 12, [*dens3, "--arms", "dx_only", "lora", "sparse_dw_fused", "sparse_dw_layer",
                                                    "sparse_dw_model"],
               env=SPILL_OK, what="Qwen-1.5B batch 1 (CPU-bound: fewer launches should help most), 3 repeats"),
        sparse("grouped_qwen_b2", QWEN, 2, 4, 14, [*dens3, "--arms", *GROUPED_NO_MODEL], env=SPILL_OK,
               what="Qwen-1.5B batch 2, 4 repeats (no sparse_dw_model: does not fit)"),
        sparse("grouped_qwen3b", QWEN3B, 1, 4, 20, [*dens3, "--arms", *GROUPED_NO_MODEL], env=SPILL_OK,
               what="Qwen-3B batch 1, 4 repeats (no sparse_dw_model: does not fit)"),
        sparse("grouped_llama_block64", LLAMA, 2, 3, 9, [*dens3, "--block", "64", "--arms", "dx_only", "dense_linears",
                                                         "sparse_dw_fused", "sparse_dw_layer", "sparse_dw_model"],
               what="Llama, 64x64 tiles (4x the tiles: more per-tile work to group)"),
        *tb_round("tb2"),
    ]

    def core(i):
        return [tilebench(f"core{i:02d}_tilebench_llama", LLAMA, 2048, densities=["0.01", "0.05", "0.1"],
                          minutes=2, core=True),
                sparse(f"core{i:02d}_pair_llama", LLAMA, 2, 2, 5, ["--densities", "0.05", "--arms", *GROUPED_ARMS],
                       core=True, what="Llama 5% paired comparison (drift check)")]
    return main, core


def plan_wpass(smoke):
    """sparse_dw_model as the default sparse dW path, after cutting its CPU cost (TileGroup's training
    path, the grouped optimizer write-back). The CPU-bound runs come first (Qwen-1.5B at batch 1), then
    sparse_dw_model where the grouped run left it out (Qwen-1.5B at batch 2, Qwen-3B), then Llama. The
    launch-cost job times the host itself at the start, middle and end, and in every core round."""
    if smoke:
        main = [Job("selftest", [PY, SELFTEST], 2, "selftest", what="self-test"),
                launchcost("launchcost_start", what="launch cost at the start"),
                tilebench("tilebench_tiny", "tiny", 128, 64, ["0.1", "0.25"], minutes=1),
                sparse("wpass_tiny", "tiny", 2, 1, 1, ["--steps", "2", "--warmup", "1", "--densities", "0.25",
                                                     "--arms", *WPASS_ARMS], what="wpass study, tiny"),
                sparse("wpass_tiny_loop", "tiny", 2, 1, 1, ["--steps", "2", "--warmup", "1", "--densities", "0.25",
                                                          "--writeback", "loop", "--arms", "dx_only", "sparse_dw_model"],
                       what="the same with the per-weight write-back")]

        def core(i):
            return [launchcost(f"core{i:02d}_launchcost", core=True),
                    sparse(f"core{i:02d}_pair", "tiny", 2, 1, 1, ["--steps", "2", "--warmup", "1", "--densities",
                                                                  "0.05", "--arms", *WPASS_ARMS], core=True,
                           what="paired 5% comparison, tiny")]
        return main, core

    # Sized for a 6 h budget: ~2.3 h of main jobs, then ~10 min core rounds.
    dens3 = ["--densities", "0.01", "0.05", "0.1"]
    main = [
        Job("selftest", [PY, SELFTEST], 4, "selftest", what="self-test (incl. the write-back kernel)"),
        launchcost("launchcost_start", what="launch cost at the start (host speed before the long jobs)"),
        tilebench("tb1_llama_M2048_B128", LLAMA, 2048, minutes=3),
        tilebench("tb1_qwen_M1024_B128", QWEN, 1024, minutes=3),
        sparse("wpass_qwen_b1", QWEN, 1, 6, 25, [*dens3, "--arms", "dx_only", "lora", "sparse_dw_fused",
                                                  "sparse_dw_layer", "sparse_dw_model"], env=SPILL_OK,
               what="Qwen-1.5B batch 1 (CPU-bound: what the CPU-cost cuts are for), 6 repeats"),
        sparse("wpass_qwen_b2", QWEN, 2, 4, 14, [*dens3, "--arms", *WPASS_SMALL], env=SPILL_OK,
               what="Qwen-1.5B batch 2 with sparse_dw_model (left out of the grouped run), 4 repeats"),
        sparse("wpass_qwen3b", QWEN3B, 1, 4, 17, [*dens3, "--arms", *WPASS_SMALL], env=SPILL_OK,
               what="Qwen-3B batch 1 with sparse_dw_model (left out of the grouped run), 4 repeats"),
        launchcost("launchcost_mid", what="launch cost halfway"),
        sparse("wpass_llama", LLAMA, 2, 5, 24, ["--densities", *WIDE, "--arms", *WPASS_ARMS],
               what="Llama, 6 densities 0.5-20%, 5 repeats"),
        sparse("wpass_llama_loop", LLAMA, 2, 5, 7, ["--densities", "0.01", "0.05", "0.2", "--writeback", "loop",
                                                     "--arms", "dx_only", "sparse_dw_model"],
               what="Llama with the per-weight write-back (--writeback loop): compare sparse_dw_model / dx_only "
                    "with wpass_llama"),
        sparse("wpass_qwen_b1_loop", QWEN, 1, 5, 6, ["--densities", "0.05", "0.1", "--writeback", "loop", "--arms",
                                                      "dx_only", "sparse_dw_model"], env=SPILL_OK,
               what="Qwen-1.5B batch 1 with the per-weight write-back: compare with wpass_qwen_b1"),
        sparse("wpass_llama_b1", LLAMA, 1, 4, 11, [*dens3, "--arms", "dx_only", "lora", "sparse_dw_fused",
                                                    "sparse_dw_layer", "sparse_dw_model"],
               what="Llama batch 1 (shorter GPU work per step: closer to CPU-bound), 4 repeats"),
        sparse("wpass_llama_chain", LLAMA, 2, 3, 9, ["--densities", "0.05", "0.2", "--arms", "dx_only", "masked",
                                                      "sparse_opt", "sparse_dw", "sparse_dw_model"],
               what="Llama: masked -> sparse_opt -> sparse_dw -> sparse_dw_model with the grouped write-back"),
        sparse("wpass_llama_block64", LLAMA, 2, 3, 7, [*dens3, "--block", "64", "--arms", "dx_only", "sparse_dw_fused",
                                                        "sparse_dw_model"],
               what="Llama, 64x64 tiles (4x the tiles per launch and per write-back)"),
        tilebench("tb2_llama_M2048_B128", LLAMA, 2048, minutes=3),
        launchcost("launchcost_end", what="launch cost after the main plan"),
    ]

    def core(i):
        return [launchcost(f"core{i:02d}_launchcost", core=True),
                tilebench(f"core{i:02d}_tilebench_llama", LLAMA, 2048, densities=["0.01", "0.05", "0.1"],
                          minutes=2, core=True),
                sparse(f"core{i:02d}_pair_llama", LLAMA, 2, 2, 3, ["--densities", "0.05", "--arms", "dx_only", "lora",
                                                                    "sparse_dw_fused", "sparse_dw_model"],
                       core=True, what="Llama 5% paired comparison (GPU-bound drift check)"),
                sparse(f"core{i:02d}_pair_qwen_b1", QWEN, 1, 2, 3, ["--densities", "0.05", "--arms", "dx_only",
                                                                     "sparse_dw_fused", "sparse_dw_model"],
                       env=SPILL_OK, core=True, what="Qwen-1.5B batch 1 5% paired comparison (CPU-bound drift check)")]
    return main, core


def plan_pinned(smoke):
    """The CPU-sensitive comparisons of the wpass run again, pinned to the performance cores, with
    unpinned controls. The 6 h wpass run (i7-14700K) found Windows moving the jobs onto the efficiency
    cores: Qwen-1.5B batch 1 went from 102.5 to ~126 ms per step for dx_only, the GPU dropping to ~2000
    MHz for lack of work, which made the writeback A/B and the batch-1 jobs unreadable. Every core
    round runs launchcost and a Qwen batch-1 pair both pinned and unpinned (alternating which goes
    first), plus a Llama pair, so the summary compares the two over the whole night."""
    q_pair = ["--densities", "0.05", "--arms", "dx_only", "lora", "sparse_dw_fused", "sparse_dw_model"]
    if smoke:
        tiny = ["--steps", "2", "--warmup", "1", "--densities", "0.25", "--arms", "dx_only", "sparse_dw_fused",
                "sparse_dw_model"]
        main = [Job("selftest", [PY, SELFTEST], 2, "selftest", what="self-test"),
                launchcost("launchcost_start", what="launch cost, pinned"),
                launchcost("launchcost_start_unpinned", what="launch cost, unpinned", pin=False),
                sparse("pin_tiny", "tiny", 2, 1, 1, tiny, what="tiny, pinned"),
                sparse("unpinned_tiny", "tiny", 2, 1, 1, tiny, what="tiny, unpinned", pin=False)]

        def core(i):
            return [launchcost(f"core{i:02d}_launchcost", core=True),
                    launchcost(f"core{i:02d}_launchcost_unpinned", core=True, pin=False),
                    sparse(f"core{i:02d}_pair", "tiny", 2, 1, 1, tiny, core=True, what="tiny pair, pinned"),
                    sparse(f"core{i:02d}_pair_unpinned", "tiny", 2, 1, 1, tiny, core=True, pin=False,
                           what="tiny pair, unpinned")]
        return main, core

    dens3 = ["--densities", "0.01", "0.05", "0.1"]
    main = [
        Job("selftest", [PY, SELFTEST], 1, "selftest", what="self-test"),
        launchcost("launchcost_start", what="launch cost, pinned to the performance cores"),
        launchcost("launchcost_start_unpinned", what="launch cost, unpinned (Windows picks the cores)", pin=False),
        sparse("pin_qwen_b1", QWEN, 1, 5, 19, [*dens3, "--arms", "dx_only", "lora", "sparse_dw_fused",
                                                "sparse_dw_layer", "sparse_dw_model"], env=SPILL_OK,
               what="Qwen-1.5B batch 1 (CPU-bound), pinned, 5 repeats"),
        sparse("pin_qwen_b1_loop", QWEN, 1, 5, 6, ["--densities", "0.05", "0.1", "--writeback", "loop", "--arms",
                                                    "dx_only", "sparse_dw_model"], env=SPILL_OK,
               what="Qwen-1.5B batch 1 with the per-weight write-back, pinned: compare sparse_dw_model / dx_only "
                    "with pin_qwen_b1"),
        sparse("pin_llama_b1", LLAMA, 1, 4, 11, [*dens3, "--arms", "dx_only", "lora", "sparse_dw_fused",
                                                  "sparse_dw_layer", "sparse_dw_model"],
               what="Llama batch 1, pinned, 4 repeats (unreadable in the wpass run)"),
        sparse("pin_llama", LLAMA, 2, 5, 14, [*dens3, "--arms", "dx_only", "lora", "sparse_dw_fused", "sparse_dw_model"],
               what="Llama batch 2, pinned, 5 repeats: sparse_dw_model against sparse_dw_fused again"),
        sparse("pin_llama_loop", LLAMA, 2, 5, 7, ["--densities", "0.01", "0.05", "0.2", "--writeback", "loop", "--arms",
                                                   "dx_only", "sparse_dw_model"],
               what="Llama batch 2 with the per-weight write-back, pinned: compare with pin_llama"),
        launchcost("launchcost_mid", what="launch cost halfway, pinned"),
        sparse("unpinned_qwen_b1", QWEN, 1, 4, 9, ["--densities", "0.05", "0.1", "--arms", "dx_only", "lora",
                                                    "sparse_dw_fused", "sparse_dw_model"], env=SPILL_OK, pin=False,
               what="Qwen-1.5B batch 1 unpinned (control for pin_qwen_b1)"),
        launchcost("launchcost_end", what="launch cost after the main plan, pinned"),
        launchcost("launchcost_end_unpinned", what="launch cost after the main plan, unpinned", pin=False),
    ]

    def core(i):
        pinned = [launchcost(f"core{i:02d}_launchcost", core=True),
                  sparse(f"core{i:02d}_pair_qwen_b1", QWEN, 1, 2, 3, q_pair, env=SPILL_OK, core=True,
                         what="Qwen-1.5B batch 1 5% pair, pinned")]
        free = [launchcost(f"core{i:02d}_launchcost_unpinned", core=True, pin=False),
                sparse(f"core{i:02d}_pair_qwen_b1_unpinned", QWEN, 1, 2, 3, q_pair, env=SPILL_OK, core=True,
                       pin=False, what="Qwen-1.5B batch 1 5% pair, unpinned")]
        return (pinned + free if i % 2 else free + pinned) + [
            sparse(f"core{i:02d}_pair_llama", LLAMA, 2, 2, 2, ["--densities", "0.05", "--arms", "dx_only",
                                                                "sparse_dw_fused", "sparse_dw_model"], core=True,
                   what="Llama 5% pair, pinned (GPU-bound drift check)")]
    return main, core


# ------------------------------------------------------------------------------------------------
# GPU monitor
# ------------------------------------------------------------------------------------------------

GPU_EVERY, CPU_EVERY = 5, 10          # seconds between samples
GPU_FIELDS = ["timestamp", "clocks.sm", "clocks.mem", "temperature.gpu", "power.draw", "utilization.gpu",
              "memory.used", "clocks_event_reasons.active"]


def start_gpu_monitor(root):
    """Two background nvidia-smi loggers. Fields the driver doesn't know are dropped first."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    fields = list(GPU_FIELDS)
    for f in list(fields):
        try:
            ok = subprocess.run([exe, f"--query-gpu={f}", "--format=csv,noheader"], capture_output=True,
                                timeout=30).returncode == 0
        except Exception:
            ok = False
        if not ok:
            fields.remove(f)
    procs = []
    for name, args in (("gpu_log.csv", [f"--query-gpu={','.join(fields)}", "-l", str(GPU_EVERY)]),
                       ("gpu_apps.csv", ["--query-compute-apps=timestamp,pid,process_name,used_memory", "-l", "60"])):
        fh = open(os.path.join(root, name), "w")
        procs.append((subprocess.Popen([exe, *args, "--format=csv"], stdout=fh, stderr=subprocess.DEVNULL), fh))
    return procs


def stop_gpu_monitor(procs):
    for p, fh in procs:
        try:
            p.terminate()
            p.wait(timeout=10)
        except Exception:
            pass
        if fh is not None:
            fh.close()


# Windows performance counters: load, performance % (actual clock / base clock x 100; well below 100
# means the power plan or heat holds the CPU back) and the base clock. English counter names.
CPU_COUNTERS = [r"\Processor(_Total)\% Processor Time",
                r"\Processor Information(_Total)\% Processor Performance",
                r"\Processor Information(_Total)\Processor Frequency"]


def power_plan():
    if platform.system() != "Windows":
        return None
    try:
        out = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=10).stdout
        m = re.search(r"\(([^)]+)\)\s*$", out.strip())
        return m.group(1) if m else (out.strip() or None)
    except Exception:
        return None


def start_cpu_monitor(root):
    """typeperf (Windows) logs the CPU counters every CPU_EVERY s to cpu_log.csv. Elsewhere: nothing."""
    exe = shutil.which("typeperf") if platform.system() == "Windows" else None
    if not exe:
        return []
    try:
        p = subprocess.Popen([exe, *CPU_COUNTERS, "-si", str(CPU_EVERY), "-o", os.path.join(root, "cpu_log.csv"), "-f", "CSV",
                              "-y"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        return []
    return [(p, None)]


def read_cpu_log(root):
    """[(datetime, {counter: value})] from typeperf's CSV ("MM/DD/YYYY HH:MM:SS.mmm", blank = no value)."""
    path = os.path.join(root, "cpu_log.csv")
    if not os.path.exists(path):
        return [], []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        rows = [r for r in csv.reader(f) if r]
    if len(rows) < 2:
        return [], []
    names = [h.split("\\")[-1] for h in rows[0][1:]]
    out = []
    for r in rows[1:]:
        try:
            t = datetime.strptime(r[0], "%m/%d/%Y %H:%M:%S.%f")
        except ValueError:
            t = None
        vals = {}
        for n, v in zip(names, r[1:]):
            try:
                vals[n] = float(v)
            except ValueError:
                pass
        out.append((t, vals))
    return names, out


def cpu_section(root, log):
    L = ["## Host CPU over the night", "", f"power plan at the start: {log.get('power_plan') or 'n/a'}", ""]
    names, samples = read_cpu_log(root)
    if not samples:
        return L + ["no CPU log (typeperf, Windows only)", ""]
    L += [f"{len(samples)} samples, every {CPU_EVERY} s. % Processor Performance = actual clock / base clock x 100 "
          "(below ~100: the CPU runs below its base clock).", "",
          "| counter | min | median | max |", "|---|---:|---:|---:|"]
    for n in names:
        v = [x[n] for _, x in samples if n in x]
        if v:
            L.append(f"| {n} | {min(v):.1f} | {statistics.median(v):.1f} | {max(v):.1f} |")
    timed = [(t, x) for t, x in samples if t is not None]
    if timed and log["jobs"]:
        perf, load = "% Processor Performance", "% Processor Time"
        L += ["", "mean during each job (the CPU-bound jobs, e.g. Qwen batch 1, slow down when performance drops):",
              "", "| job | samples | load % | performance % |", "|---|---:|---:|---:|"]
        for e in log["jobs"]:
            t0 = datetime.fromisoformat(e["started"])
            t1 = t0.timestamp() + 60 * e["minutes"]
            xs = [x for t, x in timed if t0.timestamp() <= t.timestamp() <= t1]
            mean = lambda k: f"{statistics.mean([x[k] for x in xs if k in x]):.0f}" \
                if any(k in x for x in xs) else "n/a"  # noqa: E731,B023
            L.append(f"| {e['name']} | {len(xs)} | {mean(load)} | {mean(perf)} |")
    return L + [""]


def gpu_section(root, log=None):
    L = ["## GPU over the night", ""]
    path = os.path.join(root, "gpu_log.csv")
    rows = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            rows = list(csv.reader(f))
    if len(rows) < 2:
        return L + ["no nvidia-smi log", ""]
    head = [h.strip() for h in rows[0]]
    num = lambda s: float(re.sub(r"[^0-9.]", "", s)) if re.search(r"[0-9]", s) else None  # noqa: E731
    L += [f"{len(rows) - 1} samples, every {GPU_EVERY} s (30 s before the pinned plan)", "",
          "| field | min | median | max |", "|---|---:|---:|---:|"]
    for j, h in enumerate(head):
        if h == "timestamp" or "reasons" in h:
            continue
        vals = [num(r[j]) for r in rows[1:] if len(r) > j and num(r[j]) is not None]
        if vals:
            L.append(f"| {h} | {min(vals):g} | {statistics.median(vals):g} | {max(vals):g} |")
    rj = next((j for j, h in enumerate(head) if "reasons" in h), None)
    if rj is not None:
        reasons = {}
        for r in rows[1:]:
            if len(r) > rj:
                reasons[r[rj].strip()] = reasons.get(r[rj].strip(), 0) + 1
        L += ["", "clock event reasons (bitmask, count of samples): "
              + ", ".join(f"{k} x{v}" for k, v in sorted(reasons.items()))]
    L += gpu_per_job(head, rows, log)
    apps = os.path.join(root, "gpu_apps.csv")
    if os.path.exists(apps):
        names = {}
        with open(apps, newline="") as f:
            for r in list(csv.reader(f))[1:]:
                if len(r) >= 3:
                    n = os.path.basename(r[2].strip().replace("\\", "/"))
                    names[n] = names.get(n, 0) + 1
        L += ["", "compute processes seen on the GPU (samples): "
              + (", ".join(f"{k} x{v}" for k, v in sorted(names.items())) or "none")]
    return L + [""]


# ------------------------------------------------------------------------------------------------
# summary
# ------------------------------------------------------------------------------------------------

def demote(md):
    return "\n".join(("##" + ln) if ln.startswith("#") else ln for ln in md.splitlines())


def tilebench_table(jd):
    L = []
    for p in sorted(glob.glob(os.path.join(jd, "tilebench_*.json"))):
        r = json.load(open(p))
        dense = next((x["dense_ms"] for x in r["rows"] if "dense_ms" in x), None)
        L += [f"{r['gpu']} | {r['model']} | tokens {r['tokens']} | tile {r['block']} | dense dW "
              + (f"{dense:.2f} ms" if dense else "n/a"), "",
              "| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        e = lambda x, k: "n/a" if x.get(k) is None else f"{x[k]:.2f} ({100 * x['ideal_ms'] / x[k]:.0f}%)"  # noqa: E731
        m = lambda x, k: "n/a" if x.get(k) is None else f"{x[k]:.2f}"                                    # noqa: E731
        for x in r["rows"]:
            if "skipped" in x:
                L.append(f"| {x['density']:g} | {x['active_tiles']} | {x['ideal_ms']:.2f} | skipped: gathered tiles "
                         "do not fit | | | | |")
                continue
            L.append(f"| {x['density']:g} | {x['active_tiles']} | {x['ideal_ms']:.2f} | {e(x, 'per_weight_ms')} | "
                     f"{e(x, 'pooled_layer_ms')} | {e(x, 'pooled_all_ms')} | {m(x, 'gathers_ms')} | "
                     f"{m(x, 'sparse_dw_ms')} |")
        tcols = [c for c in ("fused_ms", "fused_split_ms", "layer_ms", "layer_split_ms", "all_ms", "all_split_ms")
                 if any(c in x for x in r["rows"])]
        if tcols:
            names = {"fused_ms": "fused", "fused_split_ms": "fused+split", "layer_ms": "layer",
                     "layer_split_ms": "layer+split", "all_ms": "all", "all_split_ms": "all+split"}
            L += ["", "Triton kernels (tiles read in place). fused: one launch per weight, layer: one per decoder "
                  "layer, all: one for the model, +split: split-K load balancing.", "",
                  "| density | tiles | ideal ms | " + " | ".join(names[c] for c in tcols) + " |",
                  "|---:|---:|---:|" + "---:|" * len(tcols)]
            for x in r["rows"]:
                L.append(f"| {x['density']:g} | {x['active_tiles']} | {x['ideal_ms']:.2f} | "
                         + " | ".join(e(x, c) for c in tcols) + " |")
        L.append("")
    return "\n".join(L) if L else "no tilebench result"


def gpu_per_job(head, rows, log):
    """Median SM clock and power while the GPU was busy (utilization >= 50%), per job; core rounds pooled
    by job type. idle = share of those samples whose clock event reason has the GPU-idle bit: the driver
    lowered the clock because the GPU kept running out of work (a CPU-bound step)."""
    if not log or not log.get("jobs"):
        return []
    col = lambda *names: next((j for j, h in enumerate(head) if any(h.startswith(n) for n in names)), None)  # noqa: E731
    ti, si, ui, pi, ri = (col("timestamp"), col("clocks.current.sm", "clocks.sm"), col("utilization.gpu"),
                          col("power.draw"), col("clocks_event_reasons", "clocks_throttle_reasons"))
    if None in (ti, si, ui):
        return []
    num = lambda v: float(re.sub(r"[^0-9.]", "", v)) if re.search(r"[0-9]", v) else None  # noqa: E731
    samples = []
    for r in rows[1:]:
        try:
            t = datetime.strptime(r[ti].strip(), "%Y/%m/%d %H:%M:%S.%f")
        except (ValueError, IndexError):
            continue
        u, sm = num(r[ui]), num(r[si])
        if u is None or sm is None or u < 50:
            continue
        w = num(r[pi]) if pi is not None else None
        idle = ri is not None and len(r) > ri and r[ri].strip().startswith("0x") and int(r[ri].strip(), 16) & 1
        samples.append((t.timestamp(), sm, w, bool(idle)))
    groups = {}
    for e in log["jobs"]:
        if e["kind"] not in ("sparse", "tilebench"):
            continue
        t0 = datetime.fromisoformat(e["started"]).timestamp()
        xs = [x for x in samples if t0 <= x[0] <= t0 + 60 * e["minutes"]]
        groups.setdefault(re.sub(r"^core\d+_", "core: ", e["name"]), []).extend(xs)
    L = ["", "GPU while busy (utilization >= 50%), per job (core rounds pooled). idle = samples where the "
         "driver lowered the clock because the GPU ran out of work.", "",
         "| job | samples | SM MHz | W | idle |", "|---|---:|---:|---:|---:|"]
    for name, xs in groups.items():
        if xs:
            ws = [x[2] for x in xs if x[2] is not None]
            L.append(f"| {name} | {len(xs)} | {statistics.median(x[1] for x in xs):.0f} | "
                     f"{statistics.median(ws):.0f} | {100 * sum(x[3] for x in xs) / len(xs):.0f}% |"
                     if ws else f"| {name} | {len(xs)} | {statistics.median(x[1] for x in xs):.0f} | n/a | n/a |")
    return L


def launchcost_table(jd):
    found = sorted(glob.glob(os.path.join(jd, "launchcost*.json")))
    if not found:
        return "no launchcost.json"
    d = json.load(open(found[-1]))
    c = d.get("cpu_before", {})
    L = [f"{c.get('name', '?')} | affinity {c.get('affinity', 'n/a')} | power plan {c.get('power_plan', 'n/a')} | "
         f"load {c.get('load_pct', 'n/a')}% | "
         f"performance {c.get('performance_pct', 'n/a')}% | GPU {d.get('gpu')}", "",
         "| item | us per call | us per op | what |", "|---|---:|---:|---|"]
    for x in d["items"]:
        L.append(f"| {x['name']} | {x['us']:.1f} | {x['us_per_op']:.2f} | {x['what']} |")
    return "\n".join(L)


def job_summary(e):
    jd = e["dir"]
    if e["kind"] == "selftest":
        f = os.path.join(jd, "selftest.json")
        if not os.path.exists(f):
            return "no selftest.json"
        s = json.load(open(f))
        res = s["results"]
        bad = [k for k, v in res.items() if v["status"] == "FAIL"]
        return f"{sum(v['status'] == 'PASS' for v in res.values())} passed, " \
               f"{sum(v['status'] == 'SKIP' for v in res.values())} skipped, {len(bad)} failed" + \
               (f": {', '.join(bad)}" if bad else "")
    if e["kind"] == "tilebench":
        return tilebench_table(jd)
    if e["kind"] == "launchcost":
        return launchcost_table(jd)
    name = "summary.md" if e["kind"] == "sparse" else "overnight_summary.md"
    found = sorted(glob.glob(os.path.join(jd, "*", "*", name)))
    return demote(open(found[-1], encoding="utf-8").read()) if found else f"no {name}"


def core_series(entries):
    rounds = {}
    for e in entries:
        m = re.match(r"core(\d+)_", e["name"])
        if not m:
            continue
        r = rounds.setdefault(int(m.group(1)), {"time": e["started"][11:16]})
        tag = "unpinned " if "unpinned" in e["name"] else ""
        if e["kind"] == "launchcost":
            for p in glob.glob(os.path.join(e["dir"], "launchcost*.json")):
                d = json.load(open(p))
                it = {x["name"]: x["us"] for x in d["items"]}
                for k in ("python", "cuda_op", "group_112", "scatter_112", "writeback_loop_112"):
                    if k in it:
                        r[f"{tag}{k} us"] = it[k]
                if d.get("cpu_before", {}).get("performance_pct") is not None:
                    r[f"{tag}CPU perf %"] = d["cpu_before"]["performance_pct"]
        elif e["kind"] == "tilebench":
            for p in glob.glob(os.path.join(e["dir"], "tilebench_*.json")):
                x = next((x for x in json.load(open(p))["rows"] if abs(x["density"] - 0.05) < 1e-9
                          and "skipped" not in x), None)
                if x:
                    r["per-weight eff"] = x["ideal_ms"] / x["per_weight_ms"]
                    r["pooled/all eff"] = x["ideal_ms"] / x["pooled_all_ms"]
                    for k, name in (("fused_split_ms", "fused+split eff"), ("layer_split_ms", "layer+split eff"),
                                    ("all_split_ms", "all+split eff")):
                        if x.get(k):
                            r[name] = x["ideal_ms"] / x[k]
        else:
            for p in glob.glob(os.path.join(e["dir"], "*", "*", "summary.json")):
                s = json.load(open(p))
                for mname, mod in s.get("models", {}).items():
                    # Llama (and the tiny model) keep the plain column names; other models get a prefix
                    pre = tag + ("" if "llama" in mname.lower() or mname == "tiny" else
                                 f"{mname.split('/')[-1]} b{mod.get('batch', '?')} ")
                    rat = mod.get("ratios", {}).get("0.05", {})
                    for k in ("sparse_dw / masked", "sparse_dw / dx_only", "sparse_dw / lora",
                              "sparse_dw_fused / dx_only", "sparse_dw_fused / lora", "sparse_dw_layer / lora",
                              "sparse_dw_model / lora", "sparse_dw_layer / sparse_dw_fused",
                              "sparse_dw_model / sparse_dw_fused", "sparse_dw_model / dx_only"):
                        if rat.get(k):
                            r[pre + k] = rat[k]["mean"]
                    dx = mod.get("arms", {}).get("dx_only", {}).get("step_ms")
                    if dx:
                        r[pre + "dx_only ms"] = dx["mean"]
    if not rounds:
        return []
    keys = ["dx_only ms", "sparse_dw / masked", "sparse_dw / dx_only", "sparse_dw / lora", "per-weight eff",
            "pooled/all eff", "sparse_dw_fused / dx_only", "sparse_dw_fused / lora", "fused+split eff",
            "sparse_dw_layer / lora", "sparse_dw_model / lora", "sparse_dw_layer / sparse_dw_fused",
            "sparse_dw_model / sparse_dw_fused", "layer+split eff", "all+split eff", "sparse_dw_model / dx_only",
            "python us", "cuda_op us", "group_112 us", "scatter_112 us", "writeback_loop_112 us", "CPU perf %"]
    keys = [k for k in keys if any(k in r for r in rounds.values())]
    keys += sorted({k for r in rounds.values() for k in r if k != "time" and k not in keys})
    L = ["## Core rounds (density 0.05; plain names: Llama-3.2-1B): drift and noise over the night", "",
         "| round | start | " + " | ".join(keys) + " |", "|---:|---|" + "---:|" * len(keys)]
    nd = lambda k: 1 if k.endswith(" ms") or k.endswith(" us") or k.endswith(" %") else 3  # noqa: E731
    for i, r in sorted(rounds.items()):
        L.append(f"| {i} | {r['time']} | " + " | ".join(
            f"{r[k]:.{nd(k)}f}" if k in r else "n/a" for k in keys) + " |")
    L.append("| **mean ± std** | | " + " | ".join(
        (lambda v, k: f"{statistics.mean(v):.{nd(k)}f} ± {statistics.stdev(v):.{nd(k)}f}" if len(v) > 1 else "n/a")(
            [r[k] for r in rounds.values() if k in r], k) for k in keys) + " |")
    L += ["", "eff = ideal / measured tile dW time (tilebench). Ratios are means of each round's 2 repeats. "
          "us = launchcost's CPU time per call (lower is a faster host).", ""]
    both = [k for k in keys if "unpinned " + k in keys]
    if both:
        L += ["### Pinned to the performance cores vs unpinned (core rounds)", "",
              "| measure | pinned | unpinned | unpinned / pinned |", "|---|---:|---:|---:|"]
        for k in both:
            a = [r[k] for r in rounds.values() if k in r]
            b = [r["unpinned " + k] for r in rounds.values() if "unpinned " + k in r]
            f = lambda v: f"{statistics.mean(v):.{nd(k)}f} ± {statistics.stdev(v):.{nd(k)}f}" \
                if len(v) > 1 else f"{v[0]:.{nd(k)}f}"  # noqa: E731
            L.append(f"| {k} | {f(a)} | {f(b)} | {statistics.mean(b) / statistics.mean(a):.3f} |")
        L.append("")
    return L


def write_summary(root, log, hours, t0, stopped):
    L = ["# Night run", "",
         f"- GPU: **{log['gpu']}** | started {log['started']} | ran {(time.time() - t0) / 3600:.1f} h "
         f"of a {hours} h budget" + (f" | **{stopped}**" if stopped else ""),
         f"- jobs: {len(log['jobs'])} run, {sum(e['exit'] != 0 for e in log['jobs'])} with a non-zero exit"
         + (f"; not started: {', '.join(log['not_started'])}" if log.get("not_started") else ""),
         "- CPU pinning: " + (f"performance cores {log['pin']} (jobs marked unpinned run on every core)"
                              if log.get("pin") else "off"), "",
         "| job | what | exit | minutes |", "|---|---|---:|---:|"]
    for e in log["jobs"]:
        if not e["core"]:
            mark = "" if e.get("pinned", True) or not log.get("pin") or "unpinned" in e["what"] else " (unpinned)"
            L.append(f"| {e['name']} | {e['what']}{mark} "
                     f"| {e['exit']} | {e['minutes']} |")
    n_core = sum(e["core"] for e in log["jobs"])
    if n_core:
        L.append(f"| core rounds | {n_core} jobs | {sum(e['exit'] != 0 for e in log['jobs'] if e['core'])} failed "
                 f"| {sum(e['minutes'] for e in log['jobs'] if e['core']):.0f} |")
    L.append("")
    L += core_series(log["jobs"])
    L += gpu_section(root, log)
    L += cpu_section(root, log)
    for e in log["jobs"]:
        if e["core"]:
            continue
        L += [f"## {e['name']}", "", f"{e['what']} | exit {e['exit']} | {e['minutes']} min | `{e['dir']}`", ""]
        try:
            L += [job_summary(e), ""]
        except Exception as ex:                     # a broken result must not lose the summary
            L += [f"(could not read the result: {type(ex).__name__}: {ex})", ""]
    with open(os.path.join(root, "night_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(root, "night_runs.json"), "w") as f:
        json.dump(log, f, indent=2)


# ------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=None, help="no new job starts after this long (default 7)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and estimated times only")
    ap.add_argument("--smoke", action="store_true", help="tiny model, a couple of minutes: checks the driver")
    ap.add_argument("--no-core", action="store_true", help="stop after the main plan")
    ap.add_argument("--plan", default="night", choices=["night", "fused", "grouped", "wpass", "pinned"],
                    help="night: the full study (default). fused: the fused tile kernel. grouped: the deferred "
                         "W pass with grouped launches. wpass: sparse_dw_model as the default path, and the "
                         "host's CPU cost. pinned: the CPU-sensitive comparisons on the performance cores, with "
                         "unpinned controls. All but night need Triton")
    ap.add_argument("--pin", default="auto", choices=["auto", "off"],
                    help="auto: on a hybrid CPU (Windows), pin every job to the performance cores (default)")
    ap.add_argument("--out", default=os.path.join("results", "night"))
    args = ap.parse_args()
    hours = args.hours if args.hours is not None else (0.02 if args.smoke else 7.0)
    main_jobs, core = plan(args.smoke, args.plan)
    if args.plan in ("fused", "grouped", "wpass", "pinned") and not args.dry_run:
        import tile_kernels
        ok, why = tile_kernels.available(group=args.plan != "fused")
        if not ok:
            sys.exit(f"--plan {args.plan} needs the Triton kernels: {why}")

    if args.dry_run:
        t = 0
        print(f"main plan (estimates from the 4080 Super; no new job starts after {hours} h):")
        for j in main_jobs:
            t += j.minutes
            print(f"  {t / 60:5.1f} h  {j.name:<24} ~{j.minutes:>3} min  {j.what}")
        per = sum(j.minutes for j in core(1))
        left = max(0.0, hours * 60 - t)
        print(f"then core rounds of ~{per} min until the budget: about {int(left // per)} rounds")
        return

    gname = gpu_name()
    root = os.path.join(args.out, rp.slug(gname), datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(root, exist_ok=True)
    run = rp.Runner()
    run.set_log(os.path.join(root, "night.log"))
    awake = keep_awake()
    pcores = performance_cores() if args.pin == "auto" else None
    pinned = bool(pcores) and set_affinity(pcores)
    mon = start_gpu_monitor(root)
    cmon = start_cpu_monitor(root)
    t0, deadline = time.time(), time.time() + hours * 3600
    log = {"started": datetime.now().isoformat(timespec="seconds"), "gpu": gname, "hours": hours, "jobs": [],
           "not_started": [], "plan": args.plan, "power_plan": power_plan(),
           "pin": (f"{pcores[0]}-{pcores[-1]} ({len(pcores)} logical processors)" if pinned else None)}
    run.note(f"night run on {gname} -> {root} | budget {hours} h | keep-awake {'on' if awake else 'n/a'} | "
             f"GPU monitor {'on' if mon else 'off (no nvidia-smi)'} | CPU monitor {'on' if cmon else 'off'} | "
             f"power plan {log['power_plan'] or 'n/a'} | pinned to {log['pin'] or 'nothing'}")
    if args.pin == "auto" and not pinned:
        run.note("no hybrid CPU found (or not Windows): jobs run on every core"
                 + ("; the pinned plan's unpinned controls are then the same as its pinned jobs"
                    if args.plan == "pinned" else ""))
    if log["power_plan"] and not re.search(r"high|ultimate|performance", log["power_plan"], re.I):
        run.note(f"NOTE: the power plan is '{log['power_plan']}'. CPU-bound jobs are sensitive to it; "
                 "High performance gives steadier numbers (powercfg /setactive SCHEME_MIN).")
    stopped, fails_in_a_row = None, 0

    def do(job):
        nonlocal fails_in_a_row
        jd = os.path.join(root, job.name)
        os.makedirs(jd, exist_ok=True)
        cmd = list(job.args) + (["--json", os.path.join(jd, "selftest.json")] if job.kind == "selftest"
                                else ["--out", jd])
        run.note(f"{job.name}: {job.what}  ({(time.time() - t0) / 3600:.2f} h of {hours} h)")
        saved = {k: os.environ.get(k) for k in job.env}
        os.environ.update(job.env)
        started, s = datetime.now().isoformat(timespec="seconds"), time.time()
        unpin = pinned and not job.pin
        if unpin:
            set_affinity(None)                # a control: this job (it inherits the mask) runs on every core
        try:
            rc = run(cmd)
        except KeyboardInterrupt:
            raise
        except Exception as ex:               # one broken job must not end the night
            run.write(f"\nthe driver hit {type(ex).__name__}: {ex} while running {job.name}; going on\n")
            rc = -1
        finally:
            if unpin:
                set_affinity(pcores)
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        log["jobs"].append({"name": job.name, "what": job.what, "kind": job.kind, "core": job.core, "exit": rc,
                            "minutes": round((time.time() - s) / 60, 1), "started": started, "dir": jd,
                            "env": job.env, "pinned": pinned and job.pin})
        fails_in_a_row = fails_in_a_row + 1 if rc != 0 else 0
        write_summary(root, log, hours, t0, None)

    try:
        for job in main_jobs:
            if time.time() > deadline:
                log["not_started"].append(job.name)
                continue
            do(job)
            if fails_in_a_row >= 4:
                stopped = "stopped: 4 jobs in a row failed (see night.log)"
                break
        i = 1
        while not stopped and not args.no_core and time.time() < deadline:
            for job in core(i):
                if time.time() > deadline:
                    break
                do(job)
            if fails_in_a_row >= 4:
                stopped = "stopped: 4 jobs in a row failed (see night.log)"
            i += 1
        if not stopped and time.time() > deadline:
            stopped = "time budget used up"
    except KeyboardInterrupt:
        stopped = "stopped with Ctrl+C"
    finally:
        stop_gpu_monitor(mon + cmon)
        write_summary(root, log, hours, t0, stopped)
        run.note(f"night run finished ({stopped or 'plan complete'}). Read {os.path.join(root, 'night_summary.md')}")


if __name__ == "__main__":
    main()
