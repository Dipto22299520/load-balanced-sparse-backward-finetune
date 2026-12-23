# load-balanced-sparse-backward-finetune

Phase 0 profiling for selective (sparse) fine-tuning on a single GPU. The tools measure where the
time in a fine-tuning step goes, and how weight-gradient matmul throughput depends on the number of
active tiles compared with the GPU's SM count.

New to the code? Start with [CODE_GUIDE.md](CODE_GUIDE.md): how the pieces fit together and a reading order.

| File | What it does |
|---|---|
| `run_phase0.py` | Runs the whole Phase 0 sweep in one command and writes the go / no-go report |
| `profile_step.py` | The profiler. Sub-commands: `env`, `step`, `wave`, `report` |
| `selftest.py` | Correctness checks for the profiler (tiny model, about 15 s) |
| `run_overnight.py` | Long validation: self-test, then many repeats of the sweep, plus variants |
| `run_sparse_opt.py` | Next step: how much a tile-sparse optimizer and a sparse dW recover (section 7) |
| `run_night.py` | An unattended night (7 h): every study above in priority order, then drift rounds (section 7) |
| `train.py` | Real fine-tuning runs (MetaMathQA, then GSM8K): LoRA against the sparse tiles, tile selection, quality (section 9) |
| `colab_train.ipynb` | Runs a `train.py` suite on Google Colab, results on Google Drive, resumable after a disconnect (section 9) |
| `tile_kernels.py` | The Triton tile dW kernels behind `sparse_dw_fused`, `sparse_dw_layer` and `sparse_dw_model` (section 7). Needs Triton |
| `requirements.txt` | Pinned Python packages (install PyTorch separately, see below) |

---

## 1. Setup (RTX 4080 Super, or any NVIDIA GPU)

The 4080 Super is Ada (sm_89, 80 SMs, 16 GB). Any CUDA 12.x build of PyTorch supports it. You
don't need the Blackwell (CUDA 12.8+) build that the 5070 Ti needs, but using the **same torch
version on both GPUs** keeps the numbers comparable.

**Linux**
```bash
git clone https://github.com/Dipto22299520/load-balanced-sparse-backward-finetune.git
cd load-balanced-sparse-backward-finetune
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

**Windows (PowerShell)**
```powershell
git clone https://github.com/Dipto22299520/load-balanced-sparse-backward-finetune.git
cd load-balanced-sparse-backward-finetune
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

If `nvidia-smi` shows a driver older than 570, the cu128 wheel may not see the GPU. In that case,
install an older CUDA variant of the same torch version from pytorch.org (for example cu126).

**Triton** (only for `sparse_dw_fused`, `sparse_dw_layer`, `sparse_dw_model`). On Linux it comes with the
PyTorch wheel. On Windows install
the community build that matches torch 2.10, which bundles its own compiler and CUDA headers:
```powershell
pip install -U "triton-windows<3.7"
python -c "import tile_kernels as t; print(t.available(group=True))"      # (True, 'Triton 3.6...')
```
Everything else runs without it; the Triton self-tests are then skipped. Tuned kernel configs are saved
in `~/.cache/tile_kernels/tuned.json`, so later runs reuse them (`TILE_KERNELS_CACHE=off` to always
re-tune, or `=<file>` to keep them elsewhere).

**Model access.** `meta-llama/Llama-3.2-1B` is gated. Accept the license on its Hugging Face page
with your account, create a read token, then run:
```bash
hf auth login          # older huggingface_hub: huggingface-cli login
```
If access is a problem, use `Qwen/Qwen2.5-1.5B`, which is not gated. If your home quota is small,
point the model cache elsewhere first, e.g. `export HF_HOME=/scratch/$USER/hf`.

## 2. Check the machine (1 minute)

```bash
python profile_step.py env --model meta-llama/Llama-3.2-1B
```
This prints the GPU, SM count, driver, versions, other processes on the GPU, whether the model is
reachable, and which attention backend will be used. Fix anything marked `PROBLEM` before going on.

Then run a smoke test with a tiny random model, no download, a few minutes:
```bash
python run_phase0.py --tiny
```

## 3. Run Phase 0

```bash
python run_phase0.py --model meta-llama/Llama-3.2-1B
```
This runs full FT, `dense_linears` (see below), dx_only, LoRA r=16, top-4 layers, masked at 1 / 5 / 10%,
and the wave sweep, then writes the report. Each run is a separate process, so GPU memory starts clean every time.

Output goes to `results/<gpu>/<model>/`, e.g. `results/rtx-4080-super/llama-3.2-1b/`:

| File | Contents |
|---|---|
| `summary.md` | Step-time table, ratios, wave table, tile census, **go / no-go verdict** |
| `step_*.json`, `wave_*.json` | Raw results, one file per run |
| `run_config.json` | The batch / seq-len / grad-ckpt setting that every run used |
| `env.json`, `run.log` | Machine info and the full console output |

Useful options:

| Option | Meaning |
|---|---|
| `--nsys` | Also record an Nsight Systems timeline of full FT (`full_ft.nsys-rep`). Needs `nsys` on PATH. |
| `--grad-ckpt` | Start with gradient checkpointing on |
| `--oom-fallback batch1\|ckpt\|none` | What to try if full FT runs out of memory (see section 5) |
| `--sdpa auto\|flash\|cudnn\|efficient\|math` | Attention backend (see section 4) |
| `--densities 0.01 0.05 0.10`, `--top-k 4`, `--block 128` | Sweep settings |
| `--skip lora wave ...` | Leave runs out (`dense_linears`, `dx_only`, `lora`, `top_k`, `masked`, `wave`) |

To rebuild the report from existing results: `python profile_step.py report --dir results/<gpu>/<model>`.

On a shared machine, run inside `tmux` or with `nohup`, so a dropped SSH session doesn't kill the
sweep.

### Reading the verdict

These are the checks from plan section 5. The SM count is read from the GPU, so it is 80 on the 4080 Super.

| Check | Go if |
|---|---|
| 1. Ceiling | `full / dx_only >= 1.25`. Below 1.2 is **NO-GO**. |
| 2. H1, the waste is real | masked-5% step time `>= 0.9 x` full-FT step time |
| 3. H2, the imbalance is real | mean wave throughput over 1 to SM-count tiles `< 50%` of the dense matmul |

Two extra rows sit under the checks. They do **not** change the verdict:

| Row | Value | Why |
|---|---|---|
| 1b | `masked-5% / dx_only` (reference 1.25) | The ceiling measured from today's sparse FT, the step a sparse W-pass would replace |
| 2b | `masked-5% / dense_linears` (reference 0.9) | H1 with the same weights trained on both sides |

Full FT also trains the embeddings, LM head, norms and biases. Masked mode freezes them, and PyTorch
skips the dW and optimizer work of a frozen tensor for free. In Llama-3.2-1B the tied embedding / LM
head alone is 263M of 1.24B parameters, so check 2 partly measures that freezing, not the mask.
`dense_linears` trains exactly the tensors masked mode trains, densely and with the same optimizer
settings, so row 2b shows what the mask itself saves. When check 2 fails but 2b passes, the report
says so under the verdict.

For check 3 the report also shows the maximum and the value at exactly SM-count tiles. At that
point every SM gets exactly one tile, and cuBLAS can run it near dense speed (85% of dense on the
5070 Ti at M = 2048 tokens), so
a maximum would be decided by that single point. The `info:` rows estimate the throughput at the
real per-weight tile counts of each masked run.

### Self-test and overnight validation

```bash
python selftest.py          # 15 correctness checks on a tiny model, about 15 s on a GPU (+ Triton compiles)
python run_overnight.py     # self-test, then Phase 0 repeated many times on each model, then variants
```
`selftest.py` checks what the numbers depend on:
- the exact backward work of every mode, with and without grad-ckpt
- that masked gradients match the dense gradient on active tiles and are zero elsewhere
- that `dense_linears` trains exactly the tensors masked mode trains, with the same optimizer settings
- that `sparse_opt` gives masked mode's update bit for bit (on a GPU with Triton: through the grouped
  write-back)
- that `sparse_dw` computes no dense dW, and that its tile gradients match the dense masked dW
- that the Triton kernels match an fp32 reference (uneven token counts, split-K, tile sizes 32-256,
  any visiting order; grouped: weights of different shapes in one launch, strided and unaligned
  inputs, and the fast training path called while the GPU lags behind), that the grouped write-back
  changes exactly the active tiles, and that `sparse_dw_fused` gives `sparse_dw`'s tile gradients.
  Without a GPU the kernels run in Triton's CPU interpreter (fp16 / fp32; the interpreter mishandles
  bf16)
- that `sparse_dw_layer` / `sparse_dw_model` launch once per layer / per backward, give `sparse_dw`'s
  tile gradients with and without grad-ckpt, accumulate over two backward passes, and keep W in sync
- that LoRA adapters are bf16
- that the profiler doesn't double-count
- spill detection
- the report's verdicts

Run it after any change to `profile_step.py`.

`run_overnight.py` repeats the full sweep (default: Llama-3.2-1B and Qwen2.5-1.5B, 12 times each,
20 timed steps, wave sweep with 50 reps per point). Every repeat uses the setting that rep 1 picked.
It then runs three variants on the first model:
- `ckpt`: gradient checkpointing on
- `block64`: 64×64 tiles
- `math`: the slow attention path

It writes `results/overnight/<gpu>/<time>/overnight_summary.md`, with the mean, spread, minimum and
maximum of every step time and ratio, how often each check passed, and drift over the night. It stops
starting new runs after `--hours` (default 9). On Windows it keeps the PC awake while it runs. For a
quick dry run: `python run_overnight.py --models tiny --repeats 2 --steps 3 --wave-reps 5`.
`--skip lora top_k` leaves runs out of every sweep, and `--variants none` skips the variants.

## 4. Attention backend

PyTorch's attention (SDPA) silently falls back to a slow fp32 "math" path when no fused kernel fits
the model. That happens for GQA models (Llama-3.2, Qwen2.5) on PyTorch builds without FlashAttention,
such as the **Windows wheels**. On the 5070 Ti the math path was about 14 times slower per attention
layer than cuDNN. That adds the same cost to every mode and pulls `full / dx_only` toward 1, which
could produce a false NO-GO.

So the script tests the backends on the real model, uses the first one that works
(flash > cudnn > efficient > math), records it in every result file, and the report warns about
`math` or mixed backends. Linux builds normally get `flash`, and Windows builds get `cudnn`. If you
want identical kernels on two machines, force one with `--sdpa cudnn` on both.

## 5. Out of memory

Use the same batch, seq-len and grad-ckpt for every run, or the ratios are meaningless.
`run_phase0.py` handles this. It runs full FT first, because it needs the most memory. If that runs
out of memory, it retries with a smaller setting and then uses that setting for everything.

**Windows (and WSL): spills count as out of memory.** When VRAM runs out, the Windows NVIDIA driver
can quietly move GPU memory into system RAM instead of raising an error ("CUDA Sysmem Fallback
Policy"). The run keeps going but gets several times slower. On the 5070 Ti, Qwen2.5-1.5B full FT at
batch 2 peaked at 18.4 GiB on a 16 GB card, with steps between 2.5 s and 64 s. So the profiler
compares PyTorch's peak reserved memory with the VRAM that was free at the start. If the peak is
higher, the run exits with the out-of-memory code and the runner falls back. To get real
out-of-memory errors instead, open NVIDIA Control Panel, go to *Manage 3D settings*, find *CUDA -
Sysmem Fallback Policy*, and set it to *Prefer No Sysmem Fallback*.

On Windows the limit keeps a 3% margin below the free VRAM. A run that fits just under the free
VRAM (Qwen2.5-1.5B masked at batch 1 on the 4080 Super reserves 14.52 of 14.71 GiB) fails that
margin without spilling. `LBSB_SPILL_MARGIN=1.0` (PowerShell: `$env:LBSB_SPILL_MARGIN = "1.0"`)
allows up to all of it. Check `step_spread` and the memcpy time to confirm there is no spill. Every
`step_*.json` records the limit as `spill_limit_frac`.

The default fallback order is batch 1, then grad-ckpt. Checkpointing adds a forward recompute to
every mode, which pulls `full / dx_only` toward 1, so batch 1 keeps the go / no-go ratio closer to
the true one. Use `--oom-fallback ckpt` to try checkpointing first, which is the order the plan lists.

## 6. Running pieces by hand

```bash
M=meta-llama/Llama-3.2-1B
python profile_step.py step --model $M --mode full
python profile_step.py step --model $M --mode dx_only
python profile_step.py step --model $M --mode lora
python profile_step.py step --model $M --mode top_k --top-k 4
for d in 0.01 0.05 0.10; do python profile_step.py step --model $M --mode masked --density $d; done
python profile_step.py step --model $M --mode dense_linears     # matched baseline for masked
python profile_step.py wave --tokens 2048          # M = batch x seq_len
python profile_step.py launchcost                  # how fast this host drives the GPU (CPU us per call)
python profile_step.py report --dir results
nsys profile -o full_ft --trace cuda,nvtx python profile_step.py step --model $M --mode full --steps 5 --nvtx
```
Hand runs write to `results/` unless you pass `--out`. If you add `--grad-ckpt` or `--batch 1` to
one run, add it to all of them.

## 7. After Phase 0: tile optimizer and sparse dW

Phase 0 showed that masked sparse FT costs about 1.45x the dx_only floor. Two more modes split that gap:

| Mode | What changes vs `masked` |
|---|---|
| `sparse_opt` | AdamW state and update only for the active tiles (`TileAdamW`), no mask hook. Same update bit for bit. The dense dW is still computed. |
| `sparse_dw` | `sparse_opt`, plus no dense dW: the weights are frozen, and each linear's backward computes dX densely and only its active dW tiles, as one batched cuBLAS matmul per weight. |
| `sparse_dw_fused` | `sparse_dw` with the fused Triton kernel in `tile_kernels.py` (needs Triton, see section 1). One launch per weight. |
| `sparse_dw_layer` | `sparse_dw_fused` with the W pass deferred: dX at once, then one grouped launch per decoder layer for all of its weights' tiles. |
| `sparse_dw_model` | the whole W pass deferred to the end of backward: one grouped launch for every tile of the model. **The recommended sparse dW mode** (the default in `run_sparse_opt.py` when Triton is installed). It keeps every linear's X and dY until the end of backward, but the peak comes earlier (when backward starts and every activation is alive), so the measured peak equals `sparse_dw_fused`'s. |

`sparse_dw` is the reference for the sparse W-pass. It has no pooling across weights and no load
balancing, so the step time it reaches limits what those can still add.

**Why the fused kernel.** On the 4080 Super, `sparse_dw` at 5% density adds 14.9 ms per step over
dx_only. Of that, 5.7 ms is the gathers (index_select copies of every active tile's X and dY slices,
3 GB per step), 3.3 ms the batched matmul and 2.7 ms the tile optimizer. The matmul on private copies
is also memory-bound: each tile reads its own T x B slices, B/2 FLOP per byte, which caps it at ~41%
of dense speed for 128x128 tiles (~21% for 64x64) whatever the pooling. `tile_kernels.py` instead:
- reads each tile's slices **in place** from X and dY: no copies, and tiles that share a tile row or
  column read the same addresses, so the L2 cache can serve repeats (row-major visiting order)
- **splits the tokens** (split-K) of weights with too few tiles to fill the GPU, and sums the partial
  results afterwards: the load balancing. `choose_split` picks the split count from a wave model
- **tunes** its block shape, K step, warps, pipeline stages and split on first use for each (tile
  size, tokens, tile count), on the real inputs, by GPU time (10 launches queued behind a short GPU
  sleep, best of 5). It allocates nothing extra, so the spill check is unaffected. The chosen configs
  are saved in `step_*.json` (`tile_kernel`), in the tilebench JSON, and in the cache file (section 1).

**Why grouped launches.** The fused kernel run (4080 Super, `results/night/rtx-4080-super/20261204-130231`)
made `sparse_dw_fused` faster than LoRA at every density up to 20%, but at low density it is
launch-bound: one launch per weight is ~112 per backward on Llama-3.2-1B, about 20 us of CPU each, so
tilebench's fused column cannot go below ~2 ms even when the ideal is 0.2 ms. The split-K load
balancing could not help there, because it adds launches (the partial sums). `sparse_dw_layer` and
`sparse_dw_model` defer the W pass: backward computes dX at once and only records X and dY; when a
group is complete (`DeferredWPass` in `profile_step.py`), one `tile_kernels.TileGroup` launch computes
all of its tiles, reading each weight's X and dY in place through a small table of addresses. That is
16 launches per backward on Llama (one per layer) or 1, and a launch large enough for split-K to
balance. An autograd end-of-backward callback flushes anything left over, so the optimizer always sees
complete gradients.

**What the grouped run showed, and the CPU cost.** The grouped run (4080 Super,
`results/night/rtx-4080-super/20261204-203527`):
- Llama-3.2-1B at 5% density: `sparse_dw_model` 162.1 ms per step, against 163.0 for `sparse_dw_fused`,
  156.6 for dx_only and 183.8 for LoRA. GPU-bound steps gain at most ~1% from grouping, because the
  tile dW is already near its ideal. Most of what is left over dx_only is the tile optimizer
  (2.7 ms at 5%, 9.3 ms at 20%).
- Qwen2.5-1.5B at batch 1, which is CPU-bound, gains most: 120.2 ms against 126.5.
- The peak memory of `sparse_dw_model` equals `sparse_dw_fused`'s (9.09 GiB on Llama at 5%).
- The host CPU was slow at times during the night while the GPU's clocks stayed normal, and the
  CPU-bound runs slowed down with it.

Two changes therefore cut the CPU time per step:
- `TileGroup` has a training path (`check=False`): no input checks, row strides fixed when the group
  is built, and the address table copied through a ring of pinned buffers (no allocation or sync).
- `TileAdamW` writes the updated tiles back into the weights with one Triton launch for every weight
  (`TileGroup.scatter`, `--writeback grouped`) instead of one indexed copy per weight, which took about
  0.6 ms of CPU per step on Llama. `--writeback auto` (the default) uses the grouped write-back when
  Triton works. Both copy the same values, and the self-test checks the update bit for bit.

`python profile_step.py launchcost` times these pieces on tiny tensors, so the GPU never holds the
CPU up. It reports CPU microseconds per call for: pure Python, a PyTorch op, a CUDA launch, the
grouped launch for 7 and 112 weights, setting the gradients, both write-backs, and fused AdamW over
112 tensors or one. Its JSON also records the CPU's name, load, clock (performance %) and the Windows
power plan. Compare runs to tell a slow host from a slow GPU.

```bash
python run_sparse_opt.py                 # Llama-3.2-1B + Qwen2.5-1.5B, batch 2, 3 repeats, ~1 h
python run_sparse_opt.py --batch 2 1     # one batch per model: Qwen2.5-1.5B needs batch 1 on 16 GB
```
It runs dx_only, dense_linears, and masked / sparse_opt / sparse_dw_model at 1, 5 and 10%, with the
order of the runs rotated every repeat. Without Triton the sparse dW arm is `sparse_dw` instead;
`--arms` picks any set. `summary.md` reports, per density:
- `sparse_opt / masked` and `<sparse dW arm> / masked`, and how much of the masked to dx_only gap each
  recovers
- `<sparse dW arm> / dx_only`: what is left after both changes
- `tile dW ms` (the measured batched tile matmuls) against `ideal tile dW ms` (density x the dense dW
  time). Their difference bounds what a pooled, load-balanced W-pass can still save per step.

With `--grad-ckpt`, `sparse_dw` recomputes each layer's last matmul, which the other modes skip.
Custom autograd functions save their inputs only after their forward has run. Compare `sparse_dw`
with checkpointing off.

**Kernel-level benchmark.** `tilebench` times one backward's dW work at masked mode's tile counts,
with random X and dY at the model's real shapes. It needs no weights and no training, so it is
quick and much less sensitive to other load on the GPU:
```bash
python profile_step.py tilebench --model meta-llama/Llama-3.2-1B --tokens 2048
python profile_step.py tilebench --model Qwen/Qwen2.5-1.5B --tokens 1024
```
| Column | What it times |
|---|---|
| `ideal` | the active share of the dense dW time: the tiles at dense-matmul efficiency |
| `per-weight` | one batched matmul per weight (what `sparse_dw` launches) |
| `pooled/layer` | one batched matmul per layer, over all its weights' tiles |
| `pooled/all` | one batched matmul over every tile in the model (the W-pass deferred to the end of backward) |
| `gathers` | the tile copies `sparse_dw` makes before its matmuls |
| `sparse_dw` | gathers plus per-weight matmuls, exactly as `sparse_dw` runs them |
| `fused` | the fused kernel per weight, in place, no split (needs Triton) |
| `fused+split` | the same with split-K load balancing, as `sparse_dw_fused` runs it |
| `layer`, `layer+split` | one grouped launch per decoder layer, as `sparse_dw_layer` runs it |
| `all`, `all+split` | one grouped launch for every tile of the model, as `sparse_dw_model` runs it |

The cuBLAS matmul columns read pre-gathered tiles, so they time the kernels alone; `sparse_dw` and the
Triton columns are whole paths and compare directly. The percentage is ideal / measured. Each column
against its `+split` is what load balancing is worth at that launch size. The Triton columns also run
at densities where the gathered copies don't fit in memory. Each variant is checked against the dense
dW before it is timed.

**A whole night in one command.** `run_night.py` queues the studies in priority order, each job in its
own process, and keeps going when one fails:
1. the self-test, and `tilebench` on both models at several token counts and tile sizes
2. the sparse study with full FT and LoRA at 0.5-20% density
3. a clean Qwen rerun, more Phase 0 repeats, 64x64 tiles, other batch / seq-len splits, and Qwen2.5-3B

After that, "core" rounds repeat until the budget (default 7 h) is used up, to show drift and noise
over the night. Windows is kept awake, nvidia-smi logs clocks, temperature, power and the
processes on the GPU, and typeperf logs the CPU's load and clock (Windows; the summary shows them per
job, with the power plan). On a hybrid CPU every job is pinned to the performance cores (see "Pinning"
below). Everything lands in `results/night/<gpu>/<time>/`; read `night_summary.md`
first. `--dry-run` prints the plan with time estimates, and `--smoke` checks the driver on the tiny
model in about 2 minutes. Ctrl+C stops it and keeps what has finished.

**The fused kernel study.** `python run_night.py --plan fused --hours 3` (about 2.2 h, then drift
rounds until the budget) runs the self-test, tilebench with the fused columns, then
`sparse_dw_fused` against `sparse_dw`, masked and LoRA: Llama-3.2-1B at 0.5-20%, Qwen2.5-1.5B at
batch 2 (GPU-bound) and batch 1 (CPU-bound), Qwen2.5-3B, and 64x64 tiles. It stops at once if Triton
is missing. By hand: `python run_sparse_opt.py --models meta-llama/Llama-3.2-1B --arms dx_only lora
masked sparse_dw sparse_dw_fused`.

**The grouped launch study.** `python run_night.py --plan grouped --hours 3` (about 1.9 h, then drift
rounds) runs the self-test, tilebench with the grouped columns, then `sparse_dw_layer` and
`sparse_dw_model` against `sparse_dw_fused` and LoRA: Llama-3.2-1B at 0.5-20%, Qwen2.5-1.5B at batch 1
(CPU-bound) and batch 2, Qwen2.5-3B, and 64x64 tiles. `sparse_dw_model` is left out where it does not
fit. By hand: `python run_sparse_opt.py --models meta-llama/Llama-3.2-1B --arms dx_only lora
sparse_dw_fused sparse_dw_layer sparse_dw_model`.

**The default W pass study.** `python run_night.py --plan wpass --hours 6` (about 2.3 h of main jobs,
then ~10-minute core rounds until the budget) checks `sparse_dw_model` as the default path after the
CPU-cost cuts:
- the self-test, `launchcost` at the start, middle and end, and tilebench on Llama and Qwen
- Qwen2.5-1.5B at batch 1 (CPU-bound) first, with every sparse dW variant, 6 repeats
- `sparse_dw_model` where the grouped run left it out: Qwen2.5-1.5B at batch 2 and Qwen2.5-3B
- Llama-3.2-1B at 0.5-20% (5 repeats), at batch 1, with 64x64 tiles, and the chain masked ->
  sparse_opt -> sparse_dw -> sparse_dw_model
- `--writeback loop` reruns of Llama and Qwen batch 1, to put a number on the grouped write-back
  (compare `sparse_dw_model / dx_only` between the two jobs)

Every core round runs `launchcost`, a Llama 5% pair (GPU-bound) and a Qwen batch-1 5% pair
(CPU-bound), so the summary shows host speed next to a step time that depends on it and one that
does not. Set the High performance power plan before you start: CPU-bound runs depend on it. The
driver notes which plan is active.

**What the 6 h run showed** (`results/night/rtx-4080-super/20261205-020207`, 215 jobs, self-test
15/15 on the GPU, ratios paired at 5% density):

| | model / fused | model / LoRA | model / dx_only | peak GiB (model = fused) |
|---|---:|---:|---:|---:|
| Qwen2.5-1.5B, batch 2 | 0.990 ± 0.003 | 0.833 | 1.042 | 12.66 |
| Qwen2.5-3B, batch 1 | 0.992 ± 0.006 | 0.850 | 1.040 | 12.94 |
| Qwen2.5-1.5B, batch 1 | 0.998 ± 0.023 | 0.872 | 1.076 | 7.96 |
| Llama-3.2-1B, batch 2 (50 core rounds) | 1.006 ± 0.012 | 0.906 | 1.051 | 9.09 |

- `sparse_dw_model` fits wherever `sparse_dw_fused` does and is 1-1.3% faster on the Qwen models at
  5-10%. On Llama it is ~0.6% slower, although its tile kernels take ~0.8 ms less per step.
- The chain on Llama at 5%: masked 247.2 -> sparse_opt 199.2 -> sparse_dw 172.5 -> sparse_dw_model
  167.9 ms (dx_only 158.4, LoRA 184.2): 0.68x masked. At 20% the cuBLAS `sparse_dw` (210 ms) falls
  behind `sparse_dw_model` (175 ms).
- The grouped write-back costs 12-30 us of CPU against 1.3-4.3 ms for one copy per weight; in the
  GPU-bound Llama steps that is ~1% (model / dx_only 1.048 against 1.060), inside the noise.
- **The host CPU (i7-14700K: performance and efficiency cores) decided the CPU-bound numbers.** For
  most of the night Windows ran the jobs on the efficiency cores: launchcost's pure-Python time
  alternated between 5.4 and 11.2 us while CPU load (4%) and clock stayed normal, and Qwen-1.5B batch
  1 went from 102.5 ms (dx_only, early) to ~126 ms. Starved of work, the GPU dropped from 2760 to
  ~2000 MHz with the GPU-idle clock reason, so even the profiled kernel times grew ~30%. Llama at
  batch 2 has enough GPU work to stay at full clock and did not change.

**Pinning to the performance cores.** Since then `run_night.py` pins itself, and so every job, to the
performance cores of a hybrid CPU (Windows; `--pin auto`, the default; `--pin off` to disable). It
finds them with `GetSystemCpuSetInformation`, and the summary says which processors it used.
`launchcost` records the affinity it ran with. By hand, pin the PowerShell session (its child
processes inherit it): `(Get-Process -Id $PID).ProcessorAffinity = 0xFFFF` on an i7-14700K, whose
performance cores are logical processors 0-15. The GPU log is now every 5 s, and the summary shows
the busy GPU's clock, power and GPU-idle share per job.

**The pinned study.** `python run_night.py --plan pinned --hours 6` (about 1.2 h of main jobs, then
~10-minute core rounds) repeats the comparisons the efficiency cores spoiled, pinned: Qwen-1.5B
batch 1 with every sparse dW variant and with `--writeback loop`, Llama at batch 1, and Llama at
batch 2 (`sparse_dw_model` against `sparse_dw_fused` again, and `--writeback loop`). Jobs named
`unpinned*` run on every core as controls. Every core round runs `launchcost` and a Qwen batch-1
pair both pinned and unpinned (alternating which goes first) plus a Llama pair, and the summary ends
the core series with a pinned vs unpinned table.

## 8. Measurement notes

These are things the profiler does deliberately. Check them if numbers look odd.

- **Profiler annotations are not counted as GPU time.** `ProfilerStep#` and `Optimizer.step#...`
  ranges appear as CUDA events that span their kernels, so counting them would double the time.
- **Gradient checkpointing doesn't force a full-depth backward.** transformers v5 calls
  `enable_input_require_grads()` when checkpointing is turned on, which makes dX flow through every
  frozen layer. The script removes that hook for every mode except `dx_only`, so `top_k` really
  backpropagates only through its top K layers.
- **The profiler schedule uses `repeat=1`.** Without it the profiler starts a new empty cycle after
  the recorded steps and the kernel breakdown comes back empty.
- **"GPU busy" is approximate.** It compares profiled kernel time with un-profiled wall time.
- **The wave sweep is optimistic.** It uses cuBLAS on contiguous slices, so it is a stand-in for
  the naive one-block-per-tile kernel, not that kernel itself.
- **Masked mode trains only the decoder `nn.Linear` weights.** Embeddings, norms, biases and the LM
  head stay frozen, and the dense dW is computed and then masked, like most current sparse-FT code.
  `dense_linears` trains the same weights without the mask (and without weight decay, as masked).
- **The cuBLAS version is read from the loaded library.** `torch.version.cuda` only says which
  toolkit torch was built with. A separately installed cuBLAS (the GB10 fix, 12.8 to 12.9) shows up
  only in the `cuBLAS` field of the report header and of every result file.

---

## 9. Training runs: quality (`train.py`)

Every number above times steps on random token ids. `train.py` trains on real data with the same kernels
and the same tile census, then evaluates the result:

- **data**: MetaMathQA (the first `--examples` of a fixed shuffle, 20,000 by default), prompt + response
  + EOS, loss on the response only. Micro-batches of similar-length examples, right-padded to a multiple
  of 128 tokens; batch 32 per optimizer step, 1 epoch, warm-up 3% then cosine. Every run below used
  micro-batches of 2 with 16 per step (`-- --micro-batch 2 --accum 16`; the default is 4 x 8). The `fair`
  plan sets 2 x 16 itself.
- **eval**: GSM8K test (1,319 questions), greedy, up to 512 new tokens, the same prompt; the answer is
  the number after "The answer is:" (MetaMathQA's format), else the last number.
- **methods**: `none` (the base model), `lora` (r=16 on every linear, fp32 adapters under bf16 autocast,
  lr 2e-4), `sparse` (ours: `sparse_dw_model`, lr 1e-4) and `masked` (autograd's dense dW, then the
  active tiles: the reference).
- **fp32 master tiles.** bf16 cannot hold an update smaller than its step, so the trained tiles keep an
  fp32 copy with the AdamW state; after each step it is rounded into W (grouped write-back). The
  speed benchmarks above update the bf16 tiles directly, so a training step does slightly more work
  (two multi-tensor copies).
- **tile selection** (`--select`, per weight, the same tile counts as the speed runs): `random` (the
  exact tiles profile_step.py times), `grad` (dW^2 summed per tile over 64 warm-up micro-batches, no
  updates), `wanda` (|W| x activation norm) and `magnitude` (|W|).
- **attention**: training probes and fixes the SDPA backend as `profile_step.py step` does (cuDNN on the
  4080 Super); generation, which has a padding mask, lets PyTorch choose.

```bash
pip install datasets
python train.py suite --plan check      # sparse vs masked, 200 steps, same tiles and seed: curves must match
python train.py suite --plan first      # + base, LoRA, sparse random / grad / wanda, an lr sweep (~2.5 h)
python train.py suite --plan round2 --hours 6.5   # seeds 1-2, LoRA lr / rank, density, 50k examples (~6 h)
python train.py suite --plan llama --hours 6.5    # the main comparison on Llama-3.2-1B, LoRA with bf16 adapters (~5 h)
python train.py suite --plan llama2 --hours 6.5   # Llama: tuned / parameter-matched LoRA, seeds 3-4, 2% and 10% (~5.5 h)
python train.py suite --plan fair --hours 6.5 --skip-done   # Llama: every arm at its best lr, 3 seeds, one GPU (~5 h)
python train.py report                  # every run: loss, GSM8K, ms/step, tokens/s, peak memory
python train.py run --method sparse --select grad --density 0.05 --seed 1    # one run
```

Output: `results/train/<gpu>/<model>/<timestamp>-<tag>/` with `run.json`, `log.jsonl` (loss, lr and
gradient norm per step) and `eval_samples.jsonl` (every question, output and extracted answer), plus
`results/train/<gpu>/summary.md` from the report. The trained tiles or the adapter go to `checkpoints/`
(not in git); `python train.py eval --run <run folder>` evaluates one again.

**Three plans for the open questions** (Llama-3.2-1B; each resumes with `--skip-done`):

```bash
python train.py suite --plan speed                       # ~1 h: is the LoRA speed baseline fair?
python train.py suite --plan dense --hours 7 --skip-done   # 20-30% tiles against LoRA r128 / r256
python train.py suite --plan budget --hours 8 --skip-done  # the same wall-clock time for every arm
```

| Plan | Question | Runs |
|---|---|---|
| `speed` | How much of sparse's lead over LoRA is peft's per-layer overhead, and what do the Triton kernels add over a gather-based tile dW (how SMT-style code computes sub-matrix gradients)? | 80 steps each, no evaluation, at micro-batch 2 x 16 and 4 x 8: LoRA with `--lora-impl peft` / `lean` and fp32 / bf16 adapters; sparse at 5 / 10 / 20% with `--kernel model` / `cublas`. Then one full run of lean LoRA per adapter dtype, to check its GSM8K score against peft's. |
| `dense` | Does quality keep rising past 10% tiles, where the kernels matter most, and does it beat a LoRA with as many trained parameters? | lr sweep at seed 0, then seeds 1 and 2 at the best lr: sparse grad 20% and 30%, LoRA r128 (~10% tiles' parameters) and r256 (~20%). |
| `budget` | Sparse takes less time per step. With the same wall-clock time, does the tie with tuned LoRA become a lead? | 10 and 20 minutes (`--time-budget`), 3 seeds, 100k examples: lean LoRA r16 and r64, sparse grad 5% and 10%, each at its best lr from `fair`. |

- `--lora-impl lean` uses `profile_step.LeanLoRALinear`: the same adapters, initialisation and scaling as peft,
  computed as three matmuls and one scaled add per linear. On the tiny model its logits and adapter gradients
  equal peft's exactly. `python profile_step.py step --mode lora --lora-impl lean --tag lean` times it on
  random tokens. Quote sparse's speed against the faster of the two LoRAs.
- `--time-budget M` trains for M minutes instead of a number of steps. Warm-up and the cosine decay follow the
  elapsed share of the budget, the GPU is synchronized once per optimizer step, and the budget includes the
  kernels' first-use tuning (cached on disk after the first run; tile selection is timed apart as
  `select_seconds`). `log.jsonl` records `elapsed_s` per window. The learning rates come from step-based
  runs of 608 steps, so the longer budget may favour a lower one: check before drawing conclusions.
- Not yet run on a GPU: these plans were checked on the CPU with the tiny model only (step-based runs give
  the same loss curves as before the change). 30% tiles has not been tried on 16 GB; if it does not fit, the
  suite reports the failure and goes on.

`--skip-done` skips every run whose configuration already finished on this GPU (same `--out`), so the
same command resumes a stopped suite. In the `fair` plan, the seed 1 and 2 runs of each arm take the lr of
that arm's best seed-0 run, chosen when they start. Runs cut off before the end are left out of the
report's tables and listed under them.

**On Google Colab** (or any Linux machine with an Ampere or newer GPU: A100, H100, L4; not T4 / V100):
open [colab_train.ipynb](colab_train.ipynb) in Colab and *Run all*. It mounts Google Drive, installs the
pinned packages, runs the suite in the background with `--skip-done` and its results on Drive, and at the
end writes the report and a zip of the results. Quality numbers from another GPU are comparable (the
`fair` plan reruns two 4080 results as anchors); its speed numbers are not, and go to their own
`results/train/<gpu>/` folder.

**Checked on CPU** (tiny model, Triton interpreter, fp32): `sparse` and `masked` give the same loss to 4
decimals at every step, with the grouped write-back. The interpreter computes bf16 wrongly, so CPU tests
use `--dtype fp32`; on the GPU, bf16 is covered by the self-test.


### First quality runs (RTX 4080 Super, Qwen2.5-1.5B, 20k MetaMathQA examples, 1 epoch, seed 0)

| run | GSM8K % | train ms/step | peak GB | trained params |
|---|---:|---:|---:|---:|
| base model, no training | 58.0 | | | |
| LoRA r=16, lr 2e-4 | **70.4** | 1971 | 7.9 | 18.5 M |
| sparse 5%, random tiles, lr 1e-4 | 69.5 | 1183 | 8.5 | 65.1 M |
| sparse 5%, grad tiles, lr 1e-4 | 70.1 | 1179 | 8.5 | 65.1 M |
| sparse 5%, wanda tiles, lr 1e-4 | 68.8 | 1175 | 8.5 | 65.1 M |
| sparse 5%, grad tiles, lr 3e-5 / 3e-4 | 69.2 / 67.6 | 1177 / 1180 | 8.5 | 65.1 M |

- **Correctness on the real model:** `sparse` and `masked` (dense dW) from the same seed stay within
  0.0015 of each other in loss over 200 steps in bf16 (mean difference 0.0003). `masked` takes 1573 ms
  per step and 10.8 GB, against 1197 ms and 8.5 GB for `sparse`.
- **Quality:** sparse with grad tiles is within 0.4 points of LoRA, and grad is 0.5 points above random.
  On 1,319 questions one standard error is about 1.3 points, so none of these gaps is significant
  yet. `round2` adds two more seeds.
- **Speed:** these LoRA timings use fp32 adapters under bf16 autocast (the usual training setup),
  which is slower than the bf16 adapters of the speed runs. Quote speed from the speed runs (sparse
  0.85-0.88 of LoRA) and quality from here.
- `padding_share` in these runs counted the prompt tokens as padding. From `round2` on it counts only
  real padding, and `target_share` gives the share of response tokens.

### Round 2 (Qwen2.5-1.5B): every method lands at ~70%

| run | GSM8K % | train min | peak GB | trained params |
|---|---:|---:|---:|---:|
| LoRA r16, lr 2e-4, 3 seeds | 70.05 ± 0.35 | 21 | 7.9 | 18.5 M |
| sparse 5% grad, 3 seeds | 69.75 ± 0.27 | 12 | 8.5 | 65.1 M |
| sparse 5% random, 3 seeds | 70.31 ± 0.68 | 12 | 8.5 | 65.1 M |
| LoRA lr 1e-4 / 5e-4 / rank 64 | 70.0 / 69.8 / 70.0 | 21 | 7.9-8.9 | |
| sparse grad 1% / 2% / 10% / 20% | 70.0 / 69.9 / 70.4 / 67.5 | 12-13 | 7.5-12.1 | 12.8-262 M |
| sparse random 1% | 69.7 | 12 | 7.5 | 12.8 M |
| 50k examples: sparse 5% grad / LoRA r16 | 70.9 / 71.2 | 30 / 52 | | |

- Sparse matches LoRA from 1% to 10% density. At 1% it trains fewer parameters than LoRA and needs
  less memory. 20% probably needs a lower learning rate (its loss is higher).
- **Tile selection does not matter here:** grad and wanda never beat random beyond noise, at 5% or 1%.
- The base model already scores 58% and every method ends at ~70%, so this setting has too little
  headroom to separate methods. The `llama` plan repeats the main comparison on Llama-3.2-1B, a much
  weaker math model, and times LoRA with bf16 adapters (`--lora-dtype bf16`, the speed runs' setting).


### Llama-3.2-1B, first round (`llama`): sparse ahead of an untuned LoRA r16

Superseded by the tuned rounds below: once LoRA's lr and rank are tuned, the lead disappears.
The base model scores 3.2%. Training: 20k examples, 1 epoch, 5% tiles unless noted.

| run | GSM8K % | ms/step | peak GB | trained params |
|---|---:|---:|---:|---:|
| LoRA r16 fp32 adapters, 3 seeds | 28.10 ± 1.21 | 1250 | 5.8 | 11.3 M |
| LoRA r16 bf16 adapters, seed 0 | 27.7 | 1045 | 5.4 | 11.3 M |
| sparse random, 3 seeds | 29.80 ± 1.29 | 825 | 6.2 | 48.5 M |
| sparse grad, 3 seeds | **31.16 ± 1.32** | 825 | 6.2 | 48.5 M |
| sparse random / grad at 1% | 19.1 / 21.2 | 810 | 5.5 | 10.0 M |
| sparse random at 10% | 34.7 | 840 | 7.2 | 97.0 M |
| 50k examples: sparse random / LoRA r16 | 35.6 / 34.5 | 826 / 1270 | | |

- Sparse grad is ahead of LoRA on every seed (+2.1, +5.8, +1.3). Runs with the same seed see the data in
  the same order. Grad is ahead of random on every seed (+0.5, +1.6, +2.0) and at 1% (+2.1). Unlike
  on Qwen, where every method reached ~70%, tile selection seems to help here, though only by ~1.5 points.
- **Training speed, same code and data:** sparse is 0.79x the step time of LoRA with bf16 adapters on
  Llama, and 0.69x on Qwen (1180 vs 1714 ms, LoRA bf16 69.9%). bf16 adapters cost no quality on either
  model.
- **Correctness:** `sparse` and `masked` stay within 0.0012 in loss over 200 steps (828 vs 1116 ms per
  step, 6.2 vs 8.0 GB).
- **Caveat:** at 5%, sparse trains ~4x LoRA r16's parameters with ~0.5 GB more memory. At 1% it uses
  less memory than LoRA but scores far lower, and LoRA ran at one lr. `llama2` adds a tuned and
  parameter-matched LoRA (lr sweep, r64), seeds 3-4, and 2% / 10% tiles.
- Qwen at 20% needs a lower lr: 69.9% at 3e-5 against 67.5% at 1e-4.

### Llama-3.2-1B, tuned (`llama2` and `fair`): sparse matches tuned LoRA, at ~0.72x the step time

`llama2` (RTX 4080 Super) swept LoRA's lr and rank and added seeds. `fair` (an NVIDIA L4 on Google
Colab, [colab_train.ipynb](colab_train.ipynb)) then tuned every arm's lr and ran 3 seeds of each arm
at its best lr, all on the one GPU. Micro-batch 2 x 16 throughout.

**`fair`, L4, 3 seeds per arm at its best lr** (`results/train/l4/`):

| arm | lr | GSM8K % | trained params | peak GB | ms/step (L4) |
|---|---|---:|---:|---:|---:|
| LoRA r16 | 1e-3 | 32.50 ± 1.41 | 11.3 M | 5.76 | 2199 |
| LoRA r64 | 5e-4 | **34.72 ± 0.50** | 45.1 M | 6.37 | 2197 |
| sparse grad 2% | 5e-4 | 31.72 ± 0.77 | 18.9 M | 5.68 | 1556 |
| sparse grad 5% | 5e-4 | 33.08 ± 0.44 | 48.5 M | 6.24 | 1590 |
| sparse grad 10% | 2e-4 | 34.17 ± 1.29 | 97.0 M | 7.16 | 1633 |

**lr sweeps** (GSM8K %, seed 0 unless a mean is given; 4080 = `llama2`, L4 = `fair`):

| arm | lr: score |
|---|---|
| LoRA r16 | 1e-4: 23.65 · 2e-4: 27.46 ± 1.23 (5 seeds) · 5e-4: 30.96 ± 1.12 · **1e-3: 32.73 ± 0.45** (4080) · 2e-3: 26.0 (L4) |
| LoRA r64 | 2e-4: 32.30 ± 0.31 (4080) · **5e-4: 35.18** · 1e-3: 31.16 (L4) |
| sparse grad 10% | 5e-5: 30.1 · 1e-4: 33.33 ± 1.78 · **2e-4: 35.00 ± 0.43** · 3e-4: 31.92 (4080) |
| sparse grad 5% | 1e-4: 30.52 ± 1.33 (5 seeds, 4080) · 2e-4: 32.75 · **5e-4: 32.83** (L4) |
| sparse grad 2% | 1e-4: 24.94 (4080) · 2e-4: 28.58 · **5e-4: 31.39** (L4): still rising, not bracketed |

- **Best against best: a tie.** LoRA r64 34.72 ± 0.50 against sparse 10% 34.17 ± 1.29. Sparse takes
  0.74x LoRA's step time (1633 vs 2197 ms on the L4; 845 vs 1227 ms on the 4080 for LoRA r16) and
  0.8 GB more memory.
- **Same trained-parameter count: LoRA wins.** LoRA r64 (45 M) beats sparse 5% (48 M) by 1.6 points
  (t ~ 4 over 3 seeds). At the same memory, LoRA r16 and sparse 2% tie (32.5 against 31.7).
- **Against LoRA r16** (the usual rank) sparse 10% leads: +1.7 on the L4 alone (not significant), and
  +2.0 over 6 seeds pooled from both GPUs (34.58 against 32.61).
- **Tuning mattered for both sides.** LoRA r16 went from 27.5 to 32.7, sparse 5% from 30.5 to 33.1 and
  sparse 2% from 24.9 to 31.7. Every sweep has a worse lr on both sides of its best except sparse 2%.
- **Tile selection:** grad against random at 5% over 5 seeds (4080): +0.45, +1.6, +2.0, +0.15, -0.6, so
  30.52 against 29.80, not significant. Grad against random at 2%: 24.9 against 23.4 (1 seed).
- **More data (50k examples, 4080, seed 0):** sparse grad 10% at 2e-4 reaches 40.79, sparse grad 5% at
  1e-4 37.83, sparse random 5% 35.63, LoRA r16 at 1e-3 38.36 and at 2e-4 34.5.
- **Two GPUs agree.** Same settings on the 4080 and the L4: LoRA r16 at 1e-3 32.73 ± 0.45 against
  32.50 ± 1.41, sparse 10% at 2e-4 35.00 ± 0.43 against 34.17 ± 1.29. Training is identical to the
  third decimal of the loss (608 steps; final loss 0.305 against 0.305, 0.299 against 0.298), while
  GSM8K at the same seed moves by up to ~1 point (cuDNN against flash attention, greedy decoding).
  The sparse/masked correctness pair agrees on the L4 too (max loss difference 0.0015), and the
  self-test passes there (15 of 15).
- The L4's step times come from a shared cloud machine and are not used for speed claims; the ratios
  agree with the 4080's.
