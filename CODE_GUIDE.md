# Code guide

A map of this repository for someone who wants to understand the code, not only run it. The
[README](README.md) shows how to run things and records the findings run by run. This file explains
how the code fits together, in the order that makes it easiest to learn.

Assumed background: PyTorch training loops and autograd. Triton helps for one file
([tile_kernels.py](tile_kernels.py)), but you can treat its kernels as black boxes at first.

---

## 1. The idea, in code terms

Every `nn.Linear` in a transformer does three matmuls per training step (W is `out x in`):

| | matmul | needed for |
|---|---|---|
| forward | `Y = X W^T` | the loss |
| input gradient | `dX = dY W` | the layers below (it is on the critical path) |
| weight gradient | `dW = dY^T X` | the optimizer |

Sparse fine-tuning trains only some of W's entries. Here, "some" means a fixed set of `B x B` tiles
(B = 128) in every decoder linear, about 1–20% of them (`--density`). Most existing sparse-FT code
still computes the full dense `dW` and then masks it. The saving that sparsity promises never shows
up in wall-clock time.

This code computes **only the active tiles of dW**. It also makes that small, scattered work fast:

1. **Tile kernels**: one Triton kernel computes many tiles in place from X and dY, with no copies
   ([tile_kernels.py](tile_kernels.py)).
2. **Load balancing**: weights with few tiles split their token dimension (split-K), so all of the
   GPU's SMs get work.
3. **Deferred, pooled W pass**: dX is computed at once, since the layer below is waiting for it.
   Each weight's (X, dY) pair is only recorded. At the end of backward, one launch computes every
   weight's tiles together (`sparse_dw_model`).
4. **Tile optimizer**: AdamW state exists only for the active tiles. The write-back into W is a
   single launch.

Everything else in the repo is measurement (where the time goes) or verification (that the
gradients are exactly right).

---

## 2. Files

| File | Lines | Role |
|---|---:|---|
| [profile_step.py](profile_step.py) | ~2100 | **The core.** Model loading, every training mode, the sparse dW autograd function, the deferred W pass, the tile optimizer, and the timing / profiling sub-commands |
| [tile_kernels.py](tile_kernels.py) | ~730 | The Triton kernels: per-weight tile dW, grouped tile dW, grouped write-back. Also the auto-tuner and its disk cache |
| [train.py](train.py) | ~1210 | Real training: MetaMathQA → GSM8K, tile selection, fp32 master tiles, evaluation, report, suites |
| [colab_train.ipynb](colab_train.ipynb) | — | Runs a `train.py` suite on Google Colab (results on Google Drive, resumable) |
| [selftest.py](selftest.py) | ~630 | Correctness tests for every mode on a tiny random model (CPU or GPU) |
| [run_phase0.py](run_phase0.py) | ~250 | One sweep of `profile_step.py step` over modes, plus the wave sweep and the go / no-go report |
| [run_overnight.py](run_overnight.py) | ~420 | Repeats of the Phase 0 sweep. Also holds shared helpers: CPU pinning, keep-awake, GPU name |
| [run_sparse_opt.py](run_sparse_opt.py) | ~310 | Repeated paired comparisons of the sparse modes against `dx_only` / LoRA |
| [run_night.py](run_night.py) | ~930 | An unattended night: a plan of jobs, GPU / CPU logging, and a summary with drift series |

Who calls whom:

```
run_night.py ──> run_sparse_opt.py ──> profile_step.py step      (one process per measurement)
             ──> profile_step.py tilebench / launchcost
             ──> selftest.py
train.py     ──> profile_step.py (imported: modes, TileGradLinear, DeferredWPass, helpers)
profile_step.py ──> tile_kernels.py (imported only by the Triton modes)
```

Every measurement is a **separate process**, so GPU memory and the caches start clean each time. The
runners only build command lines and read the JSON files the processes write.

---

## 3. Suggested reading order (about 3 hours)

1. [profile_step.py](profile_step.py) docstring (top of the file): every mode in one paragraph each.
2. [`setup_mode`](profile_step.py#L351): what each mode freezes and attaches. This is the clearest
   overview of the modes.
3. [`attach_block_masks`](profile_step.py#L302): how tiles are chosen (random, per weight, a fixed
   share) and what `model._block_tiles` holds: `(W, tile_rows, tile_cols, B)`.
4. [`tile_dw`](profile_step.py#L441) and [`TileGradLinear`](profile_step.py#L452): the reference
   sparse dW (cuBLAS on gathered slices) and the autograd function that replaces each linear's
   forward. **Read this one carefully**: everything else builds on it.
5. [`attach_tile_grads`](profile_step.py#L575): how a module gets its compact `tile_params` and how
   the kernel variant is plugged in.
6. [`DeferredWPass`](profile_step.py#L480): the pooled W pass (record during backward, one launch at
   the end).
7. [`TileAdamW`](profile_step.py#L612): the tile optimizer and the write-back.
8. [`cmd_step`](profile_step.py#L824): how a timed measurement runs (warm-up, timed steps, profiler
   breakdown, JSON).
9. [tile_kernels.py](tile_kernels.py) docstring, then [`TileGroup`](tile_kernels.py#L471), then the
   kernels themselves ([`_tile_acc`](tile_kernels.py#L136) is the inner loop).
10. [train.py](train.py): docstring, then [`setup_method`](train.py#L395),
    [`MasterTileAdamW`](train.py#L275) and [`train`](train.py#L458).
11. [selftest.py](selftest.py) docstring: the list of what is verified and how.

---

## 4. The modes: one ladder

Each mode removes one source of waste from the one before it. All the tile modes train exactly the
same tiles with the same update, so their step times are directly comparable.

| Mode | dW computed | Optimizer state | dW launches per backward | Where |
|---|---|---|---|---|
| `full` | dense, every parameter | dense | — | baseline |
| `dense_linears` | dense, the decoder linears only | dense | — | matched dense baseline |
| `masked` | dense, then a hook zeroes inactive tiles | dense | — | today's usual sparse FT |
| `sparse_opt` | dense | **active tiles only** (`TileAdamW`) | — | |
| `sparse_dw` | **active tiles only**: gather the slices, then one cuBLAS bmm per weight | tiles | ~112 (Llama-1B) | `tile_dw` |
| `sparse_dw_fused` | tiles, Triton, read in place, split-K | tiles | ~112 | `tile_kernels.tile_dw_fused` |
| `sparse_dw_layer` | tiles, grouped per decoder layer, deferred | tiles | 16 | `DeferredWPass` |
| `sparse_dw_model` | tiles, grouped over the whole backward, deferred | tiles | **1** | `DeferredWPass` (the default) |
| `dx_only` | **none** (no weight gradient at all) | none | 0 | the speed floor |
| `lora` | LoRA r=16 on every linear (peft) | adapters | — | the speed target |

`dx_only` is the floor that no sparse method can beat: it still runs the forward and the full dX
backward. The headline measurements are the ratios `sparse_dw_model / dx_only` (how close to the
floor) and `sparse_dw_model / lora`.

---

## 5. One training step of `sparse_dw_model`, traced

Setup (once): `attach_block_masks` picks the tiles. `attach_tile_grads(model, "model")` then does
three things for each decoder linear:
- it freezes W;
- it registers `tile_params`, a `(k, B, B)` copy of the active tiles;
- it replaces the module's `forward` with `TileGradLinear`.

It also builds one `DeferredWPass` with a single group that holds every weight. That group owns one
`TileGroup`.

**Forward.** `TileGradLinear.forward` computes `F.linear(x, W, b)` as usual and saves `x`.
`tile_params` is passed in as an input only so that autograd will deliver its gradient; the forward
never reads it.

**Backward, per linear** (`TileGradLinear.backward`):
- `dX = dY @ W`, dense, right away;
- then it calls `ctx.kernel(x2, gy2, ...)`. For `sparse_dw_model` that kernel is
  `DeferredWPass.record`. It stores `(x2, gy2)` in the weight's slot and returns `None` (no gradient
  through autograd yet).
- On the first record of a backward, `record` also queues `flush_all` as an autograd **final
  callback**, so whatever is still pending gets flushed when backward ends.

**End of backward.** The last weight to report completes the group. `flush` then runs:
- **one** `TileGroup` launch over every recorded (X, dY);
- `grp.split(out)` gives per-weight views, which become each `tile_params.grad`.

The first flush of a group validates its inputs (`check=True`). Later flushes take the fast path
(`check=False`), which is described in section 6.

**Optimizer** (`TileAdamW.step`): fused `torch.optim.AdamW` over the `tile_params`. Then
`TileGroup.scatter()` writes every weight's updated tiles back into W, in one launch. The next
forward reads W, so W and `tile_params` must stay in sync. The self-test checks this.

Shared modules (a weight used twice in one backward) and partial groups fall back to the per-weight
kernel inside `record` / `flush`. They are rare, but they keep the gradients correct.

---

## 6. The kernels (tile_kernels.py)

- **One program = one `BM x BM` block of one active tile, over a range of tokens.**
  `grid = (tiles x (B/BM)^2, S)`; the second axis is the split-K chunk.
  [`_tile_acc`](tile_kernels.py#L136) loops over tokens in steps of BK and accumulates
  `dY_slice^T @ X_slice` in fp32. It reads the slices straight from X and dY with their row strides,
  so nothing is gathered.
- **Visiting order**: [`row_major_order`](tile_kernels.py#L444) sorts tiles by (row, col), so
  neighbouring programs share dY slices in L2.
- **Split-K** ([`choose_split`](tile_kernels.py#L268)): with fewer programs than the GPU can hold, the
  tokens are cut into S chunks. Each chunk writes fp32 partial sums, which are summed afterwards. A
  small cost model proposes S, and the tuner also tries S/2 and 1, so it can refuse to split.
- **Auto-tuning** ([`_tune`](tile_kernels.py#L413)): for each key `(kind, dtype, B, T, tiles, weights)`
  it times the candidate `(BM, BK, warps, stages, S)` configurations on the real inputs and keeps the
  fastest. Results are cached in `~/.cache/tile_kernels/tuned.json`. **T (the token count) is part of
  the key**, which is why train.py pads every batch to a multiple of 128 tokens (few distinct T).
- **Grouped launch** ([`TileGroup`](tile_kernels.py#L471)): many weights, one launch. The per-tile
  tables (weight id, row, col, order) are built once. Each call passes only a small int64 table: the
  X addresses, dY addresses and row strides of every weight. The kernel turns those into pointers
  ([`_tile_dw_grouped_kernel`](tile_kernels.py#L193)).
- **CPU cost per call** matters, because at batch 1 the step is CPU-bound. With `check=False`, a call
  fills a numpy view of a pinned host buffer (from a ring of 8, guarded by CUDA events), starts a
  non-blocking copy and launches. There is no allocation, synchronisation or validation. The ring
  exists because the GPU may still be reading the previous buffer.
- **Write-back** ([`TileGroup.scatter`](tile_kernels.py#L591), [`_tile_scatter_kernel`](tile_kernels.py#L225)):
  copies `source_i[j]` into tile `(rows_i[j], cols_i[j])` of `W_i` for every weight, in one launch.
  The addresses are read once at construction, so the tensors must only ever be updated in place.
- [`self_check`](tile_kernels.py#L609) compares every path against an fp32 reference.

---

## 7. Real training (train.py)

`profile_step.py` only times steps on random token ids. `train.py` trains on real data with the same
modes and tiles:

- **Data**: [`train_examples`](train.py#L96) tokenizes prompt + response + EOS. The loss covers
  only the response tokens. [`micro_batches`](train.py#L116) groups similar lengths;
  [`collate`](train.py#L130) right-pads to a multiple of 128. With causal attention and right
  padding, no real token ever sees a pad, so no attention mask is needed and the pads' dY is zero.
- **Selection** ([`choose_tiles`](train.py#L238)): `random` (identical draws to
  `attach_block_masks`), `grad` (dW² summed per tile over warm-up batches; a post-accumulate hook keeps
  only one weight's dense dW alive at a time), `wanda` and `magnitude`. The tile count per weight is
  always the same as in the speed runs.
- **fp32 master tiles** ([`MasterTileAdamW`](train.py#L275)): bf16 cannot represent an update much
  smaller than the weight, so it rounds to zero. Masters and AdamW state are fp32. After each step
  they are rounded into bf16 holders, which are scattered into W. `ready()` moves the gradients into
  the masters (call it before clipping).
- **`masked`** is the reference: it uses the same tiles and optimizer, but takes its gradients from
  autograd's dense dW. `suite --plan check` trains both for 200 steps from the same seed and compares
  the loss curves step by step.
- **Eval** ([`evaluate_gsm8k`](train.py#L564)): greedy generation on GSM8K test, with the answer
  extracted after "The answer is:".
  [`plain_linears`](train.py#L445) temporarily restores the plain `nn.Linear.forward` for generation.
- **Suites** ([`suite_plan`](train.py#L938), [`cmd_suite`](train.py#L1070)): each run is a child
  process. With `--skip-done`, [`finished_run`](train.py#L898) skips a run whose configuration already
  finished on this GPU, so the same command resumes after a stop. A [`BestLr`](train.py#L916) job
  picks its learning rate when it starts, from the arm's best seed-0 run. The `fair` plan uses this for
  its seeds 1 and 2. [colab_train.ipynb](colab_train.ipynb) runs a suite on Colab, with the results on
  Google Drive.

---

## 8. How correctness is checked

- [selftest.py](selftest.py) (`python selftest.py`, 1–2 minutes; its docstring lists everything).
  Key checks:
  - every mode's backward runs the exact expected number of matmuls;
  - the masked gradients equal the dense gradients inside the tiles and are zero outside;
  - `sparse_opt` and `sparse_dw` updates are bit-identical to dense AdamW on the masked gradients;
  - the Triton paths match the reference, with and without gradient checkpointing, and accumulate
    correctly over two backwards;
  - W stays in sync with the tile parameters after a step.
- `python -c "import tile_kernels; tile_kernels.self_check()"`: the kernels alone.
- `train.py suite --plan check`: the end-to-end loss curves (sparse vs masked) on the real model.

**On a machine without a GPU**, set `CUDA_VISIBLE_DEVICES=-1 TRITON_INTERPRET=1`. Triton's CPU
interpreter computes **bf16 wrongly**, so CPU tests of the Triton paths must use fp32 (`--dtype fp32`
in train.py). fp32 and fp16 are fine.

---

## 9. Results layout

```
results/
  sparse_opt/<gpu>/<timestamp>/rep01/<model>/step_<mode>.json   one measurement each
  night/<gpu>/<timestamp>/night_summary.md                     read this first for a night run
                       .../<job>/...                           each job's own output
  train/<gpu>/<model>/<timestamp>-<tag>/run.json, log.jsonl, eval_samples.jsonl
  train/<gpu>/summary.md                                      python train.py report
checkpoints/   (not in git) trained tiles / LoRA adapters
```

A `step_*.json` holds:
- the step time distribution and the profiler's kernel-time breakdown;
- peak memory and the tile census;
- the SDPA backend, software versions and GPU clocks.

The [README](README.md) records what each night run showed.

**Where things stand** (RTX 4080 Super, pinned to the performance cores, 5% density):
- `sparse_dw_model` costs 3–7% more than `dx_only`;
- it is 10–15% faster than LoRA (Llama-3.2-1B batch 2: 0.880 of LoRA; Qwen2.5-1.5B batch 1: 0.846);
- it is about 1% faster than per-weight launches;
- peak memory equals `sparse_dw_fused`'s.

The quality runs (train.py) are next.

---

## 10. Things that will surprise you

- **CPU pinning changes the results.** On a hybrid Intel CPU, Windows moved the jobs onto the
  efficiency cores for much of a night. CPU-bound steps then got ~25% slower, and the GPU, starved
  for work, dropped its clocks. The runners pin to the performance cores (`--pin auto`, using
  `run_overnight.performance_cores`).
- **The attention backend is chosen explicitly** (`pick_sdpa_for_model`). Otherwise a GQA model can
  silently fall back to the slow math path, which happens with the Windows wheels without
  FlashAttention. The 4080 Super uses cuDNN.
- **LoRA adapters are kept in bf16** in the speed runs (peft's default fp32 adapters would run the LoRA
  matmuls without tensor cores). train.py uses fp32 adapters under bf16 autocast instead, the usual
  setup for real training.
- **`check=False` assumes things**: contiguous inputs with the row strides given at construction, one
  dtype and token count per call, one CUDA stream. `DeferredWPass.record` makes inputs contiguous for
  this reason.
- **Memory of `sparse_dw_model`**: every linear's X and dY stay alive until the end of backward.
  Measured, the peak is still the same as per-weight launches, because the peak comes at the start
  of backward, when every activation is alive anyway.
- **Kernel tuning happens on first use** of each token count. The first steps of a run are slow, and
  the summaries skip them.
- **Triton on Windows** is the `triton-windows` package. `tile_kernels.available()` explains what is
  missing when it is not usable.

---

## 11. Hands-on: learn it by running it (no GPU needed)

```bash
# 1. The self-test on CPU (the Triton parts use the interpreter)
CUDA_VISIBLE_DEVICES=-1 TRITON_INTERPRET=1 python selftest.py

# 2. One timed step of a few modes on the tiny model: compare the JSON files (written to results/)
python profile_step.py step --tiny --mode masked --density 0.05 --steps 3
python profile_step.py step --tiny --mode sparse_dw --density 0.05 --steps 3

# 3. Put a breakpoint in DeferredWPass.record / flush and step through one backward
CUDA_VISIBLE_DEVICES=-1 TRITON_INTERPRET=1 python -m pdb profile_step.py step --tiny --mode sparse_dw_model --dtype fp32 --steps 1

# 4. The training driver on a tiny model (downloads a Qwen2.5 tokenizer, MetaMathQA and GSM8K;
#    pip install datasets)
CUDA_VISIBLE_DEVICES=-1 TRITON_INTERPRET=1 python train.py suite --plan smoke --tiny \
    --tokenizer Qwen/Qwen2.5-0.5B -- --dtype fp32 --micro-batch 2 --accum 2
```

Good first exercises:
- Change `--block` to 64 and follow how the tile census and the kernel grid change.
- In `train.py`, compare the tiles that `grad` and `random` select for one weight.
- Break something on purpose (for example, swap `rows` and `cols` in `TileGroup`) and watch which
  self-test catches it.
