# Phase 0 report

- GPU: **NVIDIA GeForce RTX 4080 SUPER** (80 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 1 x seq 1024 (1024 tokens) | bf16 | grad-ckpt on
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.8.4), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `cudnn`
- results folder: `results\overnight\rtx-4080-super\20261130-0341\rep06\rtx-4080-super\qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 333.8 | 3,068 | 12.68 | 1.00 | 165% | 260.0 | 17.3 | 220.7 | 51.5 | 0.9 |
| dense_linears | 470.2 | 2,178 | 10.58 | 1.41 | 99% | 257.8 | 17.9 | 143.2 | 45.1 | 0.8 |
| dx_only | 319.1 | 3,209 | 5.01 | 0.96 | 64% | 150.2 | 13.8 | n/a | 40.2 | 0.7 |
| lora r=16 | 317.0 | 3,230 | 5.12 | 0.95 | 102% | 241.0 | 17.3 | 6.9 | 55.9 | 0.8 |
| top_k 4 | 158.6 | 6,456 | 5.64 | 0.48 | 92% | 98.2 | 5.1 | 19.1 | 22.7 | 0.2 |
| masked 0.01 | 473.7 | 2,162 | 10.57 | 1.42 | 103% | 255.4 | 18.0 | 156.4 | 58.1 | 0.8 |
| masked 0.05 | 362.4 | 2,826 | 10.57 | 1.09 | 98% | 183.5 | 12.7 | 108.8 | 50.1 | 0.7 |
| masked 0.1 | 476.2 | 2,150 | 10.57 | 1.43 | 101% | 245.9 | 17.3 | 159.1 | 57.0 | 0.8 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

> **WARNING: noisy timings.** The slowest timed step was much slower than the median in: full (1.6x), lora r=16 (1.5x). Usual causes: another process on the GPU, thermal throttling, or memory spilling into system RAM. Re-run those modes on an idle GPU.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.046 |
| dW + optimizer share of full step | 0.044 |
| lora / dx_only | 0.993 |
| full / lora | 1.053 |
| top_k 4 / full | 0.475 |
| masked 0.01 / full | 1.419 |
| masked 0.05 / full | 1.086 |
| masked 0.1 / full | 1.427 |
| dense_linears / full | 1.409 |
| masked 0.01 / dense_linears | 1.008 |
| masked 0.05 / dense_linears | 0.771 |
| masked 0.1 / dense_linears | 1.013 |
| masked 0.05 / dx_only | 1.136 |

## Wave sweep (M = 1024 tokens, tile 128, 80 SMs)

Dense reference dW 8192x2048: 0.354 ms, 97.0 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.013 | 0.0267 | 1.26 | 1.3% |
| 2 | 0.025 | 0.0276 | 2.43 | 2.5% |
| 4 | 0.05 | 0.0205 | 6.55 | 6.8% |
| 8 | 0.1 | 0.0209 | 12.84 | 13.2% |
| 16 | 0.2 | 0.0205 | 26.21 | 27.0% |
| 32 | 0.4 | 0.0287 | 37.45 | 38.6% |
| 40 | 0.5 | 0.0388 | 34.55 | 35.6% |
| 80 | 1.0 | 0.0432 | 62.21 | 64.1% |
| 81 | 1.012 | 0.0669 | 40.65 | 41.9% |
| 160 | 2.0 | 0.0715 | 75.12 | 77.5% |
| 240 | 3.0 | 0.0969 | 83.11 | 85.7% |

## Tile census (128x128 tiles, 80 SMs)

Active tiles per weight matrix at each density, and that count as a fraction of the SM count.

| weight | shape | tiles | active @ 0.01 | active @ 0.05 | active @ 0.1 |
|---|---|---:|---:|---:|---:|
| q_proj | 1536x1536 | 144 | 1 (0.01x SMs) | 7 (0.09x SMs) | 14 (0.17x SMs) |
| k_proj | 256x1536 | 24 | 1 (0.01x SMs) | 1 (0.01x SMs) | 2 (0.03x SMs) |
| v_proj | 256x1536 | 24 | 1 (0.01x SMs) | 1 (0.01x SMs) | 2 (0.03x SMs) |
| o_proj | 1536x1536 | 144 | 1 (0.01x SMs) | 7 (0.09x SMs) | 14 (0.17x SMs) |
| gate_proj | 8960x1536 | 840 | 8 (0.1x SMs) | 42 (0.53x SMs) | 84 (1.05x SMs) |
| up_proj | 8960x1536 | 840 | 8 (0.1x SMs) | 42 (0.53x SMs) | 84 (1.05x SMs) |
| down_proj | 1536x8960 | 840 | 8 (0.1x SMs) | 42 (0.53x SMs) | 84 (1.05x SMs) |

## Go / no-go (plan, section 5)

| check | value | result |
|---|---|---|
| 1. ceiling: full / dx_only >= 1.25 | 1.046 | **NO-GO** |
| 2. H1: masked-5% step >= 0.9 x full step | 1.086 | **PASS** |
| 3. H2: throughput at <= 80 tiles < 50% of dense | mean 38.9% over 1-80 tiles (max 66.9% at 78; 64.1% at exactly 80 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.136 | fail |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 0.771 | fail |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 5.7% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 22.6% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 32.0% of dense | - |

**Verdict: NO-GO: the ceiling is too low (full / dx_only < 1.2). Plan: stop, or pivot to stacking with forward sparsity.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

