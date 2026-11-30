# Phase 0 report

- GPU: **NVIDIA GeForce RTX 4080 SUPER** (80 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 1 x seq 1024 (1024 tokens) | bf16 | grad-ckpt on
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.8.4), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `cudnn`
- results folder: `results\overnight\rtx-4080-super\20261130-0341\rep05\rtx-4080-super\qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 326.2 | 3,139 | 12.68 | 1.00 | 127% | 211.3 | 14.1 | 142.3 | 45.3 | 0.8 |
| dense_linears | 458.3 | 2,234 | 10.58 | 1.40 | 103% | 255.9 | 17.6 | 153.5 | 45.2 | 0.8 |
| dx_only | 284.4 | 3,600 | 5.01 | 0.87 | 73% | 152.5 | 14.0 | n/a | 40.4 | 0.7 |
| lora r=16 | 616.4 | 1,661 | 5.12 | 1.89 | 73% | 322.2 | 23.1 | 9.5 | 93.6 | 0.9 |
| top_k 4 | 105.0 | 9,756 | 5.64 | 0.32 | 93% | 62.2 | 3.2 | 12.5 | 19.9 | 0.1 |
| masked 0.01 | 305.6 | 3,351 | 10.57 | 0.94 | 115% | 180.3 | 12.4 | 107.5 | 49.8 | 0.7 |
| masked 0.05 | 316.9 | 3,231 | 10.57 | 0.97 | 126% | 215.0 | 15.0 | 113.5 | 53.8 | 0.8 |
| masked 0.1 | 476.5 | 2,149 | 10.57 | 1.46 | 103% | 249.6 | 17.4 | 164.9 | 57.3 | 0.8 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

> **WARNING: noisy timings.** The slowest timed step was much slower than the median in: full (1.6x), masked 0.01 (1.7x), masked 0.05 (2.0x). Usual causes: another process on the GPU, thermal throttling, or memory spilling into system RAM. Re-run those modes on an idle GPU.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.147 |
| dW + optimizer share of full step | 0.128 |
| lora / dx_only | 2.167 |
| full / lora | 0.529 |
| top_k 4 / full | 0.322 |
| masked 0.01 / full | 0.937 |
| masked 0.05 / full | 0.972 |
| masked 0.1 / full | 1.461 |
| dense_linears / full | 1.405 |
| masked 0.01 / dense_linears | 0.667 |
| masked 0.05 / dense_linears | 0.692 |
| masked 0.1 / dense_linears | 1.040 |
| masked 0.05 / dx_only | 1.114 |

## Wave sweep (M = 1024 tokens, tile 128, 80 SMs)

Dense reference dW 8192x2048: 0.355 ms, 96.9 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.013 | 0.027 | 1.24 | 1.3% |
| 2 | 0.025 | 0.027 | 2.49 | 2.6% |
| 4 | 0.05 | 0.0205 | 6.55 | 6.8% |
| 8 | 0.1 | 0.0205 | 13.11 | 13.5% |
| 16 | 0.2 | 0.0212 | 25.38 | 26.2% |
| 32 | 0.4 | 0.0297 | 36.16 | 37.3% |
| 40 | 0.5 | 0.0706 | 19.02 | 19.6% |
| 80 | 1.0 | 0.044 | 60.96 | 62.9% |
| 81 | 1.012 | 0.0674 | 40.3 | 41.6% |
| 160 | 2.0 | 0.0706 | 76.0 | 78.5% |
| 240 | 3.0 | 0.0983 | 81.92 | 84.6% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.147 | **NO-GO** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.972 | **PASS** |
| 3. H2: throughput at <= 80 tiles < 50% of dense | mean 34.0% over 1-80 tiles (max 66.3% at 79; 62.9% at exactly 80 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.114 | fail |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 0.692 | fail |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 5.7% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 17.4% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 32.2% of dense | - |

**Verdict: NO-GO: the ceiling is too low (full / dx_only < 1.2). Plan: stop, or pivot to stacking with forward sparsity.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

