# Phase 0 report

- GPU: **NVIDIA GeForce RTX 4080 SUPER** (80 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 1 x seq 1024 (1024 tokens) | bf16 | grad-ckpt on
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.8.4), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `cudnn`
- results folder: `results\overnight\rtx-4080-super\20261130-0341\rep04\rtx-4080-super\qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 325.5 | 3,146 | 12.68 | 1.00 | 116% | 192.4 | 12.7 | 128.4 | 43.8 | 0.8 |
| dense_linears | 310.9 | 3,294 | 10.58 | 0.96 | 119% | 200.8 | 13.9 | 113.7 | 40.9 | 0.7 |
| dx_only | 333.6 | 3,069 | 5.01 | 1.03 | 90% | 217.0 | 18.8 | n/a | 63.7 | 0.8 |
| lora r=16 | 444.4 | 2,304 | 5.12 | 1.37 | 74% | 247.6 | 17.7 | 7.7 | 56.7 | 0.8 |
| top_k 4 | 156.3 | 6,550 | 5.64 | 0.48 | 94% | 99.3 | 5.1 | 19.3 | 22.7 | 0.2 |
| masked 0.01 | 316.8 | 3,233 | 10.57 | 0.97 | 114% | 184.5 | 12.7 | 111.8 | 50.3 | 0.7 |
| masked 0.05 | 313.9 | 3,263 | 10.57 | 0.96 | 153% | 251.8 | 17.6 | 151.1 | 57.6 | 0.8 |
| masked 0.1 | 468.2 | 2,187 | 10.57 | 1.44 | 77% | 186.7 | 12.8 | 110.5 | 50.4 | 0.7 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

> **WARNING: noisy timings.** The slowest timed step was much slower than the median in: full (1.6x), dense_linears (1.9x), dx_only (1.6x), masked 0.01 (1.7x), masked 0.05 (2.1x). Usual causes: another process on the GPU, thermal throttling, or memory spilling into system RAM. Re-run those modes on an idle GPU.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 0.976 |
| dW + optimizer share of full step | -0.025 |
| lora / dx_only | 1.332 |
| full / lora | 0.733 |
| top_k 4 / full | 0.480 |
| masked 0.01 / full | 0.973 |
| masked 0.05 / full | 0.964 |
| masked 0.1 / full | 1.438 |
| dense_linears / full | 0.955 |
| masked 0.01 / dense_linears | 1.019 |
| masked 0.05 / dense_linears | 1.010 |
| masked 0.1 / dense_linears | 1.506 |
| masked 0.05 / dx_only | 0.941 |

## Wave sweep (M = 1024 tokens, tile 128, 80 SMs)

Dense reference dW 8192x2048: 0.354 ms, 97.0 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.013 | 0.0272 | 1.23 | 1.3% |
| 2 | 0.025 | 0.0275 | 2.44 | 2.5% |
| 4 | 0.05 | 0.0205 | 6.55 | 6.8% |
| 8 | 0.1 | 0.0205 | 13.11 | 13.5% |
| 16 | 0.2 | 0.0215 | 24.97 | 25.7% |
| 32 | 0.4 | 0.0287 | 37.45 | 38.6% |
| 40 | 0.5 | 0.0399 | 33.61 | 34.7% |
| 80 | 1.0 | 0.0403 | 66.55 | 68.6% |
| 81 | 1.012 | 0.0705 | 38.57 | 39.8% |
| 160 | 2.0 | 0.0705 | 76.19 | 78.6% |
| 240 | 3.0 | 0.0983 | 81.92 | 84.5% |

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
| 1. ceiling: full / dx_only >= 1.25 | 0.976 | **NO-GO** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.964 | **PASS** |
| 3. H2: throughput at <= 80 tiles < 50% of dense | mean 37.9% over 1-80 tiles (max 68.6% at 80; 68.6% at exactly 80 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 0.941 | fail |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.010 | pass |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 5.7% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 21.6% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 31.3% of dense | - |

**Verdict: NO-GO: the ceiling is too low (full / dx_only < 1.2). Plan: stop, or pivot to stacking with forward sparsity.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

