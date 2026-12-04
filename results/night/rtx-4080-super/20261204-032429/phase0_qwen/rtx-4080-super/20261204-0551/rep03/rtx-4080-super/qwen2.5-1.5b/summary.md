# Phase 0 report

- GPU: **NVIDIA GeForce RTX 4080 SUPER** (80 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 1 x seq 1024 (1024 tokens) | bf16 | grad-ckpt on
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.8.4), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `cudnn`
- results folder: `results\night\rtx-4080-super\20261204-032429\phase0_qwen\rtx-4080-super\20261204-0551\rep03\rtx-4080-super\qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 266.1 | 3,849 | 12.68 | 1.00 | 86% | 111.5 | 7.4 | 72.4 | 37.3 | 0.5 |
| dense_linears | 246.8 | 4,149 | 10.58 | 0.93 | 85% | 107.0 | 7.3 | 61.0 | 33.2 | 0.5 |
| dx_only | 172.2 | 5,948 | 5.01 | 0.65 | 70% | 80.9 | 7.4 | n/a | 32.6 | 0.5 |
| lora r=16 | 335.4 | 3,053 | 5.12 | 1.26 | 46% | 103.2 | 7.3 | 2.7 | 41.5 | 0.5 |
| top_k 4 | 86.3 | 11,862 | 5.64 | 0.32 | 88% | 45.8 | 2.4 | 8.8 | 18.7 | 0.1 |
| masked 0.01 | 258.9 | 3,955 | 10.57 | 0.97 | 85% | 107.2 | 7.4 | 61.4 | 42.9 | 0.5 |
| masked 0.05 | 257.2 | 3,982 | 10.57 | 0.97 | 85% | 106.9 | 7.3 | 61.3 | 42.8 | 0.5 |
| masked 0.1 | 255.3 | 4,011 | 10.57 | 0.96 | 86% | 107.2 | 7.4 | 61.6 | 42.8 | 0.5 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

> **WARNING: noisy timings.** The slowest timed step was much slower than the median in: dx_only (1.5x). Usual causes: another process on the GPU, thermal throttling, or memory spilling into system RAM. Re-run those modes on an idle GPU.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.545 |
| dW + optimizer share of full step | 0.353 |
| lora / dx_only | 1.948 |
| full / lora | 0.793 |
| top_k 4 / full | 0.324 |
| masked 0.01 / full | 0.973 |
| masked 0.05 / full | 0.967 |
| masked 0.1 / full | 0.959 |
| dense_linears / full | 0.928 |
| masked 0.01 / dense_linears | 1.049 |
| masked 0.05 / dense_linears | 1.042 |
| masked 0.1 / dense_linears | 1.034 |
| masked 0.05 / dx_only | 1.494 |

## Wave sweep (M = 1024 tokens, tile 128, 80 SMs)

Dense reference dW 8192x2048: 0.354 ms, 97.0 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.013 | 0.0266 | 1.26 | 1.3% |
| 2 | 0.025 | 0.0269 | 2.5 | 2.6% |
| 4 | 0.05 | 0.042 | 3.2 | 3.3% |
| 8 | 0.1 | 0.0254 | 10.58 | 10.9% |
| 16 | 0.2 | 0.0215 | 24.97 | 25.7% |
| 32 | 0.4 | 0.0315 | 34.08 | 35.1% |
| 40 | 0.5 | 0.0398 | 33.74 | 34.8% |
| 80 | 1.0 | 0.042 | 63.94 | 65.9% |
| 81 | 1.012 | 0.0673 | 40.4 | 41.7% |
| 160 | 2.0 | 0.0683 | 78.56 | 81.0% |
| 240 | 3.0 | 0.0941 | 85.57 | 88.2% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.545 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.967 | **PASS** |
| 3. H2: throughput at <= 80 tiles < 50% of dense | mean 38.0% over 1-80 tiles (max 66.7% at 79; 65.9% at exactly 80 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.494 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.042 | pass |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 5.3% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 21.8% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 33.3% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

