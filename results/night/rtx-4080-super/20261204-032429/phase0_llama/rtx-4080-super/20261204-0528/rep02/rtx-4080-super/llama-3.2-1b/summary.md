# Phase 0 report

- GPU: **NVIDIA GeForce RTX 4080 SUPER** (80 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.8.4), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `cudnn`
- results folder: `results\night\rtx-4080-super\20261204-032429\phase0_llama\rtx-4080-super\20261204-0528\rep02\rtx-4080-super\llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 268.9 | 7,615 | 13.70 | 1.00 | 98% | 150.5 | 8.0 | 57.9 | 47.0 | 0.8 |
| dense_linears | 241.3 | 8,486 | 12.44 | 0.90 | 98% | 140.1 | 8.0 | 45.5 | 42.6 | 0.7 |
| dx_only | 157.4 | 13,008 | 8.09 | 0.59 | 97% | 101.0 | 8.0 | n/a | 43.1 | 0.9 |
| lora r=16 | 184.2 | 11,121 | 8.88 | 0.68 | 97% | 111.7 | 8.1 | 1.7 | 56.1 | 0.7 |
| top_k 4 | 127.4 | 16,076 | 7.48 | 0.47 | 98% | 80.6 | 3.5 | 11.4 | 29.3 | 0.2 |
| masked 0.01 | 247.8 | 8,266 | 12.44 | 0.92 | 98% | 140.0 | 8.0 | 45.7 | 49.3 | 0.7 |
| masked 0.05 | 248.2 | 8,250 | 12.44 | 0.92 | 98% | 140.3 | 8.0 | 45.8 | 49.2 | 0.7 |
| masked 0.1 | 248.4 | 8,246 | 12.44 | 0.92 | 98% | 140.2 | 8.1 | 45.8 | 49.2 | 0.7 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.708 |
| dW + optimizer share of full step | 0.415 |
| lora / dx_only | 1.170 |
| full / lora | 1.460 |
| top_k 4 / full | 0.474 |
| masked 0.01 / full | 0.921 |
| masked 0.05 / full | 0.923 |
| masked 0.1 / full | 0.923 |
| dense_linears / full | 0.897 |
| masked 0.01 / dense_linears | 1.027 |
| masked 0.05 / dense_linears | 1.029 |
| masked 0.1 / dense_linears | 1.029 |
| masked 0.05 / dx_only | 1.577 |

## Wave sweep (M = 2048 tokens, tile 128, 80 SMs)

Dense reference dW 8192x2048: 0.684 ms, 100.5 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.013 | 0.0279 | 2.4 | 2.4% |
| 2 | 0.025 | 0.0267 | 5.03 | 5.0% |
| 4 | 0.05 | 0.0298 | 9.0 | 9.0% |
| 8 | 0.1 | 0.0255 | 21.06 | 21.0% |
| 16 | 0.2 | 0.0664 | 16.18 | 16.1% |
| 32 | 0.4 | 0.045 | 47.75 | 47.5% |
| 40 | 0.5 | 0.0532 | 50.47 | 50.2% |
| 80 | 1.0 | 0.0828 | 64.8 | 64.5% |
| 81 | 1.012 | 0.1198 | 45.37 | 45.2% |
| 160 | 2.0 | 0.1669 | 64.33 | 64.0% |
| 240 | 3.0 | 0.2458 | 65.54 | 65.2% |

## Tile census (128x128 tiles, 80 SMs)

Active tiles per weight matrix at each density, and that count as a fraction of the SM count.

| weight | shape | tiles | active @ 0.01 | active @ 0.05 | active @ 0.1 |
|---|---|---:|---:|---:|---:|
| q_proj | 2048x2048 | 256 | 3 (0.04x SMs) | 13 (0.16x SMs) | 26 (0.33x SMs) |
| k_proj | 512x2048 | 64 | 1 (0.01x SMs) | 3 (0.04x SMs) | 6 (0.07x SMs) |
| v_proj | 512x2048 | 64 | 1 (0.01x SMs) | 3 (0.04x SMs) | 6 (0.07x SMs) |
| o_proj | 2048x2048 | 256 | 3 (0.04x SMs) | 13 (0.16x SMs) | 26 (0.33x SMs) |
| gate_proj | 8192x2048 | 1024 | 10 (0.12x SMs) | 51 (0.64x SMs) | 102 (1.27x SMs) |
| up_proj | 8192x2048 | 1024 | 10 (0.12x SMs) | 51 (0.64x SMs) | 102 (1.27x SMs) |
| down_proj | 2048x8192 | 1024 | 10 (0.12x SMs) | 51 (0.64x SMs) | 102 (1.27x SMs) |

## Go / no-go (plan, section 5)

| check | value | result |
|---|---|---|
| 1. ceiling: full / dx_only >= 1.25 | 1.708 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.923 | **PASS** |
| 3. H2: throughput at <= 80 tiles < 50% of dense | mean 46.0% over 1-80 tiles (max 80.4% at 76; 64.5% at exactly 80 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.577 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.029 | pass |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.6% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 40.2% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 59.1% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

