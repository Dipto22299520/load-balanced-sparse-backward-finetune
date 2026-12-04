# Phase 0 report

- GPU: **NVIDIA GeForce RTX 4080 SUPER** (80 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.8.4), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `cudnn`
- results folder: `results\night\rtx-4080-super\20261204-032429\phase0_llama\rtx-4080-super\20261204-0528\rep03\rtx-4080-super\llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 269.0 | 7,614 | 13.70 | 1.00 | 98% | 150.4 | 8.0 | 58.0 | 47.1 | 0.8 |
| dense_linears | 241.4 | 8,485 | 12.44 | 0.90 | 98% | 140.1 | 8.0 | 45.6 | 42.8 | 0.7 |
| dx_only | 156.9 | 13,049 | 8.09 | 0.58 | 97% | 101.0 | 8.0 | n/a | 43.0 | 0.9 |
| lora r=16 | 184.0 | 11,132 | 8.88 | 0.68 | 97% | 111.6 | 8.1 | 1.7 | 56.2 | 0.7 |
| top_k 4 | 127.4 | 16,079 | 7.48 | 0.47 | 98% | 80.6 | 3.5 | 11.4 | 29.3 | 0.2 |
| masked 0.01 | 247.9 | 8,263 | 12.44 | 0.92 | 98% | 140.0 | 8.0 | 45.7 | 49.4 | 0.8 |
| masked 0.05 | 248.2 | 8,250 | 12.44 | 0.92 | 98% | 140.1 | 8.0 | 45.9 | 49.3 | 0.7 |
| masked 0.1 | 248.1 | 8,256 | 12.44 | 0.92 | 98% | 140.0 | 8.0 | 45.7 | 49.2 | 0.7 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.714 |
| dW + optimizer share of full step | 0.417 |
| lora / dx_only | 1.172 |
| full / lora | 1.462 |
| top_k 4 / full | 0.473 |
| masked 0.01 / full | 0.921 |
| masked 0.05 / full | 0.923 |
| masked 0.1 / full | 0.922 |
| dense_linears / full | 0.897 |
| masked 0.01 / dense_linears | 1.027 |
| masked 0.05 / dense_linears | 1.028 |
| masked 0.1 / dense_linears | 1.028 |
| masked 0.05 / dx_only | 1.582 |

## Wave sweep (M = 2048 tokens, tile 128, 80 SMs)

Dense reference dW 8192x2048: 0.686 ms, 100.1 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.013 | 0.0272 | 2.47 | 2.5% |
| 2 | 0.025 | 0.0286 | 4.69 | 4.7% |
| 4 | 0.05 | 0.0289 | 9.29 | 9.3% |
| 8 | 0.1 | 0.0297 | 18.08 | 18.1% |
| 16 | 0.2 | 0.0368 | 29.14 | 29.1% |
| 32 | 0.4 | 0.0451 | 47.66 | 47.6% |
| 40 | 0.5 | 0.0522 | 51.43 | 51.4% |
| 80 | 1.0 | 0.0655 | 82.02 | 81.9% |
| 81 | 1.012 | 0.0909 | 59.78 | 59.7% |
| 160 | 2.0 | 0.1522 | 70.55 | 70.5% |
| 240 | 3.0 | 0.2458 | 65.54 | 65.5% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.714 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.923 | **PASS** |
| 3. H2: throughput at <= 80 tiles < 50% of dense | mean 47.4% over 1-80 tiles (max 84.8% at 79; 81.9% at exactly 80 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.582 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.028 | pass |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.3% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 38.8% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 56.8% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

