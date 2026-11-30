# Phase 0 report

- GPU: **NVIDIA GeForce RTX 4080 SUPER** (80 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.8.4), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `cudnn`
- results folder: `results\overnight\rtx-4080-super\20261130-0341\rep02\rtx-4080-super\llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 267.6 | 7,655 | 13.70 | 1.00 | 99% | 150.2 | 8.0 | 57.8 | 47.2 | 0.7 |
| dense_linears | 240.2 | 8,526 | 12.44 | 0.90 | 99% | 140.7 | 8.0 | 45.5 | 42.7 | 0.6 |
| dx_only | 156.2 | 13,113 | 8.09 | 0.58 | 98% | 101.1 | 8.1 | n/a | 43.1 | 0.8 |
| lora r=16 | 182.6 | 11,216 | 8.88 | 0.68 | 98% | 111.6 | 8.0 | 1.7 | 56.3 | 0.7 |
| top_k 4 | 127.1 | 16,118 | 7.48 | 0.47 | 99% | 81.0 | 3.5 | 11.4 | 29.4 | 0.2 |
| masked 0.01 | 256.5 | 7,986 | 12.44 | 0.96 | 97% | 142.0 | 8.1 | 46.8 | 50.5 | 0.7 |
| masked 0.05 | 247.4 | 8,279 | 12.44 | 0.92 | 98% | 140.1 | 8.0 | 45.7 | 49.3 | 0.7 |
| masked 0.1 | 249.1 | 8,223 | 12.44 | 0.93 | 101% | 144.7 | 8.0 | 46.8 | 51.5 | 0.9 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.713 |
| dW + optimizer share of full step | 0.416 |
| lora / dx_only | 1.169 |
| full / lora | 1.465 |
| top_k 4 / full | 0.475 |
| masked 0.01 / full | 0.959 |
| masked 0.05 / full | 0.925 |
| masked 0.1 / full | 0.931 |
| dense_linears / full | 0.898 |
| masked 0.01 / dense_linears | 1.068 |
| masked 0.05 / dense_linears | 1.030 |
| masked 0.1 / dense_linears | 1.037 |
| masked 0.05 / dx_only | 1.584 |

## Wave sweep (M = 2048 tokens, tile 128, 80 SMs)

Dense reference dW 8192x2048: 0.683 ms, 100.6 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.013 | 0.0268 | 2.51 | 2.5% |
| 2 | 0.025 | 0.0361 | 3.72 | 3.7% |
| 4 | 0.05 | 0.0297 | 9.04 | 9.0% |
| 8 | 0.1 | 0.0295 | 18.21 | 18.1% |
| 16 | 0.2 | 0.0369 | 29.13 | 29.0% |
| 32 | 0.4 | 0.0408 | 52.7 | 52.4% |
| 40 | 0.5 | 0.0496 | 54.07 | 53.7% |
| 80 | 1.0 | 0.0635 | 84.56 | 84.1% |
| 81 | 1.012 | 0.0868 | 62.61 | 62.2% |
| 160 | 2.0 | 0.1555 | 69.05 | 68.6% |
| 240 | 3.0 | 0.2212 | 72.82 | 72.4% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.713 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.925 | **PASS** |
| 3. H2: throughput at <= 80 tiles < 50% of dense | mean 49.7% over 1-80 tiles (max 84.4% at 79; 84.1% at exactly 80 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.584 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.030 | pass |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 13.5% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 41.5% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 61.8% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

