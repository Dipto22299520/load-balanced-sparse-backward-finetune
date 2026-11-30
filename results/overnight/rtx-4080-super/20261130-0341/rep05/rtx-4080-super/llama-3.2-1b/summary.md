# Phase 0 report

- GPU: **NVIDIA GeForce RTX 4080 SUPER** (80 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.8.4), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `cudnn`
- results folder: `results\overnight\rtx-4080-super\20261130-0341\rep05\rtx-4080-super\llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 268.6 | 7,626 | 13.70 | 1.00 | 100% | 152.7 | 8.1 | 58.3 | 47.2 | 0.9 |
| dense_linears | 244.8 | 8,368 | 12.44 | 0.91 | 103% | 150.9 | 8.6 | 48.6 | 43.2 | 0.7 |
| dx_only | 178.4 | 11,481 | 8.09 | 0.66 | 93% | 112.0 | 8.9 | n/a | 43.5 | 0.9 |
| lora r=16 | 186.3 | 10,992 | 8.88 | 0.69 | 96% | 112.1 | 8.1 | 1.7 | 56.2 | 0.9 |
| top_k 4 | 141.5 | 14,469 | 7.48 | 0.53 | 88% | 80.8 | 3.5 | 11.4 | 29.2 | 0.2 |
| masked 0.01 | 251.8 | 8,134 | 12.44 | 0.94 | 99% | 143.5 | 8.2 | 47.1 | 49.4 | 0.8 |
| masked 0.05 | 252.5 | 8,110 | 12.44 | 0.94 | 100% | 146.2 | 8.4 | 48.4 | 49.5 | 0.8 |
| masked 0.1 | 248.3 | 8,249 | 12.44 | 0.92 | 98% | 140.4 | 8.0 | 45.8 | 49.3 | 0.8 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.505 |
| dW + optimizer share of full step | 0.336 |
| lora / dx_only | 1.044 |
| full / lora | 1.441 |
| top_k 4 / full | 0.527 |
| masked 0.01 / full | 0.938 |
| masked 0.05 / full | 0.940 |
| masked 0.1 / full | 0.924 |
| dense_linears / full | 0.911 |
| masked 0.01 / dense_linears | 1.029 |
| masked 0.05 / dense_linears | 1.032 |
| masked 0.1 / dense_linears | 1.014 |
| masked 0.05 / dx_only | 1.415 |

## Wave sweep (M = 2048 tokens, tile 128, 80 SMs)

Dense reference dW 8192x2048: 0.683 ms, 100.6 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.013 | 0.0264 | 2.54 | 2.5% |
| 2 | 0.025 | 0.0309 | 4.35 | 4.3% |
| 4 | 0.05 | 0.0337 | 7.96 | 7.9% |
| 8 | 0.1 | 0.0327 | 16.43 | 16.3% |
| 16 | 0.2 | 0.0324 | 33.14 | 32.9% |
| 32 | 0.4 | 0.0399 | 53.77 | 53.4% |
| 40 | 0.5 | 0.0481 | 55.78 | 55.4% |
| 80 | 1.0 | 0.0714 | 75.2 | 74.7% |
| 81 | 1.012 | 0.0922 | 58.98 | 58.6% |
| 160 | 2.0 | 0.1555 | 69.03 | 68.6% |
| 240 | 3.0 | 0.2498 | 64.47 | 64.1% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.505 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.940 | **PASS** |
| 3. H2: throughput at <= 80 tiles < 50% of dense | mean 48.6% over 1-80 tiles (max 79.3% at 79; 74.7% at exactly 80 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.415 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.032 | pass |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.4% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 38.4% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 56.5% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

