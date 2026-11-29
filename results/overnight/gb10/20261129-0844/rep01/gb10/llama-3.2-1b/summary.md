# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.9.3), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0844/rep01/gb10/llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 507.9 | 4,032 | 13.70 | 1.00 | 86% | 198.8 | 12.5 | 111.9 | 111.1 | 5.0 |
| dense_linears | 438.1 | 4,675 | 12.44 | 0.86 | 85% | 182.2 | 12.6 | 74.8 | 97.3 | 4.9 |
| dx_only | 319.0 | 6,420 | 8.09 | 0.63 | 80% | 137.3 | 12.8 | n/a | 98.3 | 5.0 |
| masked 0.01 | 458.4 | 4,468 | 12.44 | 0.90 | 82% | 182.7 | 13.0 | 75.2 | 97.6 | 4.9 |
| masked 0.05 | 473.9 | 4,322 | 12.44 | 0.93 | 82% | 199.1 | 13.5 | 75.1 | 97.7 | 4.9 |
| masked 0.1 | 464.2 | 4,412 | 12.44 | 0.91 | 83% | 193.1 | 13.1 | 75.4 | 97.6 | 4.9 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.592 |
| dW + optimizer share of full step | 0.372 |
| masked 0.01 / full | 0.903 |
| masked 0.05 / full | 0.933 |
| masked 0.1 / full | 0.914 |
| dense_linears / full | 0.863 |
| masked 0.01 / dense_linears | 1.046 |
| masked 0.05 / dense_linears | 1.082 |
| masked 0.1 / dense_linears | 1.060 |
| masked 0.05 / dx_only | 1.485 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.693 ms, 99.1 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0136 | 4.93 | 5.0% |
| 2 | 0.042 | 0.0133 | 10.12 | 10.2% |
| 4 | 0.083 | 0.0156 | 17.23 | 17.4% |
| 8 | 0.167 | 0.041 | 13.11 | 13.2% |
| 16 | 0.333 | 0.0257 | 41.81 | 42.2% |
| 24 | 0.5 | 0.0894 | 18.02 | 18.2% |
| 32 | 0.667 | 0.0399 | 53.84 | 54.3% |
| 48 | 1.0 | 0.0872 | 36.95 | 37.3% |
| 49 | 1.021 | 0.1065 | 30.87 | 31.2% |
| 96 | 2.0 | 0.2521 | 25.55 | 25.8% |
| 144 | 3.0 | 0.3663 | 26.38 | 26.6% |

## Tile census (128x128 tiles, 48 SMs)

Active tiles per weight matrix at each density, and that count as a fraction of the SM count.

| weight | shape | tiles | active @ 0.01 | active @ 0.05 | active @ 0.1 |
|---|---|---:|---:|---:|---:|
| q_proj | 2048x2048 | 256 | 3 (0.06x SMs) | 13 (0.27x SMs) | 26 (0.54x SMs) |
| k_proj | 512x2048 | 64 | 1 (0.02x SMs) | 3 (0.06x SMs) | 6 (0.12x SMs) |
| v_proj | 512x2048 | 64 | 1 (0.02x SMs) | 3 (0.06x SMs) | 6 (0.12x SMs) |
| o_proj | 2048x2048 | 256 | 3 (0.06x SMs) | 13 (0.27x SMs) | 26 (0.54x SMs) |
| gate_proj | 8192x2048 | 1024 | 10 (0.21x SMs) | 51 (1.06x SMs) | 102 (2.12x SMs) |
| up_proj | 8192x2048 | 1024 | 10 (0.21x SMs) | 51 (1.06x SMs) | 102 (2.12x SMs) |
| down_proj | 2048x8192 | 1024 | 10 (0.21x SMs) | 51 (1.06x SMs) | 102 (2.12x SMs) |

## Go / no-go (plan, section 5)

| check | value | result |
|---|---|---|
| 1. ceiling: full / dx_only >= 1.25 | 1.592 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.933 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 35.8% over 1-48 tiles (max 62.6% at 37; 37.3% at exactly 48 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.485 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.082 | pass |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.3% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 29.8% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 23.7% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

