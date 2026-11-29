# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.9.3), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0844/rep04/gb10/llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 516.1 | 3,968 | 13.70 | 1.00 | 88% | 212.2 | 12.3 | 112.7 | 110.8 | 5.1 |
| dense_linears | 442.9 | 4,624 | 12.44 | 0.86 | 85% | 185.8 | 12.6 | 75.0 | 97.5 | 4.9 |
| dx_only | 318.9 | 6,423 | 8.09 | 0.62 | 79% | 136.4 | 12.6 | n/a | 97.6 | 5.0 |
| masked 0.01 | 472.8 | 4,332 | 12.44 | 0.92 | 81% | 190.4 | 13.1 | 75.3 | 97.9 | 4.9 |
| masked 0.05 | 485.8 | 4,216 | 12.44 | 0.94 | 84% | 216.2 | 13.0 | 75.1 | 97.7 | 4.9 |
| masked 0.1 | 481.4 | 4,254 | 12.44 | 0.93 | 83% | 207.2 | 13.1 | 75.5 | 97.5 | 4.9 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.619 |
| dW + optimizer share of full step | 0.382 |
| masked 0.01 / full | 0.916 |
| masked 0.05 / full | 0.941 |
| masked 0.1 / full | 0.933 |
| dense_linears / full | 0.858 |
| masked 0.01 / dense_linears | 1.067 |
| masked 0.05 / dense_linears | 1.097 |
| masked 0.1 / dense_linears | 1.087 |
| masked 0.05 / dx_only | 1.523 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.686 ms, 100.2 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0136 | 4.93 | 4.9% |
| 2 | 0.042 | 0.0136 | 9.86 | 9.8% |
| 4 | 0.083 | 0.0156 | 17.23 | 17.2% |
| 8 | 0.167 | 0.0415 | 12.93 | 12.9% |
| 16 | 0.333 | 0.0275 | 39.11 | 39.0% |
| 24 | 0.5 | 0.0916 | 17.58 | 17.6% |
| 32 | 0.667 | 0.0383 | 56.13 | 56.0% |
| 48 | 1.0 | 0.0876 | 36.76 | 36.7% |
| 49 | 1.021 | 0.1076 | 30.55 | 30.5% |
| 96 | 2.0 | 0.2574 | 25.03 | 25.0% |
| 144 | 3.0 | 0.3595 | 26.88 | 26.8% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.619 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.941 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 35.8% over 1-48 tiles (max 62.1% at 37; 36.7% at exactly 48 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.523 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.097 | pass |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.1% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 29.0% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 23.7% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

