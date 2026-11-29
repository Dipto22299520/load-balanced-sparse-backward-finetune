# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.9.3), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0844/rep02/gb10/llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 501.7 | 4,082 | 13.70 | 1.00 | 86% | 192.0 | 12.7 | 112.7 | 110.7 | 5.0 |
| dense_linears | 456.8 | 4,483 | 12.44 | 0.91 | 84% | 191.6 | 12.7 | 74.8 | 97.4 | 4.9 |
| dx_only | 319.3 | 6,415 | 8.09 | 0.64 | 79% | 137.3 | 12.6 | n/a | 97.9 | 5.0 |
| masked 0.01 | 456.5 | 4,486 | 12.44 | 0.91 | 82% | 186.2 | 13.3 | 75.1 | 97.3 | 4.8 |
| masked 0.05 | 456.9 | 4,483 | 12.44 | 0.91 | 82% | 186.4 | 13.2 | 74.7 | 97.4 | 4.9 |
| masked 0.1 | 474.8 | 4,313 | 12.44 | 0.95 | 82% | 200.4 | 13.3 | 75.0 | 97.2 | 4.9 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.571 |
| dW + optimizer share of full step | 0.364 |
| masked 0.01 / full | 0.910 |
| masked 0.05 / full | 0.911 |
| masked 0.1 / full | 0.946 |
| dense_linears / full | 0.911 |
| masked 0.01 / dense_linears | 0.999 |
| masked 0.05 / dense_linears | 1.000 |
| masked 0.1 / dense_linears | 1.039 |
| masked 0.05 / dx_only | 1.431 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.694 ms, 99.0 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0136 | 4.94 | 5.0% |
| 2 | 0.042 | 0.0135 | 9.95 | 10.1% |
| 4 | 0.083 | 0.0156 | 17.23 | 17.4% |
| 8 | 0.167 | 0.0402 | 13.36 | 13.5% |
| 16 | 0.333 | 0.0268 | 40.06 | 40.5% |
| 24 | 0.5 | 0.093 | 17.32 | 17.5% |
| 32 | 0.667 | 0.0398 | 53.92 | 54.5% |
| 48 | 1.0 | 0.0875 | 36.8 | 37.2% |
| 49 | 1.021 | 0.1057 | 31.11 | 31.4% |
| 96 | 2.0 | 0.252 | 25.57 | 25.8% |
| 144 | 3.0 | 0.3532 | 27.36 | 27.6% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.571 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.911 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 36.1% over 1-48 tiles (max 62.7% at 39; 37.2% at exactly 48 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.431 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.000 | pass |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.2% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 29.6% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 24.3% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

