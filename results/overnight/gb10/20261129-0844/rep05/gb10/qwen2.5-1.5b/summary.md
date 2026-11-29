# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.9.3), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0844/rep05/gb10/qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 648.4 | 3,158 | 18.38 | 1.00 | 86% | 254.9 | 15.6 | 141.5 | 139.1 | 6.5 |
| dense_linears | 568.1 | 3,605 | 17.17 | 0.88 | 85% | 234.3 | 15.7 | 100.8 | 127.3 | 6.3 |
| dx_only | 407.9 | 5,020 | 10.96 | 0.63 | 80% | 175.7 | 15.3 | n/a | 127.4 | 6.4 |
| masked 0.01 | 592.1 | 3,459 | 17.17 | 0.91 | 82% | 234.3 | 15.4 | 100.8 | 127.4 | 6.2 |
| masked 0.05 | 595.2 | 3,441 | 17.17 | 0.92 | 82% | 236.9 | 15.6 | 101.0 | 127.2 | 6.3 |
| masked 0.1 | 605.0 | 3,385 | 17.17 | 0.93 | 82% | 245.7 | 15.7 | 100.7 | 127.5 | 6.3 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.589 |
| dW + optimizer share of full step | 0.371 |
| masked 0.01 / full | 0.913 |
| masked 0.05 / full | 0.918 |
| masked 0.1 / full | 0.933 |
| dense_linears / full | 0.876 |
| masked 0.01 / dense_linears | 1.042 |
| masked 0.05 / dense_linears | 1.048 |
| masked 0.1 / dense_linears | 1.065 |
| masked 0.05 / dx_only | 1.459 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.693 ms, 99.1 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0134 | 5.01 | 5.1% |
| 2 | 0.042 | 0.0135 | 9.96 | 10.1% |
| 4 | 0.083 | 0.0156 | 17.17 | 17.3% |
| 8 | 0.167 | 0.0414 | 12.97 | 13.1% |
| 16 | 0.333 | 0.0266 | 40.35 | 40.7% |
| 24 | 0.5 | 0.0932 | 17.27 | 17.4% |
| 32 | 0.667 | 0.0401 | 53.6 | 54.1% |
| 48 | 1.0 | 0.0842 | 38.27 | 38.6% |
| 49 | 1.021 | 0.1006 | 32.68 | 33.0% |
| 96 | 2.0 | 0.2542 | 25.34 | 25.6% |
| 144 | 3.0 | 0.3594 | 26.89 | 27.1% |

## Tile census (128x128 tiles, 48 SMs)

Active tiles per weight matrix at each density, and that count as a fraction of the SM count.

| weight | shape | tiles | active @ 0.01 | active @ 0.05 | active @ 0.1 |
|---|---|---:|---:|---:|---:|
| q_proj | 1536x1536 | 144 | 1 (0.02x SMs) | 7 (0.15x SMs) | 14 (0.29x SMs) |
| k_proj | 256x1536 | 24 | 1 (0.02x SMs) | 1 (0.02x SMs) | 2 (0.04x SMs) |
| v_proj | 256x1536 | 24 | 1 (0.02x SMs) | 1 (0.02x SMs) | 2 (0.04x SMs) |
| o_proj | 1536x1536 | 144 | 1 (0.02x SMs) | 7 (0.15x SMs) | 14 (0.29x SMs) |
| gate_proj | 8960x1536 | 840 | 8 (0.17x SMs) | 42 (0.88x SMs) | 84 (1.75x SMs) |
| up_proj | 8960x1536 | 840 | 8 (0.17x SMs) | 42 (0.88x SMs) | 84 (1.75x SMs) |
| down_proj | 1536x8960 | 840 | 8 (0.17x SMs) | 42 (0.88x SMs) | 84 (1.75x SMs) |

## Go / no-go (plan, section 5)

| check | value | result |
|---|---|---|
| 1. ceiling: full / dx_only >= 1.25 | 1.589 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.918 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 34.4% over 1-48 tiles (max 55.7% at 33; 38.6% at exactly 48 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.459 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.048 | pass |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 10.7% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 33.5% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 26.6% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

