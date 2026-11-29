# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.9.3), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0844/rep01/gb10/qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 640.6 | 3,197 | 18.38 | 1.00 | 86% | 249.3 | 15.3 | 141.4 | 138.9 | 6.5 |
| dense_linears | 574.5 | 3,565 | 17.17 | 0.90 | 85% | 239.2 | 15.5 | 100.6 | 127.0 | 6.2 |
| dx_only | 407.1 | 5,031 | 10.96 | 0.64 | 79% | 172.7 | 15.4 | n/a | 127.3 | 6.4 |
| masked 0.01 | 591.9 | 3,460 | 17.17 | 0.92 | 83% | 239.1 | 15.7 | 100.9 | 127.0 | 6.2 |
| masked 0.05 | 591.2 | 3,464 | 17.17 | 0.92 | 82% | 233.7 | 15.3 | 100.9 | 127.1 | 6.2 |
| masked 0.1 | 591.2 | 3,464 | 17.17 | 0.92 | 82% | 236.4 | 15.4 | 101.0 | 127.8 | 6.3 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.573 |
| dW + optimizer share of full step | 0.364 |
| masked 0.01 / full | 0.924 |
| masked 0.05 / full | 0.923 |
| masked 0.1 / full | 0.923 |
| dense_linears / full | 0.897 |
| masked 0.01 / dense_linears | 1.030 |
| masked 0.05 / dense_linears | 1.029 |
| masked 0.1 / dense_linears | 1.029 |
| masked 0.05 / dx_only | 1.452 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.698 ms, 98.4 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0134 | 5.02 | 5.1% |
| 2 | 0.042 | 0.0141 | 9.54 | 9.7% |
| 4 | 0.083 | 0.0156 | 17.15 | 17.4% |
| 8 | 0.167 | 0.0403 | 13.32 | 13.5% |
| 16 | 0.333 | 0.0267 | 40.26 | 40.9% |
| 24 | 0.5 | 0.0926 | 17.39 | 17.7% |
| 32 | 0.667 | 0.0383 | 56.13 | 57.0% |
| 48 | 1.0 | 0.092 | 35.01 | 35.6% |
| 49 | 1.021 | 0.11 | 29.89 | 30.4% |
| 96 | 2.0 | 0.2521 | 25.56 | 26.0% |
| 144 | 3.0 | 0.3573 | 27.04 | 27.5% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.573 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.923 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 35.3% over 1-48 tiles (max 61.2% at 36; 35.6% at exactly 48 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.452 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.029 | pass |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 10.9% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 33.3% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 26.6% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

