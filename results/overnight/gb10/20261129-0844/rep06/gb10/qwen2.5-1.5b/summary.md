# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.9.3), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0844/rep06/gb10/qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 633.5 | 3,233 | 18.38 | 1.00 | 86% | 245.6 | 15.5 | 141.3 | 138.9 | 6.4 |
| dense_linears | 571.8 | 3,582 | 17.17 | 0.90 | 85% | 237.8 | 15.6 | 100.7 | 127.2 | 6.3 |
| dx_only | 405.5 | 5,050 | 10.96 | 0.64 | 79% | 171.2 | 15.4 | n/a | 127.3 | 6.3 |
| masked 0.01 | 596.0 | 3,436 | 17.17 | 0.94 | 82% | 238.7 | 15.6 | 101.1 | 127.4 | 6.2 |
| masked 0.05 | 592.3 | 3,458 | 17.17 | 0.94 | 82% | 235.9 | 15.6 | 101.1 | 127.1 | 6.3 |
| masked 0.1 | 589.1 | 3,476 | 17.17 | 0.93 | 82% | 232.9 | 15.4 | 101.0 | 127.0 | 6.3 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.562 |
| dW + optimizer share of full step | 0.360 |
| masked 0.01 / full | 0.941 |
| masked 0.05 / full | 0.935 |
| masked 0.1 / full | 0.930 |
| dense_linears / full | 0.903 |
| masked 0.01 / dense_linears | 1.042 |
| masked 0.05 / dense_linears | 1.036 |
| masked 0.1 / dense_linears | 1.030 |
| masked 0.05 / dx_only | 1.461 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.695 ms, 98.9 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0134 | 5.01 | 5.1% |
| 2 | 0.042 | 0.0133 | 10.06 | 10.2% |
| 4 | 0.083 | 0.0156 | 17.19 | 17.4% |
| 8 | 0.167 | 0.0411 | 13.06 | 13.2% |
| 16 | 0.333 | 0.0266 | 40.38 | 40.8% |
| 24 | 0.5 | 0.093 | 17.32 | 17.5% |
| 32 | 0.667 | 0.0399 | 53.88 | 54.5% |
| 48 | 1.0 | 0.0879 | 36.66 | 37.1% |
| 49 | 1.021 | 0.1047 | 31.4 | 31.7% |
| 96 | 2.0 | 0.2563 | 25.14 | 25.4% |
| 144 | 3.0 | 0.3609 | 26.78 | 27.1% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.562 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.935 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 34.9% over 1-48 tiles (max 59.1% at 35; 37.1% at exactly 48 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.461 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.036 | pass |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 10.7% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 33.2% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 26.6% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

