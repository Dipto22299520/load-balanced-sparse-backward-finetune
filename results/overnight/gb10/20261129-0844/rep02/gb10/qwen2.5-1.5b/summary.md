# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.9.3), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0844/rep02/gb10/qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 638.4 | 3,208 | 18.38 | 1.00 | 86% | 250.2 | 15.6 | 141.3 | 138.9 | 6.4 |
| dense_linears | 571.7 | 3,582 | 17.17 | 0.90 | 86% | 239.1 | 15.4 | 100.5 | 127.6 | 6.3 |
| dx_only | 408.7 | 5,010 | 10.96 | 0.64 | 79% | 174.6 | 15.4 | n/a | 127.1 | 6.4 |
| masked 0.01 | 590.8 | 3,466 | 17.17 | 0.93 | 82% | 233.8 | 15.8 | 101.0 | 127.7 | 6.3 |
| masked 0.05 | 601.4 | 3,406 | 17.17 | 0.94 | 82% | 244.4 | 15.4 | 100.9 | 127.5 | 6.3 |
| masked 0.1 | 610.7 | 3,354 | 17.17 | 0.96 | 82% | 251.8 | 15.3 | 100.8 | 127.5 | 6.2 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.562 |
| dW + optimizer share of full step | 0.360 |
| masked 0.01 / full | 0.925 |
| masked 0.05 / full | 0.942 |
| masked 0.1 / full | 0.957 |
| dense_linears / full | 0.896 |
| masked 0.01 / dense_linears | 1.033 |
| masked 0.05 / dense_linears | 1.052 |
| masked 0.1 / dense_linears | 1.068 |
| masked 0.05 / dx_only | 1.471 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.696 ms, 98.7 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0135 | 4.98 | 5.0% |
| 2 | 0.042 | 0.0134 | 10.03 | 10.2% |
| 4 | 0.083 | 0.0157 | 17.08 | 17.3% |
| 8 | 0.167 | 0.0418 | 12.84 | 13.0% |
| 16 | 0.333 | 0.0269 | 39.9 | 40.4% |
| 24 | 0.5 | 0.091 | 17.7 | 17.9% |
| 32 | 0.667 | 0.0399 | 53.77 | 54.5% |
| 48 | 1.0 | 0.085 | 37.9 | 38.4% |
| 49 | 1.021 | 0.1045 | 31.47 | 31.9% |
| 96 | 2.0 | 0.2559 | 25.18 | 25.5% |
| 144 | 3.0 | 0.3595 | 26.88 | 27.2% |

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
| 2. H1: masked-5% step >= 0.9 x full step | 0.942 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 36.2% over 1-48 tiles (max 62.9% at 37; 38.4% at exactly 48 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.471 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.052 | pass |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 10.6% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 35.7% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 26.6% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

