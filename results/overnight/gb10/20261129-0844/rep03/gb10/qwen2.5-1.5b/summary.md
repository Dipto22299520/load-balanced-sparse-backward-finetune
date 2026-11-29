# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.9.3), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0844/rep03/gb10/qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 648.2 | 3,160 | 18.38 | 1.00 | 87% | 261.1 | 15.7 | 141.4 | 139.3 | 6.5 |
| dense_linears | 571.8 | 3,582 | 17.17 | 0.88 | 85% | 237.4 | 15.8 | 100.9 | 126.9 | 6.2 |
| dx_only | 404.4 | 5,064 | 10.96 | 0.62 | 79% | 171.0 | 15.5 | n/a | 127.1 | 6.4 |
| masked 0.01 | 605.9 | 3,380 | 17.17 | 0.93 | 82% | 249.2 | 15.6 | 100.8 | 127.0 | 6.3 |
| masked 0.05 | 594.0 | 3,448 | 17.17 | 0.92 | 82% | 234.9 | 15.4 | 101.0 | 127.3 | 6.3 |
| masked 0.1 | 603.9 | 3,391 | 17.17 | 0.93 | 82% | 242.8 | 15.8 | 101.0 | 127.5 | 6.2 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.603 |
| dW + optimizer share of full step | 0.376 |
| masked 0.01 / full | 0.935 |
| masked 0.05 / full | 0.916 |
| masked 0.1 / full | 0.932 |
| dense_linears / full | 0.882 |
| masked 0.01 / dense_linears | 1.060 |
| masked 0.05 / dense_linears | 1.039 |
| masked 0.1 / dense_linears | 1.056 |
| masked 0.05 / dx_only | 1.469 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.687 ms, 100.0 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0133 | 5.03 | 5.0% |
| 2 | 0.042 | 0.0134 | 9.99 | 10.0% |
| 4 | 0.083 | 0.0155 | 17.3 | 17.3% |
| 8 | 0.167 | 0.0402 | 13.37 | 13.4% |
| 16 | 0.333 | 0.0256 | 41.94 | 41.9% |
| 24 | 0.5 | 0.0912 | 17.67 | 17.7% |
| 32 | 0.667 | 0.0401 | 53.54 | 53.5% |
| 48 | 1.0 | 0.0888 | 36.26 | 36.3% |
| 49 | 1.021 | 0.1077 | 30.54 | 30.5% |
| 96 | 2.0 | 0.255 | 25.27 | 25.3% |
| 144 | 3.0 | 0.3616 | 26.72 | 26.7% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.603 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.916 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 35.4% over 1-48 tiles (max 61.9% at 37; 36.3% at exactly 48 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.469 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.039 | pass |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 10.8% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 34.8% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 26.0% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

