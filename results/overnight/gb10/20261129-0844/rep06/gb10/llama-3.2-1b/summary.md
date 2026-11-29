# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.9.3), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0844/rep06/gb10/llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 521.3 | 3,929 | 13.70 | 1.00 | 87% | 213.3 | 13.1 | 112.5 | 110.9 | 5.0 |
| dense_linears | 441.7 | 4,637 | 12.44 | 0.85 | 85% | 183.8 | 13.0 | 74.9 | 97.3 | 4.9 |
| dx_only | 319.1 | 6,417 | 8.09 | 0.61 | 79% | 135.9 | 12.8 | n/a | 97.8 | 5.0 |
| masked 0.01 | 462.8 | 4,425 | 12.44 | 0.89 | 83% | 193.0 | 13.0 | 75.3 | 97.6 | 4.9 |
| masked 0.05 | 456.1 | 4,491 | 12.44 | 0.87 | 82% | 184.0 | 13.3 | 74.7 | 97.4 | 4.8 |
| masked 0.1 | 476.9 | 4,295 | 12.44 | 0.91 | 82% | 200.2 | 13.4 | 75.5 | 97.9 | 4.9 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.633 |
| dW + optimizer share of full step | 0.388 |
| masked 0.01 / full | 0.888 |
| masked 0.05 / full | 0.875 |
| masked 0.1 / full | 0.915 |
| dense_linears / full | 0.847 |
| masked 0.01 / dense_linears | 1.048 |
| masked 0.05 / dense_linears | 1.033 |
| masked 0.1 / dense_linears | 1.080 |
| masked 0.05 / dx_only | 1.429 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.694 ms, 99.0 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0136 | 4.93 | 5.0% |
| 2 | 0.042 | 0.0134 | 9.99 | 10.1% |
| 4 | 0.083 | 0.0156 | 17.21 | 17.4% |
| 8 | 0.167 | 0.0418 | 12.84 | 13.0% |
| 16 | 0.333 | 0.026 | 41.22 | 41.6% |
| 24 | 0.5 | 0.0911 | 17.68 | 17.9% |
| 32 | 0.667 | 0.0392 | 54.74 | 55.3% |
| 48 | 1.0 | 0.0871 | 36.99 | 37.4% |
| 49 | 1.021 | 0.1068 | 30.8 | 31.1% |
| 96 | 2.0 | 0.2561 | 25.15 | 25.4% |
| 144 | 3.0 | 0.3615 | 26.73 | 27.0% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.633 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.875 | **FAIL** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 36.4% over 1-48 tiles (max 62.8% at 37; 37.4% at exactly 48 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.429 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.033 | pass |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.3% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 29.3% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 23.7% of dense | - |

**Verdict: HOLD: not every go condition holds. Look at the failing checks before moving on.**

> Check 2 fails only against full FT. Full FT also trains the embeddings, LM head, norms and biases. Masked mode freezes them, and PyTorch skips their dW and optimizer work for free. With the same weights trained, masked-5% takes 1.033 x the dense step (row 2b), so the mask itself saves almost nothing.

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

