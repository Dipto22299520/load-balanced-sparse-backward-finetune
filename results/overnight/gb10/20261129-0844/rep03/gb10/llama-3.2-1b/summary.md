# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.9.3), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0844/rep03/gb10/llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 525.3 | 3,899 | 13.70 | 1.00 | 87% | 215.7 | 12.6 | 112.6 | 110.8 | 5.0 |
| dense_linears | 450.1 | 4,550 | 12.44 | 0.86 | 85% | 193.3 | 12.8 | 74.9 | 97.5 | 4.9 |
| dx_only | 336.9 | 6,078 | 8.09 | 0.64 | 80% | 155.8 | 12.5 | n/a | 97.9 | 5.0 |
| masked 0.01 | 469.5 | 4,362 | 12.44 | 0.89 | 82% | 193.1 | 13.5 | 75.3 | 97.5 | 4.9 |
| masked 0.05 | 463.8 | 4,415 | 12.44 | 0.88 | 82% | 189.9 | 13.2 | 75.2 | 97.4 | 4.8 |
| masked 0.1 | 466.4 | 4,391 | 12.44 | 0.89 | 82% | 191.3 | 13.5 | 75.0 | 97.6 | 4.8 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.559 |
| dW + optimizer share of full step | 0.359 |
| masked 0.01 / full | 0.894 |
| masked 0.05 / full | 0.883 |
| masked 0.1 / full | 0.888 |
| dense_linears / full | 0.857 |
| masked 0.01 / dense_linears | 1.043 |
| masked 0.05 / dense_linears | 1.031 |
| masked 0.1 / dense_linears | 1.036 |
| masked 0.05 / dx_only | 1.377 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.690 ms, 99.6 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0136 | 4.94 | 5.0% |
| 2 | 0.042 | 0.0135 | 9.92 | 10.0% |
| 4 | 0.083 | 0.0156 | 17.26 | 17.3% |
| 8 | 0.167 | 0.0402 | 13.35 | 13.4% |
| 16 | 0.333 | 0.0257 | 41.84 | 42.0% |
| 24 | 0.5 | 0.0912 | 17.66 | 17.7% |
| 32 | 0.667 | 0.0398 | 54.01 | 54.2% |
| 48 | 1.0 | 0.0851 | 37.85 | 38.0% |
| 49 | 1.021 | 0.1037 | 31.71 | 31.8% |
| 96 | 2.0 | 0.2613 | 24.65 | 24.8% |
| 144 | 3.0 | 0.3602 | 26.83 | 26.9% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.559 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.883 | **FAIL** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 35.3% over 1-48 tiles (max 60.3% at 36; 38.0% at exactly 48 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.377 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.031 | pass |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.2% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 29.7% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 23.4% of dense | - |

**Verdict: HOLD: not every go condition holds. Look at the failing checks before moving on.**

> Check 2 fails only against full FT. Full FT also trains the embeddings, LM head, norms and biases. Masked mode freezes them, and PyTorch skips their dW and optimizer work for free. With the same weights trained, masked-5% takes 1.031 x the dense step (row 2b), so the mask itself saves almost nothing.

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

