# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.9.3), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0844/rep05/gb10/llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 518.3 | 3,952 | 13.70 | 1.00 | 86% | 206.5 | 12.5 | 112.8 | 110.6 | 5.0 |
| dense_linears | 440.9 | 4,645 | 12.44 | 0.85 | 86% | 188.1 | 12.4 | 74.9 | 97.3 | 4.9 |
| dx_only | 320.4 | 6,393 | 8.09 | 0.62 | 80% | 140.7 | 12.7 | n/a | 98.3 | 5.1 |
| masked 0.01 | 458.7 | 4,464 | 12.44 | 0.89 | 82% | 184.2 | 13.1 | 75.2 | 97.7 | 4.9 |
| masked 0.05 | 465.7 | 4,398 | 12.44 | 0.90 | 82% | 192.2 | 13.2 | 75.3 | 97.8 | 4.8 |
| masked 0.1 | 474.2 | 4,319 | 12.44 | 0.91 | 83% | 203.6 | 13.4 | 75.0 | 96.9 | 4.9 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.618 |
| dW + optimizer share of full step | 0.382 |
| masked 0.01 / full | 0.885 |
| masked 0.05 / full | 0.898 |
| masked 0.1 / full | 0.915 |
| dense_linears / full | 0.851 |
| masked 0.01 / dense_linears | 1.040 |
| masked 0.05 / dense_linears | 1.056 |
| masked 0.1 / dense_linears | 1.075 |
| masked 0.05 / dx_only | 1.454 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.697 ms, 98.6 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0142 | 4.73 | 4.8% |
| 2 | 0.042 | 0.0136 | 9.85 | 10.0% |
| 4 | 0.083 | 0.0156 | 17.17 | 17.4% |
| 8 | 0.167 | 0.0402 | 13.37 | 13.6% |
| 16 | 0.333 | 0.0257 | 41.79 | 42.4% |
| 24 | 0.5 | 0.0912 | 17.67 | 17.9% |
| 32 | 0.667 | 0.0399 | 53.86 | 54.6% |
| 48 | 1.0 | 0.0849 | 37.95 | 38.5% |
| 49 | 1.021 | 0.1035 | 31.78 | 32.2% |
| 96 | 2.0 | 0.2543 | 25.33 | 25.7% |
| 144 | 3.0 | 0.3595 | 26.88 | 27.3% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.618 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.898 | **FAIL** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 36.3% over 1-48 tiles (max 62.8% at 37; 38.5% at exactly 48 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.454 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.056 | pass |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.0% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 30.0% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 24.0% of dense | - |

**Verdict: HOLD: not every go condition holds. Look at the failing checks before moving on.**

> Check 2 fails only against full FT. Full FT also trains the embeddings, LM head, norms and biases. Masked mode freezes them, and PyTorch skips their dW and optimizer work for free. With the same weights trained, masked-5% takes 1.056 x the dense step (row 2b), so the mask itself saves almost nothing.

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

