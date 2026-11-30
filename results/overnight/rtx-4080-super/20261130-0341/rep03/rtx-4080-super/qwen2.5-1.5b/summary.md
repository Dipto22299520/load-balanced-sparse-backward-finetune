# Phase 0 report

- GPU: **NVIDIA GeForce RTX 4080 SUPER** (80 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 1 x seq 1024 (1024 tokens) | bf16 | grad-ckpt on
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.8.4), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `cudnn`
- results folder: `results\overnight\rtx-4080-super\20261130-0341\rep03\rtx-4080-super\qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 434.6 | 2,356 | 12.68 | 1.00 | 53% | 111.5 | 7.4 | 72.5 | 37.2 | 0.6 |
| dense_linears | 299.7 | 3,416 | 10.58 | 0.69 | 114% | 180.2 | 12.4 | 110.3 | 38.9 | 0.7 |
| dx_only | 174.7 | 5,862 | 5.01 | 0.40 | 118% | 151.3 | 13.9 | n/a | 40.2 | 0.7 |
| lora r=16 | 319.9 | 3,200 | 5.12 | 0.74 | 103% | 247.6 | 17.3 | 6.4 | 56.2 | 0.8 |
| top_k 4 | 104.8 | 9,767 | 5.64 | 0.24 | 96% | 64.6 | 3.3 | 12.7 | 20.0 | 0.1 |
| masked 0.01 | 303.0 | 3,379 | 10.57 | 0.70 | 117% | 184.3 | 12.8 | 107.5 | 50.3 | 0.7 |
| masked 0.05 | 308.2 | 3,323 | 10.57 | 0.71 | 116% | 182.9 | 12.6 | 109.7 | 50.0 | 0.7 |
| masked 0.1 | 305.3 | 3,354 | 10.57 | 0.70 | 118% | 185.1 | 12.8 | 111.4 | 50.3 | 0.7 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

> **WARNING: noisy timings.** The slowest timed step was much slower than the median in: dense_linears (1.6x), dx_only (1.7x), masked 0.01 (1.6x), masked 0.05 (1.7x), masked 0.1 (1.7x). Usual causes: another process on the GPU, thermal throttling, or memory spilling into system RAM. Re-run those modes on an idle GPU.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 2.488 |
| dW + optimizer share of full step | 0.598 |
| lora / dx_only | 1.831 |
| full / lora | 1.358 |
| top_k 4 / full | 0.241 |
| masked 0.01 / full | 0.697 |
| masked 0.05 / full | 0.709 |
| masked 0.1 / full | 0.702 |
| dense_linears / full | 0.690 |
| masked 0.01 / dense_linears | 1.011 |
| masked 0.05 / dense_linears | 1.028 |
| masked 0.1 / dense_linears | 1.018 |
| masked 0.05 / dx_only | 1.764 |

## Wave sweep (M = 1024 tokens, tile 128, 80 SMs)

Dense reference dW 8192x2048: 0.354 ms, 97.0 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.013 | 0.0266 | 1.26 | 1.3% |
| 2 | 0.025 | 0.0272 | 2.46 | 2.5% |
| 4 | 0.05 | 0.0205 | 6.55 | 6.8% |
| 8 | 0.1 | 0.0205 | 13.11 | 13.5% |
| 16 | 0.2 | 0.0208 | 25.81 | 26.6% |
| 32 | 0.4 | 0.0277 | 38.7 | 39.9% |
| 40 | 0.5 | 0.0399 | 33.65 | 34.7% |
| 80 | 1.0 | 0.041 | 65.54 | 67.5% |
| 81 | 1.012 | 0.0676 | 40.22 | 41.4% |
| 160 | 2.0 | 0.0674 | 79.61 | 82.1% |
| 240 | 3.0 | 0.0952 | 84.56 | 87.2% |

## Tile census (128x128 tiles, 80 SMs)

Active tiles per weight matrix at each density, and that count as a fraction of the SM count.

| weight | shape | tiles | active @ 0.01 | active @ 0.05 | active @ 0.1 |
|---|---|---:|---:|---:|---:|
| q_proj | 1536x1536 | 144 | 1 (0.01x SMs) | 7 (0.09x SMs) | 14 (0.17x SMs) |
| k_proj | 256x1536 | 24 | 1 (0.01x SMs) | 1 (0.01x SMs) | 2 (0.03x SMs) |
| v_proj | 256x1536 | 24 | 1 (0.01x SMs) | 1 (0.01x SMs) | 2 (0.03x SMs) |
| o_proj | 1536x1536 | 144 | 1 (0.01x SMs) | 7 (0.09x SMs) | 14 (0.17x SMs) |
| gate_proj | 8960x1536 | 840 | 8 (0.1x SMs) | 42 (0.53x SMs) | 84 (1.05x SMs) |
| up_proj | 8960x1536 | 840 | 8 (0.1x SMs) | 42 (0.53x SMs) | 84 (1.05x SMs) |
| down_proj | 1536x8960 | 840 | 8 (0.1x SMs) | 42 (0.53x SMs) | 84 (1.05x SMs) |

## Go / no-go (plan, section 5)

| check | value | result |
|---|---|---|
| 1. ceiling: full / dx_only >= 1.25 | 2.488 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.709 | **FAIL** |
| 3. H2: throughput at <= 80 tiles < 50% of dense | mean 38.5% over 1-80 tiles (max 67.5% at 80; 67.5% at exactly 80 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.764 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.028 | pass |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 5.8% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 22.6% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 33.3% of dense | - |

**Verdict: HOLD: not every go condition holds. Look at the failing checks before moving on.**

> Check 2 fails only against full FT. Full FT also trains the embeddings, LM head, norms and biases. Masked mode freezes them, and PyTorch skips their dW and optimizer work for free. With the same weights trained, masked-5% takes 1.028 x the dense step (row 2b), so the mask itself saves almost nothing.

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

