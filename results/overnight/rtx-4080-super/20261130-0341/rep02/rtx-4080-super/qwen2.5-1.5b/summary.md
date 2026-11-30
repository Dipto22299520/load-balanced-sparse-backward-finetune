# Phase 0 report

- GPU: **NVIDIA GeForce RTX 4080 SUPER** (80 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 1 x seq 1024 (1024 tokens) | bf16 | grad-ckpt on
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.8.4), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `cudnn`
- results folder: `results\overnight\rtx-4080-super\20261130-0341\rep02\rtx-4080-super\qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 245.9 | 4,164 | 12.68 | 1.00 | 94% | 112.9 | 7.4 | 72.8 | 37.7 | 0.6 |
| dense_linears | 223.2 | 4,587 | 10.58 | 0.91 | 95% | 108.2 | 7.4 | 61.9 | 33.3 | 0.5 |
| dx_only | 133.8 | 7,653 | 5.01 | 0.54 | 91% | 80.9 | 7.4 | n/a | 32.6 | 0.5 |
| lora r=16 | 332.2 | 3,082 | 5.12 | 1.35 | 47% | 103.2 | 7.3 | 2.7 | 41.4 | 0.5 |
| top_k 4 | 87.3 | 11,723 | 5.64 | 0.36 | 87% | 45.6 | 2.4 | 8.8 | 18.7 | 0.1 |
| masked 0.01 | 255.9 | 4,001 | 10.57 | 1.04 | 86% | 107.1 | 7.3 | 61.3 | 42.7 | 0.5 |
| masked 0.05 | 256.0 | 4,000 | 10.57 | 1.04 | 86% | 107.1 | 7.4 | 61.4 | 43.0 | 0.5 |
| masked 0.1 | 255.3 | 4,012 | 10.57 | 1.04 | 86% | 107.0 | 7.4 | 61.3 | 42.7 | 0.5 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.838 |
| dW + optimizer share of full step | 0.456 |
| lora / dx_only | 2.483 |
| full / lora | 0.740 |
| top_k 4 / full | 0.355 |
| masked 0.01 / full | 1.041 |
| masked 0.05 / full | 1.041 |
| masked 0.1 / full | 1.038 |
| dense_linears / full | 0.908 |
| masked 0.01 / dense_linears | 1.146 |
| masked 0.05 / dense_linears | 1.147 |
| masked 0.1 / dense_linears | 1.144 |
| masked 0.05 / dx_only | 1.913 |

## Wave sweep (M = 1024 tokens, tile 128, 80 SMs)

Dense reference dW 8192x2048: 0.353 ms, 97.3 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.013 | 0.0267 | 1.26 | 1.3% |
| 2 | 0.025 | 0.028 | 2.39 | 2.5% |
| 4 | 0.05 | 0.0205 | 6.55 | 6.7% |
| 8 | 0.1 | 0.0205 | 13.11 | 13.5% |
| 16 | 0.2 | 0.0205 | 26.21 | 27.0% |
| 32 | 0.4 | 0.0296 | 36.29 | 37.3% |
| 40 | 0.5 | 0.0389 | 34.49 | 35.5% |
| 80 | 1.0 | 0.0409 | 65.61 | 67.5% |
| 81 | 1.012 | 0.0666 | 40.83 | 42.0% |
| 160 | 2.0 | 0.0656 | 81.88 | 84.2% |
| 240 | 3.0 | 0.0932 | 86.42 | 88.9% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.838 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 1.041 | **PASS** |
| 3. H2: throughput at <= 80 tiles < 50% of dense | mean 39.1% over 1-80 tiles (max 67.5% at 80; 67.5% at exactly 80 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.913 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.147 | pass |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 5.7% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 22.8% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 33.0% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

