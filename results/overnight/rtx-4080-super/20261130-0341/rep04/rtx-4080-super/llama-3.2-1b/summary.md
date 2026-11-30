# Phase 0 report

- GPU: **NVIDIA GeForce RTX 4080 SUPER** (80 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.8.4), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `cudnn`
- results folder: `results\overnight\rtx-4080-super\20261130-0341\rep04\rtx-4080-super\llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 268.8 | 7,619 | 13.70 | 1.00 | 100% | 154.1 | 8.2 | 58.1 | 47.4 | 0.9 |
| dense_linears | 241.6 | 8,478 | 12.44 | 0.90 | 98% | 140.6 | 8.1 | 45.6 | 42.8 | 0.7 |
| dx_only | 166.4 | 12,311 | 8.09 | 0.62 | 94% | 103.7 | 8.2 | n/a | 43.1 | 0.9 |
| lora r=16 | 185.9 | 11,019 | 8.88 | 0.69 | 96% | 111.9 | 8.1 | 1.7 | 56.2 | 0.9 |
| top_k 4 | 140.7 | 14,555 | 7.48 | 0.52 | 89% | 81.0 | 3.5 | 11.5 | 29.3 | 0.2 |
| masked 0.01 | 248.2 | 8,252 | 12.44 | 0.92 | 98% | 140.2 | 8.0 | 45.8 | 49.3 | 0.8 |
| masked 0.05 | 248.1 | 8,256 | 12.44 | 0.92 | 98% | 140.2 | 8.0 | 45.7 | 49.3 | 0.8 |
| masked 0.1 | 248.0 | 8,260 | 12.44 | 0.92 | 98% | 140.1 | 8.0 | 45.6 | 49.3 | 0.8 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.616 |
| dW + optimizer share of full step | 0.381 |
| lora / dx_only | 1.117 |
| full / lora | 1.446 |
| top_k 4 / full | 0.523 |
| masked 0.01 / full | 0.923 |
| masked 0.05 / full | 0.923 |
| masked 0.1 / full | 0.922 |
| dense_linears / full | 0.899 |
| masked 0.01 / dense_linears | 1.027 |
| masked 0.05 / dense_linears | 1.027 |
| masked 0.1 / dense_linears | 1.026 |
| masked 0.05 / dx_only | 1.491 |

## Wave sweep (M = 2048 tokens, tile 128, 80 SMs)

Dense reference dW 8192x2048: 0.686 ms, 100.2 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.013 | 0.0278 | 2.41 | 2.4% |
| 2 | 0.025 | 0.0276 | 4.86 | 4.8% |
| 4 | 0.05 | 0.031 | 8.66 | 8.6% |
| 8 | 0.1 | 0.03 | 17.89 | 17.9% |
| 16 | 0.2 | 0.0347 | 30.97 | 30.9% |
| 32 | 0.4 | 0.041 | 52.43 | 52.3% |
| 40 | 0.5 | 0.0529 | 50.7 | 50.6% |
| 80 | 1.0 | 0.0663 | 80.97 | 80.8% |
| 81 | 1.012 | 0.088 | 61.78 | 61.7% |
| 160 | 2.0 | 0.156 | 68.84 | 68.7% |
| 240 | 3.0 | 0.2236 | 72.05 | 71.9% |

## Tile census (128x128 tiles, 80 SMs)

Active tiles per weight matrix at each density, and that count as a fraction of the SM count.

| weight | shape | tiles | active @ 0.01 | active @ 0.05 | active @ 0.1 |
|---|---|---:|---:|---:|---:|
| q_proj | 2048x2048 | 256 | 3 (0.04x SMs) | 13 (0.16x SMs) | 26 (0.33x SMs) |
| k_proj | 512x2048 | 64 | 1 (0.01x SMs) | 3 (0.04x SMs) | 6 (0.07x SMs) |
| v_proj | 512x2048 | 64 | 1 (0.01x SMs) | 3 (0.04x SMs) | 6 (0.07x SMs) |
| o_proj | 2048x2048 | 256 | 3 (0.04x SMs) | 13 (0.16x SMs) | 26 (0.33x SMs) |
| gate_proj | 8192x2048 | 1024 | 10 (0.12x SMs) | 51 (0.64x SMs) | 102 (1.27x SMs) |
| up_proj | 8192x2048 | 1024 | 10 (0.12x SMs) | 51 (0.64x SMs) | 102 (1.27x SMs) |
| down_proj | 2048x8192 | 1024 | 10 (0.12x SMs) | 51 (0.64x SMs) | 102 (1.27x SMs) |

## Go / no-go (plan, section 5)

| check | value | result |
|---|---|---|
| 1. ceiling: full / dx_only >= 1.25 | 1.616 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.923 | **PASS** |
| 3. H2: throughput at <= 80 tiles < 50% of dense | mean 48.9% over 1-80 tiles (max 81.1% at 79; 80.8% at exactly 80 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.491 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.027 | pass |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.9% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 40.4% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 57.3% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

