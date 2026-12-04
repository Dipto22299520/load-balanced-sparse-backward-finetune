# Phase 0 report

- GPU: **NVIDIA GeForce RTX 4080 SUPER** (80 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt on
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.8.4), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `cudnn`
- results folder: `results\night\rtx-4080-super\20261204-032429\phase0_llama\rtx-4080-super\20261204-0528\variants\ckpt\rtx-4080-super\llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 309.3 | 6,621 | 10.69 | 1.00 | 98% | 180.6 | 10.0 | 58.0 | 54.3 | 1.1 |
| dense_linears | 282.1 | 7,261 | 9.51 | 0.91 | 98% | 170.6 | 10.0 | 45.6 | 50.0 | 1.2 |
| dx_only | 197.1 | 10,392 | 5.88 | 0.64 | 98% | 131.4 | 10.0 | n/a | 50.2 | 0.8 |
| lora r=16 | 246.2 | 8,318 | 5.95 | 0.80 | 97% | 155.2 | 10.0 | 1.7 | 71.2 | 0.8 |
| top_k 4 | 137.7 | 14,870 | 6.70 | 0.45 | 98% | 88.2 | 4.0 | 11.4 | 31.2 | 0.2 |
| masked 0.01 | 288.6 | 7,096 | 9.51 | 0.93 | 98% | 170.5 | 10.0 | 45.9 | 56.5 | 1.0 |
| masked 0.05 | 288.6 | 7,098 | 9.51 | 0.93 | 98% | 170.3 | 10.1 | 45.8 | 56.5 | 1.0 |
| masked 0.1 | 288.6 | 7,096 | 9.51 | 0.93 | 98% | 170.5 | 10.0 | 45.9 | 56.5 | 1.0 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.569 |
| dW + optimizer share of full step | 0.363 |
| lora / dx_only | 1.249 |
| full / lora | 1.256 |
| top_k 4 / full | 0.445 |
| masked 0.01 / full | 0.933 |
| masked 0.05 / full | 0.933 |
| masked 0.1 / full | 0.933 |
| dense_linears / full | 0.912 |
| masked 0.01 / dense_linears | 1.023 |
| masked 0.05 / dense_linears | 1.023 |
| masked 0.1 / dense_linears | 1.023 |
| masked 0.05 / dx_only | 1.464 |

## Wave sweep (M = 2048 tokens, tile 128, 80 SMs)

Dense reference dW 8192x2048: 0.684 ms, 100.5 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.013 | 0.0276 | 2.43 | 2.4% |
| 2 | 0.025 | 0.0276 | 4.85 | 4.8% |
| 4 | 0.05 | 0.03 | 8.93 | 8.9% |
| 8 | 0.1 | 0.0256 | 20.97 | 20.9% |
| 16 | 0.2 | 0.0351 | 30.59 | 30.4% |
| 32 | 0.4 | 0.041 | 52.43 | 52.2% |
| 40 | 0.5 | 0.0522 | 51.43 | 51.2% |
| 80 | 1.0 | 0.0664 | 80.91 | 80.5% |
| 81 | 1.012 | 0.0891 | 61.02 | 60.7% |
| 160 | 2.0 | 0.1516 | 70.85 | 70.5% |
| 240 | 3.0 | 0.2455 | 65.6 | 65.3% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.569 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.933 | **PASS** |
| 3. H2: throughput at <= 80 tiles < 50% of dense | mean 45.5% over 1-80 tiles (max 80.5% at 80; 80.5% at exactly 80 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.464 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.023 | pass |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 13.5% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 40.0% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 60.3% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

