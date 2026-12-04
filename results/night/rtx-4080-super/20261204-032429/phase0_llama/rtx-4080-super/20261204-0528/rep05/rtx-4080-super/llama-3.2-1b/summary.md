# Phase 0 report

- GPU: **NVIDIA GeForce RTX 4080 SUPER** (80 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.8.4), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `cudnn`
- results folder: `results\night\rtx-4080-super\20261204-032429\phase0_llama\rtx-4080-super\20261204-0528\rep05\rtx-4080-super\llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 268.6 | 7,623 | 13.70 | 1.00 | 98% | 150.6 | 8.0 | 58.0 | 47.1 | 0.8 |
| dense_linears | 241.2 | 8,489 | 12.44 | 0.90 | 98% | 140.1 | 8.0 | 45.5 | 42.7 | 0.7 |
| dx_only | 157.1 | 13,039 | 8.09 | 0.58 | 97% | 101.1 | 8.0 | n/a | 43.0 | 0.9 |
| lora r=16 | 184.1 | 11,126 | 8.88 | 0.69 | 97% | 111.8 | 8.0 | 1.7 | 56.3 | 0.7 |
| top_k 4 | 127.3 | 16,087 | 7.48 | 0.47 | 98% | 80.6 | 3.5 | 11.4 | 29.3 | 0.2 |
| masked 0.01 | 248.1 | 8,256 | 12.44 | 0.92 | 98% | 140.0 | 8.0 | 45.8 | 49.2 | 0.7 |
| masked 0.05 | 248.2 | 8,250 | 12.44 | 0.92 | 98% | 140.2 | 8.0 | 45.8 | 49.2 | 0.7 |
| masked 0.1 | 248.0 | 8,258 | 12.44 | 0.92 | 98% | 140.0 | 8.0 | 45.7 | 49.3 | 0.7 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.710 |
| dW + optimizer share of full step | 0.415 |
| lora / dx_only | 1.172 |
| full / lora | 1.459 |
| top_k 4 / full | 0.474 |
| masked 0.01 / full | 0.923 |
| masked 0.05 / full | 0.924 |
| masked 0.1 / full | 0.923 |
| dense_linears / full | 0.898 |
| masked 0.01 / dense_linears | 1.028 |
| masked 0.05 / dense_linears | 1.029 |
| masked 0.1 / dense_linears | 1.028 |
| masked 0.05 / dx_only | 1.580 |

## Wave sweep (M = 2048 tokens, tile 128, 80 SMs)

Dense reference dW 8192x2048: 0.684 ms, 100.5 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.013 | 0.0277 | 2.43 | 2.4% |
| 2 | 0.025 | 0.0279 | 4.8 | 4.8% |
| 4 | 0.05 | 0.0299 | 8.99 | 8.9% |
| 8 | 0.1 | 0.0389 | 13.8 | 13.7% |
| 16 | 0.2 | 0.0324 | 33.09 | 32.9% |
| 32 | 0.4 | 0.0407 | 52.74 | 52.5% |
| 40 | 0.5 | 0.0526 | 50.99 | 50.7% |
| 80 | 1.0 | 0.0672 | 79.91 | 79.5% |
| 81 | 1.012 | 0.0932 | 58.33 | 58.0% |
| 160 | 2.0 | 0.1526 | 70.37 | 70.0% |
| 240 | 3.0 | 0.2456 | 65.58 | 65.3% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.710 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.924 | **PASS** |
| 3. H2: throughput at <= 80 tiles < 50% of dense | mean 47.6% over 1-80 tiles (max 79.5% at 80; 79.5% at exactly 80 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.580 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.029 | pass |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 13.0% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 38.4% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 60.6% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

