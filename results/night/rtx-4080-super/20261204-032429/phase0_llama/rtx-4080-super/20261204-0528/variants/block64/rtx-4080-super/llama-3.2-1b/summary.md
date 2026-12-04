# Phase 0 report

- GPU: **NVIDIA GeForce RTX 4080 SUPER** (80 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.8.4), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `cudnn`
- results folder: `results\night\rtx-4080-super\20261204-032429\phase0_llama\rtx-4080-super\20261204-0528\variants\block64\rtx-4080-super\llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 268.4 | 7,630 | 13.70 | 1.00 | 98% | 150.2 | 8.0 | 57.9 | 47.1 | 0.8 |
| dense_linears | 241.4 | 8,482 | 12.44 | 0.90 | 98% | 140.2 | 8.0 | 45.6 | 42.7 | 0.7 |
| dx_only | 157.8 | 12,980 | 8.09 | 0.59 | 97% | 101.0 | 8.0 | n/a | 43.1 | 0.9 |
| lora r=16 | 183.9 | 11,139 | 8.88 | 0.69 | 97% | 111.7 | 8.0 | 1.7 | 56.3 | 0.7 |
| top_k 4 | 127.4 | 16,071 | 7.48 | 0.47 | 98% | 80.6 | 3.5 | 11.4 | 29.3 | 0.2 |
| masked 0.01 | 248.2 | 8,250 | 12.44 | 0.92 | 98% | 140.3 | 8.0 | 45.8 | 49.3 | 0.7 |
| masked 0.05 | 248.0 | 8,258 | 12.44 | 0.92 | 98% | 140.0 | 8.0 | 45.8 | 49.3 | 0.7 |
| masked 0.1 | 248.2 | 8,250 | 12.44 | 0.92 | 98% | 140.3 | 8.0 | 45.8 | 49.3 | 0.7 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.701 |
| dW + optimizer share of full step | 0.412 |
| lora / dx_only | 1.165 |
| full / lora | 1.460 |
| top_k 4 / full | 0.475 |
| masked 0.01 / full | 0.925 |
| masked 0.05 / full | 0.924 |
| masked 0.1 / full | 0.925 |
| dense_linears / full | 0.900 |
| masked 0.01 / dense_linears | 1.028 |
| masked 0.05 / dense_linears | 1.027 |
| masked 0.1 / dense_linears | 1.028 |
| masked 0.05 / dx_only | 1.572 |

## Wave sweep (M = 2048 tokens, tile 64, 80 SMs)

Dense reference dW 8192x2048: 0.685 ms, 100.3 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.013 | 0.0276 | 0.61 | 0.6% |
| 2 | 0.025 | 0.0284 | 1.18 | 1.2% |
| 4 | 0.05 | 0.0301 | 2.23 | 2.2% |
| 8 | 0.1 | 0.0307 | 4.37 | 4.4% |
| 16 | 0.2 | 0.0308 | 8.71 | 8.7% |
| 32 | 0.4 | 0.0307 | 17.48 | 17.4% |
| 40 | 0.5 | 0.0314 | 21.4 | 21.3% |
| 80 | 1.0 | 0.0285 | 47.13 | 47.0% |
| 81 | 1.012 | 0.0419 | 32.41 | 32.3% |
| 160 | 2.0 | 0.0624 | 42.99 | 42.9% |
| 240 | 3.0 | 0.0911 | 44.18 | 44.1% |

## Tile census (64x64 tiles, 80 SMs)

Active tiles per weight matrix at each density, and that count as a fraction of the SM count.

| weight | shape | tiles | active @ 0.01 | active @ 0.05 | active @ 0.1 |
|---|---|---:|---:|---:|---:|
| q_proj | 2048x2048 | 1024 | 10 (0.12x SMs) | 51 (0.64x SMs) | 102 (1.27x SMs) |
| k_proj | 512x2048 | 256 | 3 (0.04x SMs) | 13 (0.16x SMs) | 26 (0.33x SMs) |
| v_proj | 512x2048 | 256 | 3 (0.04x SMs) | 13 (0.16x SMs) | 26 (0.33x SMs) |
| o_proj | 2048x2048 | 1024 | 10 (0.12x SMs) | 51 (0.64x SMs) | 102 (1.27x SMs) |
| gate_proj | 8192x2048 | 4096 | 41 (0.51x SMs) | 205 (2.56x SMs) | 410 (5.12x SMs) |
| up_proj | 8192x2048 | 4096 | 41 (0.51x SMs) | 205 (2.56x SMs) | 410 (5.12x SMs) |
| down_proj | 2048x8192 | 4096 | 41 (0.51x SMs) | 205 (2.56x SMs) | 410 (5.12x SMs) |

## Go / no-go (plan, section 5)

| check | value | result |
|---|---|---|
| 1. ceiling: full / dx_only >= 1.25 | 1.701 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.924 | **PASS** |
| 3. H2: throughput at <= 80 tiles < 50% of dense | mean 23.3% over 1-80 tiles (max 47.8% at 79; 47.0% at exactly 80 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.572 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.027 | pass |
| info: one launch per weight at density 0.01 (3-41 tiles each) | 11.3% of dense | - |
| info: one launch per weight at density 0.05 (13-205 tiles each) | 31.7% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

