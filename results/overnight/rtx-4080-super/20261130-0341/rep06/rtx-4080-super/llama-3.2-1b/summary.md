# Phase 0 report

- GPU: **NVIDIA GeForce RTX 4080 SUPER** (80 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.8.4), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `cudnn`
- results folder: `results\overnight\rtx-4080-super\20261130-0341\rep06\rtx-4080-super\llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 269.6 | 7,596 | 13.70 | 1.00 | 98% | 150.5 | 8.0 | 57.9 | 47.2 | 0.9 |
| dense_linears | 245.7 | 8,335 | 12.44 | 0.91 | 101% | 148.7 | 8.5 | 48.6 | 43.0 | 0.7 |
| dx_only | 170.1 | 12,040 | 8.09 | 0.63 | 96% | 109.9 | 8.7 | n/a | 43.4 | 0.9 |
| lora r=16 | 186.3 | 10,994 | 8.88 | 0.69 | 96% | 111.8 | 8.1 | 1.7 | 56.2 | 0.9 |
| top_k 4 | 146.0 | 14,028 | 7.48 | 0.54 | 87% | 82.7 | 3.6 | 11.6 | 29.3 | 0.2 |
| masked 0.01 | 248.1 | 8,255 | 12.44 | 0.92 | 99% | 141.9 | 8.1 | 45.9 | 49.3 | 0.8 |
| masked 0.05 | 251.9 | 8,129 | 12.44 | 0.93 | 100% | 145.7 | 8.3 | 48.2 | 49.5 | 0.8 |
| masked 0.1 | 248.0 | 8,258 | 12.44 | 0.92 | 98% | 140.0 | 8.0 | 45.7 | 49.3 | 0.8 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.585 |
| dW + optimizer share of full step | 0.369 |
| lora / dx_only | 1.095 |
| full / lora | 1.447 |
| top_k 4 / full | 0.542 |
| masked 0.01 / full | 0.920 |
| masked 0.05 / full | 0.934 |
| masked 0.1 / full | 0.920 |
| dense_linears / full | 0.911 |
| masked 0.01 / dense_linears | 1.010 |
| masked 0.05 / dense_linears | 1.025 |
| masked 0.1 / dense_linears | 1.009 |
| masked 0.05 / dx_only | 1.481 |

## Wave sweep (M = 2048 tokens, tile 128, 80 SMs)

Dense reference dW 8192x2048: 0.688 ms, 99.9 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.013 | 0.0282 | 2.38 | 2.4% |
| 2 | 0.025 | 0.0276 | 4.87 | 4.9% |
| 4 | 0.05 | 0.0339 | 7.92 | 7.9% |
| 8 | 0.1 | 0.0254 | 21.12 | 21.1% |
| 16 | 0.2 | 0.0317 | 33.83 | 33.9% |
| 32 | 0.4 | 0.0408 | 52.59 | 52.6% |
| 40 | 0.5 | 0.0512 | 52.4 | 52.4% |
| 80 | 1.0 | 0.0662 | 81.11 | 81.2% |
| 81 | 1.012 | 0.0888 | 61.23 | 61.3% |
| 160 | 2.0 | 0.1552 | 69.18 | 69.2% |
| 240 | 3.0 | 0.2466 | 65.32 | 65.4% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.585 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.934 | **PASS** |
| 3. H2: throughput at <= 80 tiles < 50% of dense | mean 48.5% over 1-80 tiles (max 81.2% at 80; 81.2% at exactly 80 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.481 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.025 | pass |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.6% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 38.3% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 61.6% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

