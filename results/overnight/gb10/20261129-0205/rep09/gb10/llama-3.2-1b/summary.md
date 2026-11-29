# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep09/gb10/llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 505.0 | 4,055 | 13.70 | 1.00 | 86% | 194.2 | 12.9 | 113.5 | 111.2 | 5.0 |
| dx_only | 321.8 | 6,365 | 8.09 | 0.64 | 80% | 141.3 | 12.6 | n/a | 98.1 | 5.0 |
| lora r=16 | 420.1 | 4,876 | 8.88 | 0.83 | 84% | 186.5 | 13.0 | 1.9 | 147.9 | 4.9 |
| top_k 4 | 247.7 | 8,269 | 7.48 | 0.49 | 83% | 109.7 | 4.7 | 22.5 | 66.5 | 1.2 |
| masked 0.01 | 476.0 | 4,303 | 12.44 | 0.94 | 82% | 199.4 | 13.4 | 75.4 | 98.0 | 4.9 |
| masked 0.05 | 458.2 | 4,470 | 12.44 | 0.91 | 82% | 184.6 | 13.1 | 75.7 | 97.8 | 4.9 |
| masked 0.1 | 466.6 | 4,389 | 12.44 | 0.92 | 83% | 195.4 | 13.2 | 75.6 | 97.7 | 4.9 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.570 |
| dW + optimizer share of full step | 0.363 |
| lora / dx_only | 1.306 |
| full / lora | 1.202 |
| top_k 4 / full | 0.490 |
| masked 0.01 / full | 0.942 |
| masked 0.05 / full | 0.907 |
| masked 0.1 / full | 0.924 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.700 ms, 98.2 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0134 | 5.01 | 5.1% |
| 2 | 0.042 | 0.0134 | 9.99 | 10.2% |
| 4 | 0.083 | 0.0156 | 17.23 | 17.5% |
| 8 | 0.167 | 0.042 | 12.8 | 13.0% |
| 16 | 0.333 | 0.0257 | 41.71 | 42.5% |
| 24 | 0.5 | 0.0932 | 17.29 | 17.6% |
| 32 | 0.667 | 0.0398 | 53.92 | 54.9% |
| 48 | 1.0 | 0.0821 | 39.23 | 39.9% |
| 49 | 1.021 | 0.0984 | 33.41 | 34.0% |
| 96 | 2.0 | 0.252 | 25.56 | 26.0% |
| 144 | 3.0 | 0.3575 | 27.03 | 27.5% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.570 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.907 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 35.6% over 1-48 tiles (max 59.9% at 37; 39.9% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.3% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 31.4% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 23.9% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

