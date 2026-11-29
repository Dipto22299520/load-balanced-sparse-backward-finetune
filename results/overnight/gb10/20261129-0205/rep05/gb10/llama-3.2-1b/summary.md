# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep05/gb10/llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 532.4 | 3,846 | 13.70 | 1.00 | 88% | 228.4 | 12.7 | 113.4 | 110.8 | 5.0 |
| dx_only | 351.8 | 5,822 | 8.09 | 0.66 | 80% | 166.8 | 12.8 | n/a | 98.3 | 5.0 |
| lora r=16 | 434.9 | 4,710 | 8.88 | 0.82 | 85% | 203.4 | 12.8 | 2.0 | 147.8 | 4.8 |
| top_k 4 | 270.3 | 7,578 | 7.48 | 0.51 | 84% | 132.0 | 4.7 | 22.6 | 66.0 | 1.2 |
| masked 0.01 | 475.1 | 4,311 | 12.44 | 0.89 | 83% | 202.0 | 13.2 | 75.6 | 97.5 | 4.8 |
| masked 0.05 | 457.7 | 4,475 | 12.44 | 0.86 | 82% | 183.9 | 13.1 | 75.5 | 97.1 | 4.9 |
| masked 0.1 | 488.0 | 4,196 | 12.44 | 0.92 | 83% | 214.7 | 13.2 | 75.8 | 97.7 | 4.9 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.514 |
| dW + optimizer share of full step | 0.339 |
| lora / dx_only | 1.236 |
| full / lora | 1.224 |
| top_k 4 / full | 0.508 |
| masked 0.01 / full | 0.892 |
| masked 0.05 / full | 0.860 |
| masked 0.1 / full | 0.917 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.696 ms, 98.7 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0138 | 4.87 | 4.9% |
| 2 | 0.042 | 0.0136 | 9.9 | 10.0% |
| 4 | 0.083 | 0.0156 | 17.23 | 17.4% |
| 8 | 0.167 | 0.0422 | 12.72 | 12.9% |
| 16 | 0.333 | 0.0258 | 41.6 | 42.1% |
| 24 | 0.5 | 0.0912 | 17.66 | 17.9% |
| 32 | 0.667 | 0.04 | 53.73 | 54.4% |
| 48 | 1.0 | 0.0901 | 35.73 | 36.2% |
| 49 | 1.021 | 0.1066 | 30.85 | 31.2% |
| 96 | 2.0 | 0.2551 | 25.25 | 25.6% |
| 144 | 3.0 | 0.3592 | 26.9 | 27.2% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.514 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.860 | **FAIL** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 35.5% over 1-48 tiles (max 61.4% at 37; 36.2% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.2% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 29.6% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 23.7% of dense | - |

**Verdict: HOLD: not every go condition holds. Look at the failing checks before moving on.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

