# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep06/gb10/llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 523.5 | 3,912 | 13.70 | 1.00 | 86% | 207.6 | 12.8 | 113.7 | 111.1 | 5.0 |
| dx_only | 338.0 | 6,060 | 8.09 | 0.65 | 81% | 157.9 | 12.4 | n/a | 98.4 | 5.0 |
| lora r=16 | 443.9 | 4,614 | 8.88 | 0.85 | 86% | 212.0 | 12.8 | 1.9 | 147.8 | 4.8 |
| top_k 4 | 256.4 | 7,988 | 7.48 | 0.49 | 84% | 120.7 | 4.6 | 22.6 | 66.7 | 1.2 |
| masked 0.01 | 477.8 | 4,286 | 12.44 | 0.91 | 82% | 200.3 | 13.1 | 75.5 | 97.5 | 4.9 |
| masked 0.05 | 479.8 | 4,269 | 12.44 | 0.92 | 83% | 207.0 | 13.3 | 76.0 | 97.5 | 4.8 |
| masked 0.1 | 479.5 | 4,271 | 12.44 | 0.92 | 82% | 202.6 | 13.1 | 75.7 | 97.6 | 4.9 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.549 |
| dW + optimizer share of full step | 0.354 |
| lora / dx_only | 1.313 |
| full / lora | 1.179 |
| top_k 4 / full | 0.490 |
| masked 0.01 / full | 0.913 |
| masked 0.05 / full | 0.917 |
| masked 0.1 / full | 0.916 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.699 ms, 98.3 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0135 | 4.96 | 5.1% |
| 2 | 0.042 | 0.0136 | 9.85 | 10.0% |
| 4 | 0.083 | 0.0156 | 17.26 | 17.6% |
| 8 | 0.167 | 0.0418 | 12.85 | 13.1% |
| 16 | 0.333 | 0.0256 | 41.94 | 42.7% |
| 24 | 0.5 | 0.0912 | 17.66 | 18.0% |
| 32 | 0.667 | 0.04 | 53.62 | 54.6% |
| 48 | 1.0 | 0.0911 | 35.37 | 36.0% |
| 49 | 1.021 | 0.1063 | 30.93 | 31.5% |
| 96 | 2.0 | 0.2479 | 25.99 | 26.4% |
| 144 | 3.0 | 0.3572 | 27.05 | 27.5% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.549 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.917 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 35.9% over 1-48 tiles (max 63.0% at 37; 36.0% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.1% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 29.9% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 24.2% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

