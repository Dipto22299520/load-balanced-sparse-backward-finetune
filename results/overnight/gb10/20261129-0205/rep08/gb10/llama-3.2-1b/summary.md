# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep08/gb10/llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 540.6 | 3,788 | 13.70 | 1.00 | 88% | 233.8 | 12.7 | 113.6 | 111.0 | 5.0 |
| dx_only | 341.5 | 5,997 | 8.09 | 0.63 | 81% | 160.2 | 12.7 | n/a | 98.3 | 5.0 |
| lora r=16 | 437.4 | 4,682 | 8.88 | 0.81 | 85% | 202.3 | 12.8 | 1.9 | 148.1 | 4.8 |
| top_k 4 | 260.2 | 7,870 | 7.48 | 0.48 | 86% | 127.9 | 4.9 | 22.6 | 66.3 | 1.3 |
| masked 0.01 | 459.0 | 4,462 | 12.44 | 0.85 | 82% | 187.5 | 13.0 | 75.5 | 97.7 | 4.8 |
| masked 0.05 | 458.2 | 4,469 | 12.44 | 0.85 | 82% | 182.8 | 13.3 | 75.7 | 97.3 | 4.9 |
| masked 0.1 | 458.4 | 4,468 | 12.44 | 0.85 | 82% | 182.8 | 13.2 | 75.6 | 97.7 | 4.9 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.583 |
| dW + optimizer share of full step | 0.368 |
| lora / dx_only | 1.281 |
| full / lora | 1.236 |
| top_k 4 / full | 0.481 |
| masked 0.01 / full | 0.849 |
| masked 0.05 / full | 0.848 |
| masked 0.1 / full | 0.848 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.697 ms, 98.6 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0138 | 4.88 | 4.9% |
| 2 | 0.042 | 0.0136 | 9.89 | 10.0% |
| 4 | 0.083 | 0.0155 | 17.28 | 17.5% |
| 8 | 0.167 | 0.0418 | 12.83 | 13.0% |
| 16 | 0.333 | 0.0258 | 41.68 | 42.3% |
| 24 | 0.5 | 0.0912 | 17.66 | 17.9% |
| 32 | 0.667 | 0.04 | 53.75 | 54.5% |
| 48 | 1.0 | 0.0881 | 36.55 | 37.1% |
| 49 | 1.021 | 0.1057 | 31.12 | 31.6% |
| 96 | 2.0 | 0.256 | 25.16 | 25.5% |
| 144 | 3.0 | 0.3656 | 26.43 | 26.8% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.583 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.848 | **FAIL** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 35.6% over 1-48 tiles (max 62.6% at 37; 37.1% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.2% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 29.6% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 23.8% of dense | - |

**Verdict: HOLD: not every go condition holds. Look at the failing checks before moving on.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

