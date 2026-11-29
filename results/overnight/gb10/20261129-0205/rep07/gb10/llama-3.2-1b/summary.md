# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep07/gb10/llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 522.2 | 3,922 | 13.70 | 1.00 | 88% | 216.7 | 12.5 | 113.5 | 110.8 | 5.0 |
| dx_only | 340.6 | 6,012 | 8.09 | 0.65 | 79% | 152.2 | 12.7 | n/a | 98.6 | 5.0 |
| lora r=16 | 430.1 | 4,761 | 8.88 | 0.82 | 84% | 194.2 | 12.6 | 2.0 | 148.2 | 4.9 |
| top_k 4 | 246.9 | 8,295 | 7.48 | 0.47 | 84% | 111.2 | 4.8 | 22.5 | 66.4 | 1.2 |
| masked 0.01 | 479.6 | 4,271 | 12.44 | 0.92 | 82% | 204.2 | 13.2 | 75.6 | 97.4 | 4.9 |
| masked 0.05 | 469.0 | 4,367 | 12.44 | 0.90 | 82% | 194.9 | 13.2 | 75.6 | 97.4 | 4.8 |
| masked 0.1 | 480.4 | 4,263 | 12.44 | 0.92 | 82% | 202.5 | 13.2 | 75.5 | 97.7 | 4.9 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.533 |
| dW + optimizer share of full step | 0.348 |
| lora / dx_only | 1.263 |
| full / lora | 1.214 |
| top_k 4 / full | 0.473 |
| masked 0.01 / full | 0.918 |
| masked 0.05 / full | 0.898 |
| masked 0.1 / full | 0.920 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.703 ms, 97.8 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0135 | 4.98 | 5.1% |
| 2 | 0.042 | 0.0138 | 9.75 | 10.0% |
| 4 | 0.083 | 0.0159 | 16.93 | 17.3% |
| 8 | 0.167 | 0.0418 | 12.84 | 13.1% |
| 16 | 0.333 | 0.0256 | 41.86 | 42.8% |
| 24 | 0.5 | 0.0951 | 16.94 | 17.3% |
| 32 | 0.667 | 0.04 | 53.69 | 54.9% |
| 48 | 1.0 | 0.087 | 37.01 | 37.8% |
| 49 | 1.021 | 0.1032 | 31.86 | 32.6% |
| 96 | 2.0 | 0.2551 | 25.26 | 25.8% |
| 144 | 3.0 | 0.3574 | 27.04 | 27.6% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.533 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.898 | **FAIL** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 34.9% over 1-48 tiles (max 58.9% at 37; 37.8% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.4% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 30.5% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 24.0% of dense | - |

**Verdict: HOLD: not every go condition holds. Look at the failing checks before moving on.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

