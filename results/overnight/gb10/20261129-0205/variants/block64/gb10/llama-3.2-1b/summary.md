# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/variants/block64/gb10/llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 524.4 | 3,905 | 13.70 | 1.00 | 87% | 211.7 | 13.0 | 113.7 | 111.0 | 5.0 |
| dx_only | 340.5 | 6,014 | 8.09 | 0.65 | 78% | 151.2 | 12.7 | n/a | 98.5 | 5.0 |
| lora r=16 | 425.2 | 4,816 | 8.88 | 0.81 | 85% | 191.9 | 12.7 | 1.9 | 148.7 | 4.8 |
| top_k 4 | 248.3 | 8,246 | 7.48 | 0.47 | 84% | 113.0 | 5.1 | 22.6 | 66.5 | 1.2 |
| masked 0.01 | 463.3 | 4,421 | 12.44 | 0.88 | 86% | 204.2 | 13.1 | 77.4 | 97.8 | 4.9 |
| masked 0.05 | 471.8 | 4,341 | 12.44 | 0.90 | 83% | 199.8 | 13.7 | 75.8 | 98.2 | 4.9 |
| masked 0.1 | 483.7 | 4,234 | 12.44 | 0.92 | 84% | 213.0 | 13.2 | 75.6 | 97.7 | 4.9 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.540 |
| dW + optimizer share of full step | 0.351 |
| lora / dx_only | 1.249 |
| full / lora | 1.233 |
| top_k 4 / full | 0.474 |
| masked 0.01 / full | 0.883 |
| masked 0.05 / full | 0.900 |
| masked 0.1 / full | 0.922 |

## Wave sweep (M = 2048 tokens, tile 64, 48 SMs)

Dense reference dW 8192x2048: 0.701 ms, 98.0 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0136 | 1.23 | 1.3% |
| 2 | 0.042 | 0.014 | 2.4 | 2.5% |
| 4 | 0.083 | 0.0135 | 4.97 | 5.1% |
| 8 | 0.167 | 0.0134 | 10.01 | 10.2% |
| 16 | 0.333 | 0.0175 | 15.31 | 15.6% |
| 24 | 0.5 | 0.0195 | 20.66 | 21.1% |
| 32 | 0.667 | 0.0419 | 12.82 | 13.1% |
| 48 | 1.0 | 0.0296 | 27.16 | 27.7% |
| 49 | 1.021 | 0.0645 | 12.75 | 13.0% |
| 96 | 2.0 | 0.119 | 13.54 | 13.8% |
| 144 | 3.0 | 0.1824 | 13.25 | 13.5% |

## Tile census (64x64 tiles, 48 SMs)

Active tiles per weight matrix at each density, and that count as a fraction of the SM count.

| weight | shape | tiles | active @ 0.01 | active @ 0.05 | active @ 0.1 |
|---|---|---:|---:|---:|---:|
| q_proj | 2048x2048 | 1024 | 10 (0.21x SMs) | 51 (1.06x SMs) | 102 (2.12x SMs) |
| k_proj | 512x2048 | 256 | 3 (0.06x SMs) | 13 (0.27x SMs) | 26 (0.54x SMs) |
| v_proj | 512x2048 | 256 | 3 (0.06x SMs) | 13 (0.27x SMs) | 26 (0.54x SMs) |
| o_proj | 2048x2048 | 1024 | 10 (0.21x SMs) | 51 (1.06x SMs) | 102 (2.12x SMs) |
| gate_proj | 8192x2048 | 4096 | 41 (0.85x SMs) | 205 (4.27x SMs) | 410 (8.54x SMs) |
| up_proj | 8192x2048 | 4096 | 41 (0.85x SMs) | 205 (4.27x SMs) | 410 (8.54x SMs) |
| down_proj | 2048x8192 | 4096 | 41 (0.85x SMs) | 205 (4.27x SMs) | 410 (8.54x SMs) |

## Go / no-go (plan, section 5)

| check | value | result |
|---|---|---|
| 1. ceiling: full / dx_only >= 1.25 | 1.540 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.900 | **FAIL** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 14.8% over 1-48 tiles (max 27.7% at 48; 27.7% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (3-41 tiles each) | 17.8% of dense | - |

**Verdict: HOLD: not every go condition holds. Look at the failing checks before moving on.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

