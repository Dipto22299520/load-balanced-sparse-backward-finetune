# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep10/gb10/llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 526.6 | 3,889 | 13.70 | 1.00 | 85% | 206.4 | 13.0 | 113.6 | 111.2 | 5.0 |
| dx_only | 332.3 | 6,162 | 8.09 | 0.63 | 80% | 148.6 | 12.7 | n/a | 98.3 | 5.0 |
| lora r=16 | 413.9 | 4,948 | 8.88 | 0.79 | 85% | 183.7 | 12.5 | 1.9 | 148.9 | 4.8 |
| top_k 4 | 248.6 | 8,240 | 7.48 | 0.47 | 83% | 110.1 | 4.7 | 22.5 | 66.7 | 1.3 |
| masked 0.01 | 457.9 | 4,473 | 12.44 | 0.87 | 82% | 183.5 | 13.1 | 75.5 | 97.6 | 4.9 |
| masked 0.05 | 459.3 | 4,459 | 12.44 | 0.87 | 82% | 184.2 | 13.0 | 75.4 | 97.4 | 4.8 |
| masked 0.1 | 483.4 | 4,237 | 12.44 | 0.92 | 84% | 213.0 | 13.2 | 75.7 | 97.8 | 4.9 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.585 |
| dW + optimizer share of full step | 0.369 |
| lora / dx_only | 1.245 |
| full / lora | 1.272 |
| top_k 4 / full | 0.472 |
| masked 0.01 / full | 0.869 |
| masked 0.05 / full | 0.872 |
| masked 0.1 / full | 0.918 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.698 ms, 98.5 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0135 | 4.98 | 5.1% |
| 2 | 0.042 | 0.0135 | 9.96 | 10.1% |
| 4 | 0.083 | 0.0156 | 17.19 | 17.5% |
| 8 | 0.167 | 0.0412 | 13.03 | 13.2% |
| 16 | 0.333 | 0.0264 | 40.6 | 41.2% |
| 24 | 0.5 | 0.0914 | 17.62 | 17.9% |
| 32 | 0.667 | 0.0401 | 53.6 | 54.4% |
| 48 | 1.0 | 0.0902 | 35.7 | 36.2% |
| 49 | 1.021 | 0.1077 | 30.52 | 31.0% |
| 96 | 2.0 | 0.2511 | 25.66 | 26.1% |
| 144 | 3.0 | 0.3646 | 26.51 | 26.9% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.585 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.872 | **FAIL** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 35.2% over 1-48 tiles (max 59.4% at 35; 36.2% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.4% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 29.6% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 23.8% of dense | - |

**Verdict: HOLD: not every go condition holds. Look at the failing checks before moving on.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

