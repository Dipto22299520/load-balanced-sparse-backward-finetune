# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep02/gb10/llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 545.4 | 3,755 | 13.70 | 1.00 | 88% | 240.1 | 12.8 | 113.3 | 110.3 | 5.0 |
| dx_only | 351.3 | 5,830 | 8.09 | 0.64 | 81% | 168.3 | 12.8 | n/a | 97.1 | 4.9 |
| lora r=16 | 433.1 | 4,729 | 8.88 | 0.79 | 85% | 203.2 | 12.4 | 1.9 | 146.8 | 4.8 |
| top_k 4 | 281.4 | 7,278 | 7.48 | 0.52 | 84% | 143.1 | 4.8 | 22.5 | 65.9 | 1.2 |
| masked 0.01 | 483.7 | 4,234 | 12.44 | 0.89 | 83% | 210.3 | 13.2 | 76.1 | 97.0 | 4.8 |
| masked 0.05 | 490.2 | 4,178 | 12.44 | 0.90 | 85% | 225.2 | 13.1 | 76.2 | 96.9 | 4.8 |
| masked 0.1 | 476.7 | 4,297 | 12.44 | 0.87 | 83% | 202.8 | 13.3 | 76.0 | 96.8 | 4.8 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.553 |
| dW + optimizer share of full step | 0.356 |
| lora / dx_only | 1.233 |
| full / lora | 1.259 |
| top_k 4 / full | 0.516 |
| masked 0.01 / full | 0.887 |
| masked 0.05 / full | 0.899 |
| masked 0.1 / full | 0.874 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.698 ms, 98.4 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0134 | 5.02 | 5.1% |
| 2 | 0.042 | 0.0133 | 10.06 | 10.2% |
| 4 | 0.083 | 0.0156 | 17.23 | 17.5% |
| 8 | 0.167 | 0.0412 | 13.04 | 13.2% |
| 16 | 0.333 | 0.0257 | 41.84 | 42.5% |
| 24 | 0.5 | 0.0904 | 17.82 | 18.1% |
| 32 | 0.667 | 0.04 | 53.73 | 54.6% |
| 48 | 1.0 | 0.089 | 36.2 | 36.8% |
| 49 | 1.021 | 0.1088 | 30.24 | 30.7% |
| 96 | 2.0 | 0.251 | 25.67 | 26.1% |
| 144 | 3.0 | 0.3576 | 27.03 | 27.5% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.553 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.899 | **FAIL** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 36.2% over 1-48 tiles (max 64.6% at 38; 36.8% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.3% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 29.3% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 23.9% of dense | - |

**Verdict: HOLD: not every go condition holds. Look at the failing checks before moving on.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

