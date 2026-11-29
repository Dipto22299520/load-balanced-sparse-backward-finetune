# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt on
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/variants/ckpt/gb10/llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 577.1 | 3,549 | 10.69 | 1.00 | 84% | 233.2 | 14.8 | 113.7 | 121.1 | 5.1 |
| dx_only | 404.4 | 5,064 | 5.88 | 0.70 | 78% | 187.0 | 14.9 | n/a | 108.4 | 5.0 |
| lora r=16 | 546.7 | 3,746 | 5.95 | 0.95 | 85% | 257.0 | 14.5 | 1.9 | 184.2 | 4.8 |
| top_k 4 | 271.7 | 7,538 | 6.70 | 0.47 | 82% | 125.9 | 5.1 | 22.6 | 68.8 | 1.2 |
| masked 0.01 | 531.7 | 3,852 | 9.51 | 0.92 | 80% | 222.8 | 15.4 | 75.8 | 108.0 | 5.0 |
| masked 0.05 | 544.2 | 3,764 | 9.51 | 0.94 | 81% | 237.7 | 15.2 | 75.8 | 107.5 | 4.9 |
| masked 0.1 | 531.5 | 3,853 | 9.51 | 0.92 | 80% | 221.3 | 15.3 | 75.8 | 107.5 | 4.9 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.427 |
| dW + optimizer share of full step | 0.299 |
| lora / dx_only | 1.352 |
| full / lora | 1.056 |
| top_k 4 / full | 0.471 |
| masked 0.01 / full | 0.921 |
| masked 0.05 / full | 0.943 |
| masked 0.1 / full | 0.921 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.701 ms, 98.0 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0138 | 4.85 | 5.0% |
| 2 | 0.042 | 0.0136 | 9.85 | 10.0% |
| 4 | 0.083 | 0.0156 | 17.23 | 17.6% |
| 8 | 0.167 | 0.0418 | 12.84 | 13.1% |
| 16 | 0.333 | 0.0266 | 40.33 | 41.1% |
| 24 | 0.5 | 0.0913 | 17.63 | 18.0% |
| 32 | 0.667 | 0.0399 | 53.79 | 54.9% |
| 48 | 1.0 | 0.0883 | 36.49 | 37.2% |
| 49 | 1.021 | 0.1063 | 30.94 | 31.6% |
| 96 | 2.0 | 0.2872 | 22.43 | 22.9% |
| 144 | 3.0 | 0.3595 | 26.88 | 27.4% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.427 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.943 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 36.2% over 1-48 tiles (max 63.2% at 37; 37.2% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.3% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 29.6% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 24.1% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

