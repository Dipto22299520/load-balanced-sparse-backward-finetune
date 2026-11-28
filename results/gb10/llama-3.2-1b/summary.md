# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0, cuBLAS 12.9.3.13, CUPTI 12.9.79
- attention: SDPA backend `flash`
- results folder: `results/gb10/llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 527.4 | 3,883 | 13.70 | 1.00 | 88% | 225.4 | 12.7 | 112.5 | 109.8 | 4.9 |
| dx_only | 359.5 | 5,697 | 8.09 | 0.68 | 82% | 181.6 | 12.7 | n/a | 96.8 | 4.9 |
| lora r=16 | 623.4 | 3,285 | 10.70 | 1.18 | 78% | 273.7 | 13.0 | 2.2 | 189.3 | 4.8 |
| top_k 4 | 278.1 | 7,364 | 7.48 | 0.53 | 85% | 141.4 | 4.8 | 22.4 | 65.4 | 1.2 |
| masked 0.01 | 490.3 | 4,177 | 12.44 | 0.93 | 83% | 216.7 | 13.2 | 76.0 | 96.8 | 4.8 |
| masked 0.05 | 482.9 | 4,241 | 12.44 | 0.92 | 83% | 207.8 | 13.4 | 76.3 | 97.1 | 4.8 |
| masked 0.1 | 485.1 | 4,222 | 12.44 | 0.92 | 85% | 219.4 | 13.0 | 76.2 | 97.0 | 4.8 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.467 |
| dW + optimizer share of full step | 0.318 |
| lora / dx_only | 1.734 |
| full / lora | 0.846 |
| top_k 4 / full | 0.527 |
| masked 0.01 / full | 0.930 |
| masked 0.05 / full | 0.916 |
| masked 0.1 / full | 0.920 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.696 ms, 98.7 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0138 | 4.87 | 4.9% |
| 2 | 0.042 | 0.0132 | 10.13 | 10.3% |
| 4 | 0.083 | 0.0156 | 17.15 | 17.4% |
| 8 | 0.167 | 0.042 | 12.79 | 13.0% |
| 16 | 0.333 | 0.0257 | 41.84 | 42.4% |
| 24 | 0.5 | 0.0932 | 17.28 | 17.5% |
| 32 | 0.667 | 0.0398 | 53.97 | 54.7% |
| 48 | 1.0 | 0.0908 | 35.48 | 36.0% |
| 49 | 1.021 | 0.1067 | 30.81 | 31.2% |
| 96 | 2.0 | 0.2524 | 25.52 | 25.9% |
| 144 | 3.0 | 0.3604 | 26.81 | 27.2% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.467 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.916 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 35.1% over 1-48 tiles (max 60.5% at 36; 36.0% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.2% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 30.0% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 24.0% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

