# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `math`
- results folder: `results/overnight/gb10/20261129-0205/variants/math/gb10/llama-3.2-1b`

> **WARNING: attention ran on SDPA's math path** (fp32, much slower). It adds the same cost to every mode and pulls full / dx_only toward 1. See README, 'Attention backend'.

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 996.2 | 2,056 | 18.25 | 1.00 | 79% | 396.5 | n/a | 113.5 | 270.9 | 5.1 |
| dx_only | 808.5 | 2,533 | 12.52 | 0.81 | 74% | 340.7 | n/a | n/a | 256.9 | 5.0 |
| lora r=16 | 890.8 | 2,299 | 13.44 | 0.89 | 77% | 367.7 | n/a | 2.0 | 307.5 | 4.9 |
| top_k 4 | 544.7 | 3,760 | 8.62 | 0.55 | 67% | 204.1 | n/a | 22.5 | 137.7 | 1.2 |
| masked 0.01 | 933.3 | 2,194 | 16.99 | 0.94 | 76% | 374.3 | n/a | 75.3 | 257.6 | 4.9 |
| masked 0.05 | 926.5 | 2,210 | 16.99 | 0.93 | 76% | 369.6 | n/a | 75.6 | 258.8 | 5.0 |
| masked 0.1 | 927.2 | 2,209 | 16.99 | 0.93 | 76% | 362.5 | n/a | 75.3 | 258.0 | 4.9 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.232 |
| dW + optimizer share of full step | 0.188 |
| lora / dx_only | 1.102 |
| full / lora | 1.118 |
| top_k 4 / full | 0.547 |
| masked 0.01 / full | 0.937 |
| masked 0.05 / full | 0.930 |
| masked 0.1 / full | 0.931 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.702 ms, 97.9 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0136 | 4.95 | 5.1% |
| 2 | 0.042 | 0.0136 | 9.87 | 10.1% |
| 4 | 0.083 | 0.0156 | 17.19 | 17.6% |
| 8 | 0.167 | 0.042 | 12.78 | 13.0% |
| 16 | 0.333 | 0.0257 | 41.84 | 42.7% |
| 24 | 0.5 | 0.0911 | 17.68 | 18.0% |
| 32 | 0.667 | 0.0399 | 53.84 | 55.0% |
| 48 | 1.0 | 0.0918 | 35.07 | 35.8% |
| 49 | 1.021 | 0.1091 | 30.15 | 30.8% |
| 96 | 2.0 | 0.2559 | 25.18 | 25.7% |
| 144 | 3.0 | 0.3594 | 26.89 | 27.5% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.232 | **BORDERLINE** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.930 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 35.7% over 1-48 tiles (max 61.6% at 36; 35.8% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.3% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 29.9% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 24.1% of dense | - |

**Verdict: HOLD: not every go condition holds. Look at the failing checks before moving on.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

