# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep04/gb10/llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 528.9 | 3,872 | 13.70 | 1.00 | 87% | 218.7 | 12.7 | 113.3 | 110.8 | 5.0 |
| dx_only | 352.1 | 5,817 | 8.09 | 0.67 | 82% | 173.4 | 12.6 | n/a | 97.5 | 5.0 |
| lora r=16 | 449.2 | 4,559 | 8.88 | 0.85 | 86% | 217.1 | 12.9 | 2.0 | 147.8 | 4.8 |
| top_k 4 | 280.4 | 7,304 | 7.48 | 0.53 | 84% | 142.2 | 4.6 | 22.6 | 66.4 | 1.2 |
| masked 0.01 | 487.9 | 4,197 | 12.44 | 0.92 | 84% | 219.4 | 13.3 | 75.9 | 97.6 | 4.9 |
| masked 0.05 | 469.4 | 4,363 | 12.44 | 0.89 | 83% | 196.3 | 13.2 | 76.0 | 97.1 | 4.9 |
| masked 0.1 | 477.6 | 4,288 | 12.44 | 0.90 | 83% | 205.7 | 13.4 | 75.9 | 97.4 | 4.8 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.502 |
| dW + optimizer share of full step | 0.334 |
| lora / dx_only | 1.276 |
| full / lora | 1.177 |
| top_k 4 / full | 0.530 |
| masked 0.01 / full | 0.923 |
| masked 0.05 / full | 0.887 |
| masked 0.1 / full | 0.903 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.694 ms, 99.1 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0137 | 4.89 | 4.9% |
| 2 | 0.042 | 0.0138 | 9.7 | 9.8% |
| 4 | 0.083 | 0.0162 | 16.59 | 16.8% |
| 8 | 0.167 | 0.0417 | 12.86 | 13.0% |
| 16 | 0.333 | 0.0257 | 41.84 | 42.2% |
| 24 | 0.5 | 0.0933 | 17.26 | 17.4% |
| 32 | 0.667 | 0.0397 | 54.1 | 54.6% |
| 48 | 1.0 | 0.0859 | 37.48 | 37.8% |
| 49 | 1.021 | 0.1014 | 32.44 | 32.7% |
| 96 | 2.0 | 0.2559 | 25.18 | 25.4% |
| 144 | 3.0 | 0.3625 | 26.66 | 26.9% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.502 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.887 | **FAIL** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 35.1% over 1-48 tiles (max 59.5% at 37; 37.8% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.2% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 30.8% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 23.8% of dense | - |

**Verdict: HOLD: not every go condition holds. Look at the failing checks before moving on.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

