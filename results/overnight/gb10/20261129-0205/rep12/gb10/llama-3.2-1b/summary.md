# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep12/gb10/llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 514.4 | 3,982 | 13.70 | 1.00 | 87% | 206.6 | 12.9 | 113.7 | 111.1 | 5.0 |
| dx_only | 335.7 | 6,100 | 8.09 | 0.65 | 82% | 158.1 | 12.7 | n/a | 98.4 | 5.1 |
| lora r=16 | 432.6 | 4,735 | 8.88 | 0.84 | 83% | 191.1 | 13.0 | 1.9 | 148.3 | 4.9 |
| top_k 4 | 250.2 | 8,186 | 7.48 | 0.49 | 87% | 123.1 | 4.9 | 22.6 | 66.5 | 1.2 |
| masked 0.01 | 461.0 | 4,443 | 12.44 | 0.90 | 82% | 187.4 | 13.0 | 75.7 | 97.9 | 4.9 |
| masked 0.05 | 458.7 | 4,465 | 12.44 | 0.89 | 82% | 185.2 | 13.2 | 75.5 | 97.9 | 4.8 |
| masked 0.1 | 469.1 | 4,366 | 12.44 | 0.91 | 81% | 190.8 | 13.0 | 75.7 | 97.7 | 4.9 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.532 |
| dW + optimizer share of full step | 0.347 |
| lora / dx_only | 1.288 |
| full / lora | 1.189 |
| top_k 4 / full | 0.486 |
| masked 0.01 / full | 0.896 |
| masked 0.05 / full | 0.892 |
| masked 0.1 / full | 0.912 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.702 ms, 97.9 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0136 | 4.93 | 5.0% |
| 2 | 0.042 | 0.0136 | 9.86 | 10.1% |
| 4 | 0.083 | 0.0156 | 17.19 | 17.6% |
| 8 | 0.167 | 0.0414 | 12.98 | 13.2% |
| 16 | 0.333 | 0.0261 | 41.07 | 41.9% |
| 24 | 0.5 | 0.0911 | 17.68 | 18.1% |
| 32 | 0.667 | 0.0399 | 53.82 | 54.9% |
| 48 | 1.0 | 0.0901 | 35.75 | 36.5% |
| 49 | 1.021 | 0.1078 | 30.5 | 31.1% |
| 96 | 2.0 | 0.254 | 25.36 | 25.9% |
| 144 | 3.0 | 0.3582 | 26.98 | 27.5% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.532 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.892 | **FAIL** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 36.3% over 1-48 tiles (max 63.4% at 37; 36.5% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.4% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 29.7% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 24.0% of dense | - |

**Verdict: HOLD: not every go condition holds. Look at the failing checks before moving on.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

