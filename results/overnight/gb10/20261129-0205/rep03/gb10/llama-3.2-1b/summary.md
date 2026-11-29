# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep03/gb10/llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 537.1 | 3,813 | 13.70 | 1.00 | 88% | 232.0 | 12.8 | 113.5 | 110.1 | 5.0 |
| dx_only | 354.1 | 5,784 | 8.09 | 0.66 | 80% | 169.7 | 12.3 | n/a | 97.1 | 5.0 |
| lora r=16 | 441.1 | 4,643 | 8.88 | 0.82 | 85% | 207.7 | 12.5 | 1.9 | 147.3 | 4.8 |
| top_k 4 | 275.8 | 7,425 | 7.48 | 0.51 | 85% | 140.4 | 4.7 | 22.6 | 66.0 | 1.2 |
| masked 0.01 | 481.4 | 4,254 | 12.44 | 0.90 | 83% | 207.7 | 13.1 | 76.2 | 97.3 | 4.8 |
| masked 0.05 | 467.8 | 4,378 | 12.44 | 0.87 | 83% | 196.1 | 13.1 | 76.2 | 97.3 | 4.8 |
| masked 0.1 | 467.9 | 4,376 | 12.44 | 0.87 | 83% | 196.4 | 13.4 | 76.0 | 97.1 | 4.9 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.517 |
| dW + optimizer share of full step | 0.341 |
| lora / dx_only | 1.246 |
| full / lora | 1.218 |
| top_k 4 / full | 0.514 |
| masked 0.01 / full | 0.896 |
| masked 0.05 / full | 0.871 |
| masked 0.1 / full | 0.871 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.695 ms, 98.9 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0135 | 4.97 | 5.0% |
| 2 | 0.042 | 0.0135 | 9.94 | 10.0% |
| 4 | 0.083 | 0.0155 | 17.28 | 17.5% |
| 8 | 0.167 | 0.0418 | 12.83 | 13.0% |
| 16 | 0.333 | 0.0256 | 42.0 | 42.5% |
| 24 | 0.5 | 0.0912 | 17.67 | 17.9% |
| 32 | 0.667 | 0.04 | 53.69 | 54.3% |
| 48 | 1.0 | 0.083 | 38.8 | 39.2% |
| 49 | 1.021 | 0.1026 | 32.05 | 32.4% |
| 96 | 2.0 | 0.2532 | 25.45 | 25.7% |
| 144 | 3.0 | 0.3608 | 26.78 | 27.1% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.517 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.871 | **FAIL** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 36.3% over 1-48 tiles (max 62.6% at 37; 39.2% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.2% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 29.9% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 23.7% of dense | - |

**Verdict: HOLD: not every go condition holds. Look at the failing checks before moving on.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

