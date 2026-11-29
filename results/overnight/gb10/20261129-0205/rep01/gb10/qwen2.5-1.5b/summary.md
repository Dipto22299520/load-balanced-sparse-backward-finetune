# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep01/gb10/qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 657.8 | 3,114 | 18.38 | 1.00 | 86% | 268.2 | 15.6 | 141.6 | 136.8 | 6.4 |
| dx_only | 434.7 | 4,712 | 10.96 | 0.66 | 81% | 203.3 | 15.3 | n/a | 125.6 | 6.2 |
| lora r=16 | 587.9 | 3,484 | 12.37 | 0.89 | 85% | 262.8 | 15.7 | 4.4 | 211.2 | 6.2 |
| top_k 4 | 284.6 | 7,196 | 8.44 | 0.43 | 82% | 133.4 | 5.1 | 17.4 | 77.7 | 0.9 |
| masked 0.01 | 615.0 | 3,330 | 17.17 | 0.94 | 83% | 262.2 | 15.1 | 102.0 | 125.7 | 6.1 |
| masked 0.05 | 607.6 | 3,370 | 17.17 | 0.92 | 82% | 249.2 | 15.3 | 102.8 | 126.2 | 6.2 |
| masked 0.1 | 594.5 | 3,445 | 17.17 | 0.90 | 82% | 239.8 | 15.4 | 102.4 | 126.4 | 6.1 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.513 |
| dW + optimizer share of full step | 0.339 |
| lora / dx_only | 1.352 |
| full / lora | 1.119 |
| top_k 4 / full | 0.433 |
| masked 0.01 / full | 0.935 |
| masked 0.05 / full | 0.924 |
| masked 0.1 / full | 0.904 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.698 ms, 98.4 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0135 | 4.96 | 5.0% |
| 2 | 0.042 | 0.0134 | 10.01 | 10.2% |
| 4 | 0.083 | 0.0156 | 17.19 | 17.5% |
| 8 | 0.167 | 0.0417 | 12.87 | 13.1% |
| 16 | 0.333 | 0.0257 | 41.73 | 42.4% |
| 24 | 0.5 | 0.0924 | 17.43 | 17.7% |
| 32 | 0.667 | 0.04 | 53.73 | 54.6% |
| 48 | 1.0 | 0.0918 | 35.09 | 35.6% |
| 49 | 1.021 | 0.1067 | 30.81 | 31.3% |
| 96 | 2.0 | 0.2521 | 25.55 | 26.0% |
| 144 | 3.0 | 0.3606 | 26.8 | 27.2% |

## Tile census (128x128 tiles, 48 SMs)

Active tiles per weight matrix at each density, and that count as a fraction of the SM count.

| weight | shape | tiles | active @ 0.01 | active @ 0.05 | active @ 0.1 |
|---|---|---:|---:|---:|---:|
| q_proj | 1536x1536 | 144 | 1 (0.02x SMs) | 7 (0.15x SMs) | 14 (0.29x SMs) |
| k_proj | 256x1536 | 24 | 1 (0.02x SMs) | 1 (0.02x SMs) | 2 (0.04x SMs) |
| v_proj | 256x1536 | 24 | 1 (0.02x SMs) | 1 (0.02x SMs) | 2 (0.04x SMs) |
| o_proj | 1536x1536 | 144 | 1 (0.02x SMs) | 7 (0.15x SMs) | 14 (0.29x SMs) |
| gate_proj | 8960x1536 | 840 | 8 (0.17x SMs) | 42 (0.88x SMs) | 84 (1.75x SMs) |
| up_proj | 8960x1536 | 840 | 8 (0.17x SMs) | 42 (0.88x SMs) | 84 (1.75x SMs) |
| down_proj | 1536x8960 | 840 | 8 (0.17x SMs) | 42 (0.88x SMs) | 84 (1.75x SMs) |

## Go / no-go (plan, section 5)

| check | value | result |
|---|---|---|
| 1. ceiling: full / dx_only >= 1.25 | 1.513 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.924 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 35.0% over 1-48 tiles (max 61.1% at 36; 35.6% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 10.7% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 33.0% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 26.3% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

