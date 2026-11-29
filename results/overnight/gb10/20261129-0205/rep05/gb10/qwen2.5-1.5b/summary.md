# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep05/gb10/qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 651.0 | 3,146 | 18.38 | 1.00 | 86% | 258.5 | 15.5 | 142.4 | 138.9 | 6.4 |
| dx_only | 422.6 | 4,846 | 10.96 | 0.65 | 79% | 186.4 | 15.5 | n/a | 126.7 | 6.3 |
| lora r=16 | 569.5 | 3,596 | 12.37 | 0.87 | 85% | 245.4 | 15.7 | 4.5 | 213.5 | 6.3 |
| top_k 4 | 291.4 | 7,027 | 8.44 | 0.45 | 83% | 139.5 | 5.3 | 17.3 | 78.6 | 0.9 |
| masked 0.01 | 614.4 | 3,333 | 17.17 | 0.94 | 83% | 258.4 | 15.5 | 102.1 | 127.2 | 6.2 |
| masked 0.05 | 593.2 | 3,453 | 17.17 | 0.91 | 82% | 235.9 | 15.6 | 102.0 | 127.7 | 6.2 |
| masked 0.1 | 596.5 | 3,433 | 17.17 | 0.92 | 82% | 239.0 | 15.4 | 102.2 | 127.4 | 6.3 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.540 |
| dW + optimizer share of full step | 0.351 |
| lora / dx_only | 1.348 |
| full / lora | 1.143 |
| top_k 4 / full | 0.448 |
| masked 0.01 / full | 0.944 |
| masked 0.05 / full | 0.911 |
| masked 0.1 / full | 0.916 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.707 ms, 97.2 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0137 | 4.91 | 5.0% |
| 2 | 0.042 | 0.0137 | 9.81 | 10.1% |
| 4 | 0.083 | 0.0156 | 17.26 | 17.8% |
| 8 | 0.167 | 0.0418 | 12.84 | 13.2% |
| 16 | 0.333 | 0.0258 | 41.68 | 42.9% |
| 24 | 0.5 | 0.0911 | 17.67 | 18.2% |
| 32 | 0.667 | 0.04 | 53.67 | 55.2% |
| 48 | 1.0 | 0.0864 | 37.29 | 38.4% |
| 49 | 1.021 | 0.1076 | 30.55 | 31.4% |
| 96 | 2.0 | 0.2498 | 25.79 | 26.5% |
| 144 | 3.0 | 0.3533 | 27.35 | 28.2% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.540 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.911 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 36.6% over 1-48 tiles (max 62.6% at 38; 38.4% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 10.7% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 36.8% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 27.1% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

