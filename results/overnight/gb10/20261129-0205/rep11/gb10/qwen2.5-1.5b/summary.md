# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep11/gb10/qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 644.5 | 3,178 | 18.38 | 1.00 | 86% | 251.4 | 15.6 | 142.3 | 139.6 | 6.5 |
| dx_only | 413.7 | 4,950 | 10.96 | 0.64 | 79% | 177.0 | 15.3 | n/a | 127.2 | 6.4 |
| lora r=16 | 573.8 | 3,570 | 12.37 | 0.89 | 85% | 248.9 | 15.7 | 4.4 | 214.6 | 6.3 |
| top_k 4 | 269.3 | 7,604 | 8.44 | 0.42 | 82% | 117.9 | 5.2 | 17.4 | 78.8 | 0.9 |
| masked 0.01 | 595.7 | 3,438 | 17.17 | 0.92 | 82% | 238.2 | 16.2 | 101.6 | 127.8 | 6.3 |
| masked 0.05 | 598.0 | 3,425 | 17.17 | 0.93 | 82% | 238.1 | 15.9 | 101.9 | 128.2 | 6.3 |
| masked 0.1 | 598.6 | 3,421 | 17.17 | 0.93 | 82% | 240.7 | 15.5 | 101.6 | 127.8 | 6.3 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.558 |
| dW + optimizer share of full step | 0.358 |
| lora / dx_only | 1.387 |
| full / lora | 1.123 |
| top_k 4 / full | 0.418 |
| masked 0.01 / full | 0.924 |
| masked 0.05 / full | 0.928 |
| masked 0.1 / full | 0.929 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.702 ms, 97.9 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0139 | 4.84 | 4.9% |
| 2 | 0.042 | 0.0137 | 9.8 | 10.0% |
| 4 | 0.083 | 0.0156 | 17.23 | 17.6% |
| 8 | 0.167 | 0.0418 | 12.84 | 13.1% |
| 16 | 0.333 | 0.0259 | 41.43 | 42.3% |
| 24 | 0.5 | 0.0932 | 17.29 | 17.7% |
| 32 | 0.667 | 0.0401 | 53.6 | 54.8% |
| 48 | 1.0 | 0.088 | 36.59 | 37.4% |
| 49 | 1.021 | 0.1056 | 31.13 | 31.8% |
| 96 | 2.0 | 0.2529 | 25.48 | 26.0% |
| 144 | 3.0 | 0.3585 | 26.96 | 27.5% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.558 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.928 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 35.6% over 1-48 tiles (max 61.6% at 36; 37.4% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 10.6% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 34.3% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 26.7% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

