# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep07/gb10/qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 636.6 | 3,217 | 18.38 | 1.00 | 86% | 245.5 | 15.6 | 142.4 | 139.3 | 6.5 |
| dx_only | 413.9 | 4,948 | 10.96 | 0.65 | 78% | 174.3 | 15.5 | n/a | 127.1 | 6.3 |
| lora r=16 | 571.8 | 3,582 | 12.37 | 0.90 | 85% | 244.1 | 15.5 | 4.5 | 213.9 | 6.3 |
| top_k 4 | 278.8 | 7,345 | 8.44 | 0.44 | 82% | 126.9 | 5.2 | 17.3 | 78.4 | 0.9 |
| masked 0.01 | 594.5 | 3,445 | 17.17 | 0.93 | 82% | 234.3 | 15.8 | 101.8 | 127.3 | 6.3 |
| masked 0.05 | 598.6 | 3,421 | 17.17 | 0.94 | 82% | 239.7 | 16.1 | 101.8 | 127.5 | 6.3 |
| masked 0.1 | 596.5 | 3,434 | 17.17 | 0.94 | 83% | 241.8 | 15.8 | 101.7 | 128.2 | 6.3 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.538 |
| dW + optimizer share of full step | 0.350 |
| lora / dx_only | 1.381 |
| full / lora | 1.113 |
| top_k 4 / full | 0.438 |
| masked 0.01 / full | 0.934 |
| masked 0.05 / full | 0.940 |
| masked 0.1 / full | 0.937 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.701 ms, 98.1 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0136 | 4.95 | 5.0% |
| 2 | 0.042 | 0.0135 | 9.96 | 10.2% |
| 4 | 0.083 | 0.0156 | 17.24 | 17.6% |
| 8 | 0.167 | 0.0421 | 12.74 | 13.0% |
| 16 | 0.333 | 0.0257 | 41.73 | 42.6% |
| 24 | 0.5 | 0.0932 | 17.28 | 17.6% |
| 32 | 0.667 | 0.04 | 53.69 | 54.7% |
| 48 | 1.0 | 0.09 | 35.78 | 36.5% |
| 49 | 1.021 | 0.1054 | 31.2 | 31.8% |
| 96 | 2.0 | 0.254 | 25.37 | 25.9% |
| 144 | 3.0 | 0.3636 | 26.58 | 27.1% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.538 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.940 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 34.9% over 1-48 tiles (max 59.6% at 35; 36.5% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 10.6% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 33.2% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 26.4% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

