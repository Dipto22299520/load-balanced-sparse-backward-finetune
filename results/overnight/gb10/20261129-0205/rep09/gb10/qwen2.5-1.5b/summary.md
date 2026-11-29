# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep09/gb10/qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 642.2 | 3,189 | 18.38 | 1.00 | 86% | 248.0 | 15.5 | 142.5 | 139.8 | 6.5 |
| dx_only | 415.8 | 4,925 | 10.96 | 0.65 | 80% | 184.0 | 15.5 | n/a | 127.4 | 6.4 |
| lora r=16 | 579.2 | 3,536 | 12.37 | 0.90 | 85% | 251.2 | 15.5 | 4.4 | 214.2 | 6.2 |
| top_k 4 | 277.7 | 7,375 | 8.44 | 0.43 | 81% | 122.0 | 5.2 | 17.3 | 78.5 | 0.9 |
| masked 0.01 | 599.2 | 3,418 | 17.17 | 0.93 | 82% | 241.5 | 15.7 | 101.3 | 127.7 | 6.3 |
| masked 0.05 | 597.3 | 3,429 | 17.17 | 0.93 | 82% | 238.0 | 15.4 | 101.5 | 127.4 | 6.3 |
| masked 0.1 | 606.5 | 3,377 | 17.17 | 0.94 | 82% | 245.6 | 15.7 | 101.4 | 127.6 | 6.2 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.544 |
| dW + optimizer share of full step | 0.353 |
| lora / dx_only | 1.393 |
| full / lora | 1.109 |
| top_k 4 / full | 0.432 |
| masked 0.01 / full | 0.933 |
| masked 0.05 / full | 0.930 |
| masked 0.1 / full | 0.944 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.701 ms, 98.1 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0135 | 4.98 | 5.1% |
| 2 | 0.042 | 0.0136 | 9.87 | 10.1% |
| 4 | 0.083 | 0.0157 | 17.08 | 17.4% |
| 8 | 0.167 | 0.0414 | 12.97 | 13.2% |
| 16 | 0.333 | 0.0266 | 40.35 | 41.1% |
| 24 | 0.5 | 0.0932 | 17.28 | 17.6% |
| 32 | 0.667 | 0.0399 | 53.77 | 54.8% |
| 48 | 1.0 | 0.0852 | 37.79 | 38.5% |
| 49 | 1.021 | 0.1057 | 31.1 | 31.7% |
| 96 | 2.0 | 0.2538 | 25.38 | 25.9% |
| 144 | 3.0 | 0.3655 | 26.44 | 27.0% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.544 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.930 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 36.6% over 1-48 tiles (max 64.7% at 38; 38.5% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 10.8% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 36.5% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 26.4% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

