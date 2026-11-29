# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep06/gb10/qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 644.2 | 3,179 | 18.38 | 1.00 | 86% | 252.2 | 15.6 | 142.4 | 139.3 | 6.5 |
| dx_only | 408.7 | 5,011 | 10.96 | 0.63 | 80% | 176.0 | 15.6 | n/a | 127.5 | 6.3 |
| lora r=16 | 569.6 | 3,595 | 12.37 | 0.88 | 85% | 243.6 | 16.0 | 4.4 | 213.4 | 6.3 |
| top_k 4 | 286.4 | 7,150 | 8.44 | 0.44 | 83% | 135.0 | 5.2 | 17.3 | 78.9 | 0.9 |
| masked 0.01 | 609.8 | 3,358 | 17.17 | 0.95 | 82% | 251.7 | 15.6 | 101.8 | 127.3 | 6.3 |
| masked 0.05 | 598.1 | 3,424 | 17.17 | 0.93 | 82% | 241.5 | 15.5 | 101.7 | 127.2 | 6.2 |
| masked 0.1 | 595.4 | 3,440 | 17.17 | 0.92 | 82% | 237.0 | 15.6 | 101.8 | 127.8 | 6.2 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.576 |
| dW + optimizer share of full step | 0.366 |
| lora / dx_only | 1.394 |
| full / lora | 1.131 |
| top_k 4 / full | 0.445 |
| masked 0.01 / full | 0.947 |
| masked 0.05 / full | 0.929 |
| masked 0.1 / full | 0.924 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.703 ms, 97.7 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0134 | 4.99 | 5.1% |
| 2 | 0.042 | 0.0134 | 9.99 | 10.2% |
| 4 | 0.083 | 0.016 | 16.73 | 17.1% |
| 8 | 0.167 | 0.0419 | 12.8 | 13.1% |
| 16 | 0.333 | 0.0257 | 41.84 | 42.8% |
| 24 | 0.5 | 0.0951 | 16.94 | 17.3% |
| 32 | 0.667 | 0.04 | 53.69 | 54.9% |
| 48 | 1.0 | 0.0869 | 37.07 | 37.9% |
| 49 | 1.021 | 0.1033 | 31.83 | 32.6% |
| 96 | 2.0 | 0.2532 | 25.44 | 26.0% |
| 144 | 3.0 | 0.3569 | 27.08 | 27.7% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.576 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.929 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 34.7% over 1-48 tiles (max 56.4% at 33; 37.9% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 10.7% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 32.7% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 26.6% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

