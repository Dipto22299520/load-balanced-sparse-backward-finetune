# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep03/gb10/qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 639.6 | 3,202 | 18.38 | 1.00 | 86% | 250.2 | 15.5 | 142.6 | 138.4 | 6.4 |
| dx_only | 419.5 | 4,882 | 10.96 | 0.66 | 79% | 184.3 | 15.4 | n/a | 126.4 | 6.3 |
| lora r=16 | 566.5 | 3,615 | 12.37 | 0.89 | 85% | 241.9 | 15.4 | 4.4 | 212.7 | 6.2 |
| top_k 4 | 266.6 | 7,680 | 8.44 | 0.42 | 81% | 114.2 | 5.2 | 17.4 | 78.2 | 0.9 |
| masked 0.01 | 598.5 | 3,422 | 17.17 | 0.94 | 82% | 242.3 | 15.7 | 102.0 | 127.0 | 6.2 |
| masked 0.05 | 596.0 | 3,436 | 17.17 | 0.93 | 82% | 239.5 | 15.5 | 102.0 | 126.9 | 6.2 |
| masked 0.1 | 601.4 | 3,405 | 17.17 | 0.94 | 82% | 243.0 | 15.4 | 101.8 | 127.0 | 6.2 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.525 |
| dW + optimizer share of full step | 0.344 |
| lora / dx_only | 1.350 |
| full / lora | 1.129 |
| top_k 4 / full | 0.417 |
| masked 0.01 / full | 0.936 |
| masked 0.05 / full | 0.932 |
| masked 0.1 / full | 0.940 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.696 ms, 98.7 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0135 | 4.98 | 5.0% |
| 2 | 0.042 | 0.0135 | 9.93 | 10.1% |
| 4 | 0.083 | 0.0156 | 17.26 | 17.5% |
| 8 | 0.167 | 0.0418 | 12.86 | 13.0% |
| 16 | 0.333 | 0.0274 | 39.22 | 39.7% |
| 24 | 0.5 | 0.0913 | 17.64 | 17.9% |
| 32 | 0.667 | 0.0399 | 53.77 | 54.5% |
| 48 | 1.0 | 0.0917 | 35.11 | 35.6% |
| 49 | 1.021 | 0.1076 | 30.57 | 31.0% |
| 96 | 2.0 | 0.253 | 25.47 | 25.8% |
| 144 | 3.0 | 0.3575 | 27.03 | 27.4% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.525 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.932 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 35.4% over 1-48 tiles (max 61.4% at 36; 35.6% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 10.6% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 35.0% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 26.4% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

