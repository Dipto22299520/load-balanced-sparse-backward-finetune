# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep02/gb10/qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 652.9 | 3,137 | 18.38 | 1.00 | 87% | 263.2 | 15.4 | 142.6 | 138.4 | 6.3 |
| dx_only | 420.8 | 4,867 | 10.96 | 0.64 | 80% | 189.8 | 15.5 | n/a | 126.0 | 6.3 |
| lora r=16 | 584.3 | 3,505 | 12.37 | 0.89 | 86% | 260.9 | 15.4 | 4.4 | 212.7 | 6.2 |
| top_k 4 | 290.8 | 7,042 | 8.44 | 0.45 | 83% | 139.2 | 5.1 | 17.3 | 78.2 | 0.9 |
| masked 0.01 | 622.2 | 3,291 | 17.17 | 0.95 | 83% | 264.7 | 15.6 | 102.1 | 126.4 | 6.2 |
| masked 0.05 | 606.8 | 3,375 | 17.17 | 0.93 | 82% | 249.9 | 15.5 | 102.3 | 126.2 | 6.2 |
| masked 0.1 | 607.6 | 3,371 | 17.17 | 0.93 | 82% | 249.0 | 15.7 | 101.9 | 127.1 | 6.2 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.552 |
| dW + optimizer share of full step | 0.356 |
| lora / dx_only | 1.389 |
| full / lora | 1.117 |
| top_k 4 / full | 0.445 |
| masked 0.01 / full | 0.953 |
| masked 0.05 / full | 0.929 |
| masked 0.1 / full | 0.931 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.696 ms, 98.7 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0133 | 5.03 | 5.1% |
| 2 | 0.042 | 0.0133 | 10.09 | 10.2% |
| 4 | 0.083 | 0.0156 | 17.26 | 17.5% |
| 8 | 0.167 | 0.0414 | 12.96 | 13.1% |
| 16 | 0.333 | 0.0261 | 41.12 | 41.7% |
| 24 | 0.5 | 0.0943 | 17.08 | 17.3% |
| 32 | 0.667 | 0.0399 | 53.86 | 54.6% |
| 48 | 1.0 | 0.0851 | 37.84 | 38.3% |
| 49 | 1.021 | 0.1021 | 32.2 | 32.6% |
| 96 | 2.0 | 0.2497 | 25.8 | 26.1% |
| 144 | 3.0 | 0.3501 | 27.6 | 28.0% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.552 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.929 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 35.4% over 1-48 tiles (max 61.2% at 36; 38.3% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 10.7% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 33.6% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 27.2% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

