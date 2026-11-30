# Phase 0 report

- GPU: **NVIDIA GeForce RTX 4080 SUPER** (80 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 1 x seq 1024 (1024 tokens) | bf16 | grad-ckpt on
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.8.4), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `cudnn`
- results folder: `results\overnight\rtx-4080-super\20261130-0341\rep01\rtx-4080-super\qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 238.0 | 4,303 | 12.68 | 1.00 | 101% | 117.0 | 7.4 | 77.1 | 38.3 | 1.0 |
| dense_linears | 217.8 | 4,701 | 10.58 | 0.92 | 101% | 111.8 | 7.4 | 64.6 | 35.0 | 0.5 |
| dx_only | 129.3 | 7,920 | 5.01 | 0.54 | 95% | 82.0 | 7.4 | n/a | 32.7 | 0.5 |
| lora r=16 | 171.0 | 5,988 | 5.12 | 0.72 | 94% | 107.3 | 7.4 | 2.7 | 43.2 | 0.5 |
| top_k 4 | 78.8 | 12,991 | 5.64 | 0.33 | 98% | 46.9 | 2.4 | 8.8 | 18.7 | 0.1 |
| masked 0.01 | 228.0 | 4,491 | 10.57 | 0.96 | 101% | 112.3 | 7.4 | 65.1 | 45.9 | 0.5 |
| masked 0.05 | 227.5 | 4,502 | 10.57 | 0.96 | 102% | 111.9 | 7.4 | 65.5 | 46.0 | 0.5 |
| masked 0.1 | 227.1 | 4,509 | 10.57 | 0.95 | 97% | 107.2 | 7.4 | 61.5 | 42.9 | 0.5 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.841 |
| dW + optimizer share of full step | 0.457 |
| lora / dx_only | 1.323 |
| full / lora | 1.392 |
| top_k 4 / full | 0.331 |
| masked 0.01 / full | 0.958 |
| masked 0.05 / full | 0.956 |
| masked 0.1 / full | 0.954 |
| dense_linears / full | 0.915 |
| masked 0.01 / dense_linears | 1.047 |
| masked 0.05 / dense_linears | 1.044 |
| masked 0.1 / dense_linears | 1.043 |
| masked 0.05 / dx_only | 1.759 |

## Wave sweep (M = 1024 tokens, tile 128, 80 SMs)

Dense reference dW 8192x2048: 0.355 ms, 96.7 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.013 | 0.0274 | 1.23 | 1.3% |
| 2 | 0.025 | 0.0307 | 2.18 | 2.3% |
| 4 | 0.05 | 0.0205 | 6.55 | 6.8% |
| 8 | 0.1 | 0.0205 | 13.11 | 13.6% |
| 16 | 0.2 | 0.0225 | 23.9 | 24.7% |
| 32 | 0.4 | 0.0276 | 38.84 | 40.2% |
| 40 | 0.5 | 0.04 | 33.55 | 34.7% |
| 80 | 1.0 | 0.041 | 65.54 | 67.8% |
| 81 | 1.012 | 0.0673 | 40.36 | 41.7% |
| 160 | 2.0 | 0.0635 | 84.56 | 87.4% |
| 240 | 3.0 | 0.1113 | 72.38 | 74.8% |

## Tile census (128x128 tiles, 80 SMs)

Active tiles per weight matrix at each density, and that count as a fraction of the SM count.

| weight | shape | tiles | active @ 0.01 | active @ 0.05 | active @ 0.1 |
|---|---|---:|---:|---:|---:|
| q_proj | 1536x1536 | 144 | 1 (0.01x SMs) | 7 (0.09x SMs) | 14 (0.17x SMs) |
| k_proj | 256x1536 | 24 | 1 (0.01x SMs) | 1 (0.01x SMs) | 2 (0.03x SMs) |
| v_proj | 256x1536 | 24 | 1 (0.01x SMs) | 1 (0.01x SMs) | 2 (0.03x SMs) |
| o_proj | 1536x1536 | 144 | 1 (0.01x SMs) | 7 (0.09x SMs) | 14 (0.17x SMs) |
| gate_proj | 8960x1536 | 840 | 8 (0.1x SMs) | 42 (0.53x SMs) | 84 (1.05x SMs) |
| up_proj | 8960x1536 | 840 | 8 (0.1x SMs) | 42 (0.53x SMs) | 84 (1.05x SMs) |
| down_proj | 1536x8960 | 840 | 8 (0.1x SMs) | 42 (0.53x SMs) | 84 (1.05x SMs) |

## Go / no-go (plan, section 5)

| check | value | result |
|---|---|---|
| 1. ceiling: full / dx_only >= 1.25 | 1.841 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.956 | **PASS** |
| 3. H2: throughput at <= 80 tiles < 50% of dense | mean 38.4% over 1-80 tiles (max 67.8% at 80; 67.8% at exactly 80 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.759 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.044 | pass |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 5.7% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 22.9% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 31.5% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

