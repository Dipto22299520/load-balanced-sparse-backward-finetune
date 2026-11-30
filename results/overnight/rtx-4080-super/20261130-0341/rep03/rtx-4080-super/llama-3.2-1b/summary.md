# Phase 0 report

- GPU: **NVIDIA GeForce RTX 4080 SUPER** (80 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.8.4), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `cudnn`
- results folder: `results\overnight\rtx-4080-super\20261130-0341\rep03\rtx-4080-super\llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 268.4 | 7,630 | 13.70 | 1.00 | 98% | 150.3 | 8.0 | 58.1 | 47.2 | 0.8 |
| dense_linears | 241.3 | 8,488 | 12.44 | 0.90 | 98% | 140.2 | 8.1 | 45.6 | 42.8 | 0.8 |
| dx_only | 156.9 | 13,056 | 8.09 | 0.58 | 98% | 101.1 | 8.0 | n/a | 43.1 | 0.9 |
| lora r=16 | 184.1 | 11,124 | 8.88 | 0.69 | 97% | 111.8 | 8.0 | 1.7 | 56.4 | 0.8 |
| top_k 4 | 127.4 | 16,076 | 7.48 | 0.47 | 98% | 80.7 | 3.5 | 11.4 | 29.2 | 0.2 |
| masked 0.01 | 248.0 | 8,258 | 12.44 | 0.92 | 98% | 140.0 | 8.0 | 45.8 | 49.2 | 0.8 |
| masked 0.05 | 249.6 | 8,206 | 12.44 | 0.93 | 98% | 140.5 | 8.0 | 45.7 | 49.2 | 0.8 |
| masked 0.1 | 247.9 | 8,260 | 12.44 | 0.92 | 98% | 140.0 | 8.0 | 45.7 | 49.3 | 0.8 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.711 |
| dW + optimizer share of full step | 0.416 |
| lora / dx_only | 1.174 |
| full / lora | 1.458 |
| top_k 4 / full | 0.475 |
| masked 0.01 / full | 0.924 |
| masked 0.05 / full | 0.930 |
| masked 0.1 / full | 0.924 |
| dense_linears / full | 0.899 |
| masked 0.01 / dense_linears | 1.028 |
| masked 0.05 / dense_linears | 1.034 |
| masked 0.1 / dense_linears | 1.028 |
| masked 0.05 / dx_only | 1.591 |

## Wave sweep (M = 2048 tokens, tile 128, 80 SMs)

Dense reference dW 8192x2048: 0.688 ms, 99.9 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.013 | 0.0275 | 2.44 | 2.4% |
| 2 | 0.025 | 0.0283 | 4.74 | 4.8% |
| 4 | 0.05 | 0.0309 | 8.7 | 8.7% |
| 8 | 0.1 | 0.0256 | 20.95 | 21.0% |
| 16 | 0.2 | 0.0325 | 33.01 | 33.1% |
| 32 | 0.4 | 0.044 | 48.77 | 48.8% |
| 40 | 0.5 | 0.0522 | 51.4 | 51.5% |
| 80 | 1.0 | 0.0672 | 79.93 | 80.0% |
| 81 | 1.012 | 0.0888 | 61.18 | 61.3% |
| 160 | 2.0 | 0.1556 | 68.99 | 69.1% |
| 240 | 3.0 | 0.2469 | 65.24 | 65.3% |

## Tile census (128x128 tiles, 80 SMs)

Active tiles per weight matrix at each density, and that count as a fraction of the SM count.

| weight | shape | tiles | active @ 0.01 | active @ 0.05 | active @ 0.1 |
|---|---|---:|---:|---:|---:|
| q_proj | 2048x2048 | 256 | 3 (0.04x SMs) | 13 (0.16x SMs) | 26 (0.33x SMs) |
| k_proj | 512x2048 | 64 | 1 (0.01x SMs) | 3 (0.04x SMs) | 6 (0.07x SMs) |
| v_proj | 512x2048 | 64 | 1 (0.01x SMs) | 3 (0.04x SMs) | 6 (0.07x SMs) |
| o_proj | 2048x2048 | 256 | 3 (0.04x SMs) | 13 (0.16x SMs) | 26 (0.33x SMs) |
| gate_proj | 8192x2048 | 1024 | 10 (0.12x SMs) | 51 (0.64x SMs) | 102 (1.27x SMs) |
| up_proj | 8192x2048 | 1024 | 10 (0.12x SMs) | 51 (0.64x SMs) | 102 (1.27x SMs) |
| down_proj | 2048x8192 | 1024 | 10 (0.12x SMs) | 51 (0.64x SMs) | 102 (1.27x SMs) |

## Go / no-go (plan, section 5)

| check | value | result |
|---|---|---|
| 1. ceiling: full / dx_only >= 1.25 | 1.711 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.930 | **PASS** |
| 3. H2: throughput at <= 80 tiles < 50% of dense | mean 47.9% over 1-80 tiles (max 81.3% at 78; 80.0% at exactly 80 = one full wave) | **PASS** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.591 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.034 | pass |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 13.4% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 39.1% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 59.9% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

