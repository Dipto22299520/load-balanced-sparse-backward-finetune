# Phase 0 report

- GPU: **NVIDIA GeForce RTX 4080 SUPER** (80 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8, cuBLAS 12.8.4), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `cudnn`
- results folder: `results\overnight\rtx-4080-super\20261130-0341\rep01\rtx-4080-super\llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 268.1 | 7,639 | 13.70 | 1.00 | 105% | 159.4 | 8.0 | 62.3 | 50.8 | 0.8 |
| dense_linears | 243.8 | 8,401 | 12.44 | 0.91 | 104% | 149.8 | 8.0 | 48.7 | 45.8 | 0.8 |
| dx_only | 156.5 | 13,090 | 8.09 | 0.58 | 101% | 104.1 | 8.2 | n/a | 44.1 | 0.9 |
| lora r=16 | 183.1 | 11,182 | 8.88 | 0.68 | 101% | 117.0 | 8.0 | 1.7 | 57.6 | 0.8 |
| top_k 4 | 126.7 | 16,163 | 7.48 | 0.47 | 100% | 81.1 | 3.5 | 11.9 | 29.3 | 0.2 |
| masked 0.01 | 247.6 | 8,273 | 12.44 | 0.92 | 105% | 148.8 | 8.4 | 49.9 | 52.0 | 0.8 |
| masked 0.05 | 247.6 | 8,273 | 12.44 | 0.92 | 104% | 147.0 | 8.0 | 48.9 | 52.2 | 0.8 |
| masked 0.1 | 247.4 | 8,278 | 12.44 | 0.92 | 104% | 149.4 | 8.0 | 48.3 | 50.5 | 1.2 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.714 |
| dW + optimizer share of full step | 0.416 |
| lora / dx_only | 1.171 |
| full / lora | 1.464 |
| top_k 4 / full | 0.473 |
| masked 0.01 / full | 0.923 |
| masked 0.05 / full | 0.923 |
| masked 0.1 / full | 0.923 |
| dense_linears / full | 0.909 |
| masked 0.01 / dense_linears | 1.015 |
| masked 0.05 / dense_linears | 1.015 |
| masked 0.1 / dense_linears | 1.015 |
| masked 0.05 / dx_only | 1.582 |

## Wave sweep (M = 2048 tokens, tile 128, 80 SMs)

Dense reference dW 8192x2048: 0.685 ms, 100.2 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.013 | 0.0277 | 2.42 | 2.4% |
| 2 | 0.025 | 0.0259 | 5.18 | 5.2% |
| 4 | 0.05 | 0.0307 | 8.74 | 8.7% |
| 8 | 0.1 | 0.0287 | 18.72 | 18.7% |
| 16 | 0.2 | 0.0355 | 30.24 | 30.2% |
| 32 | 0.4 | 0.0407 | 52.8 | 52.7% |
| 40 | 0.5 | 0.0512 | 52.43 | 52.3% |
| 80 | 1.0 | 0.0635 | 84.56 | 84.4% |
| 81 | 1.012 | 0.0829 | 65.54 | 65.4% |
| 160 | 2.0 | 0.1515 | 70.89 | 70.7% |
| 240 | 3.0 | 0.2201 | 73.17 | 73.0% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.714 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.923 | **PASS** |
| 3. H2: throughput at <= 80 tiles < 50% of dense | mean 50.7% over 1-80 tiles (max 84.7% at 79; 84.4% at exactly 80 = one full wave) | **FAIL** |
| 1b. ceiling over masked FT: masked-5% / dx_only >= 1.25 | 1.582 | pass |
| 2b. H1, same weights trained: masked-5% / dense_linears >= 0.9 | 1.015 | pass |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 13.6% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 42.9% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 61.4% of dense | - |

**Verdict: HOLD: not every go condition holds. Look at the failing checks before moving on.**

Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of exactly the weights masked mode trains (every decoder nn.Linear weight).

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

