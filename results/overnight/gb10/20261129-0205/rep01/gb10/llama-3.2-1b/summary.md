# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `meta-llama/Llama-3.2-1B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep01/gb10/llama-3.2-1b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 530.2 | 3,863 | 13.70 | 1.00 | 89% | 229.4 | 12.5 | 112.6 | 110.6 | 5.0 |
| dx_only | 352.4 | 5,811 | 8.09 | 0.66 | 80% | 166.5 | 12.5 | n/a | 96.9 | 4.9 |
| lora r=16 | 439.8 | 4,657 | 8.88 | 0.83 | 83% | 199.8 | 12.6 | 2.0 | 147.2 | 4.8 |
| top_k 4 | 262.7 | 7,795 | 7.48 | 0.50 | 83% | 124.6 | 4.7 | 22.4 | 65.7 | 1.2 |
| masked 0.01 | 481.2 | 4,256 | 12.44 | 0.91 | 84% | 215.5 | 13.4 | 75.7 | 96.7 | 4.8 |
| masked 0.05 | 483.0 | 4,240 | 12.44 | 0.91 | 83% | 209.2 | 13.0 | 76.4 | 96.9 | 4.7 |
| masked 0.1 | 481.1 | 4,257 | 12.44 | 0.91 | 82% | 201.9 | 12.9 | 76.2 | 96.9 | 4.8 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.504 |
| dW + optimizer share of full step | 0.335 |
| lora / dx_only | 1.248 |
| full / lora | 1.206 |
| top_k 4 / full | 0.496 |
| masked 0.01 / full | 0.908 |
| masked 0.05 / full | 0.911 |
| masked 0.1 / full | 0.907 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.692 ms, 99.3 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0134 | 5.0 | 5.0% |
| 2 | 0.042 | 0.0137 | 9.8 | 9.9% |
| 4 | 0.083 | 0.0156 | 17.19 | 17.3% |
| 8 | 0.167 | 0.0412 | 13.02 | 13.1% |
| 16 | 0.333 | 0.0268 | 40.09 | 40.4% |
| 24 | 0.5 | 0.0919 | 17.53 | 17.7% |
| 32 | 0.667 | 0.0397 | 54.14 | 54.5% |
| 48 | 1.0 | 0.0861 | 37.39 | 37.7% |
| 49 | 1.021 | 0.1046 | 31.45 | 31.7% |
| 96 | 2.0 | 0.2551 | 25.25 | 25.4% |
| 144 | 3.0 | 0.3593 | 26.9 | 27.1% |

## Tile census (128x128 tiles, 48 SMs)

Active tiles per weight matrix at each density, and that count as a fraction of the SM count.

| weight | shape | tiles | active @ 0.01 | active @ 0.05 | active @ 0.1 |
|---|---|---:|---:|---:|---:|
| q_proj | 2048x2048 | 256 | 3 (0.06x SMs) | 13 (0.27x SMs) | 26 (0.54x SMs) |
| k_proj | 512x2048 | 64 | 1 (0.02x SMs) | 3 (0.06x SMs) | 6 (0.12x SMs) |
| v_proj | 512x2048 | 64 | 1 (0.02x SMs) | 3 (0.06x SMs) | 6 (0.12x SMs) |
| o_proj | 2048x2048 | 256 | 3 (0.06x SMs) | 13 (0.27x SMs) | 26 (0.54x SMs) |
| gate_proj | 8192x2048 | 1024 | 10 (0.21x SMs) | 51 (1.06x SMs) | 102 (2.12x SMs) |
| up_proj | 8192x2048 | 1024 | 10 (0.21x SMs) | 51 (1.06x SMs) | 102 (2.12x SMs) |
| down_proj | 2048x8192 | 1024 | 10 (0.21x SMs) | 51 (1.06x SMs) | 102 (2.12x SMs) |

## Go / no-go (plan, section 5)

| check | value | result |
|---|---|---|
| 1. ceiling: full / dx_only >= 1.25 | 1.504 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.911 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 35.1% over 1-48 tiles (max 60.7% at 36; 37.7% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-10 tiles each) | 12.2% of dense | - |
| info: one launch per weight at density 0.05 (3-51 tiles each) | 30.1% of dense | - |
| info: one launch per weight at density 0.1 (6-102 tiles each) | 23.6% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

