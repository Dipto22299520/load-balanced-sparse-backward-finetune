# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep04/gb10/qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 648.5 | 3,158 | 18.38 | 1.00 | 87% | 260.6 | 15.6 | 142.6 | 138.4 | 6.5 |
| dx_only | 410.2 | 4,993 | 10.96 | 0.63 | 79% | 176.7 | 15.6 | n/a | 126.9 | 6.3 |
| lora r=16 | 573.3 | 3,572 | 12.37 | 0.88 | 85% | 248.6 | 15.6 | 4.4 | 213.5 | 6.2 |
| top_k 4 | 289.3 | 7,079 | 8.44 | 0.45 | 83% | 138.3 | 5.1 | 17.4 | 78.2 | 0.9 |
| masked 0.01 | 601.6 | 3,404 | 17.17 | 0.93 | 82% | 243.7 | 16.3 | 101.8 | 127.0 | 6.3 |
| masked 0.05 | 596.7 | 3,432 | 17.17 | 0.92 | 82% | 237.4 | 15.6 | 101.8 | 127.2 | 6.2 |
| masked 0.1 | 608.3 | 3,367 | 17.17 | 0.94 | 82% | 250.1 | 15.3 | 101.9 | 127.0 | 6.2 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.581 |
| dW + optimizer share of full step | 0.368 |
| lora / dx_only | 1.398 |
| full / lora | 1.131 |
| top_k 4 / full | 0.446 |
| masked 0.01 / full | 0.928 |
| masked 0.05 / full | 0.920 |
| masked 0.1 / full | 0.938 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.702 ms, 97.9 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0134 | 4.99 | 5.1% |
| 2 | 0.042 | 0.0133 | 10.06 | 10.3% |
| 4 | 0.083 | 0.0155 | 17.31 | 17.7% |
| 8 | 0.167 | 0.0419 | 12.8 | 13.1% |
| 16 | 0.333 | 0.0265 | 40.5 | 41.4% |
| 24 | 0.5 | 0.0912 | 17.66 | 18.0% |
| 32 | 0.667 | 0.0398 | 53.95 | 55.1% |
| 48 | 1.0 | 0.0898 | 35.87 | 36.7% |
| 49 | 1.021 | 0.1055 | 31.17 | 31.8% |
| 96 | 2.0 | 0.2501 | 25.76 | 26.3% |
| 144 | 3.0 | 0.3575 | 27.03 | 27.6% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.581 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.920 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 35.7% over 1-48 tiles (max 60.4% at 37; 36.7% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 10.7% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 34.5% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 26.7% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

