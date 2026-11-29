# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep08/gb10/qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 638.0 | 3,210 | 18.38 | 1.00 | 87% | 250.7 | 15.7 | 142.5 | 139.6 | 6.5 |
| dx_only | 408.6 | 5,012 | 10.96 | 0.64 | 79% | 174.8 | 15.5 | n/a | 127.4 | 6.4 |
| lora r=16 | 572.0 | 3,580 | 12.37 | 0.90 | 84% | 241.4 | 15.7 | 4.4 | 214.2 | 6.3 |
| top_k 4 | 277.4 | 7,384 | 8.44 | 0.43 | 81% | 123.2 | 5.1 | 17.2 | 78.6 | 0.9 |
| masked 0.01 | 603.5 | 3,394 | 17.17 | 0.95 | 82% | 243.4 | 15.3 | 101.7 | 127.9 | 6.2 |
| masked 0.05 | 608.3 | 3,366 | 17.17 | 0.95 | 82% | 251.2 | 15.4 | 101.5 | 127.8 | 6.3 |
| masked 0.1 | 595.3 | 3,440 | 17.17 | 0.93 | 82% | 237.5 | 16.0 | 102.0 | 127.8 | 6.3 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.561 |
| dW + optimizer share of full step | 0.360 |
| lora / dx_only | 1.400 |
| full / lora | 1.115 |
| top_k 4 / full | 0.435 |
| masked 0.01 / full | 0.946 |
| masked 0.05 / full | 0.954 |
| masked 0.1 / full | 0.933 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.698 ms, 98.4 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0136 | 4.95 | 5.0% |
| 2 | 0.042 | 0.0134 | 10.01 | 10.2% |
| 4 | 0.083 | 0.0156 | 17.26 | 17.5% |
| 8 | 0.167 | 0.0422 | 12.73 | 12.9% |
| 16 | 0.333 | 0.0258 | 41.68 | 42.3% |
| 24 | 0.5 | 0.0912 | 17.65 | 17.9% |
| 32 | 0.667 | 0.04 | 53.64 | 54.5% |
| 48 | 1.0 | 0.0923 | 34.9 | 35.5% |
| 49 | 1.021 | 0.1077 | 30.53 | 31.0% |
| 96 | 2.0 | 0.2526 | 25.5 | 25.9% |
| 144 | 3.0 | 0.3572 | 27.05 | 27.5% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.561 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.954 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 35.3% over 1-48 tiles (max 63.0% at 37; 35.5% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 10.5% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 33.8% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 26.6% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

