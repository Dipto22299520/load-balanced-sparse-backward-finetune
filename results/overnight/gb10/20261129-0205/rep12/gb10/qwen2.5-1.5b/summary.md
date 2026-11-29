# Phase 0 report

- GPU: **NVIDIA GB10** (48 SMs)
- model: `Qwen/Qwen2.5-1.5B` | batch 2 x seq 1024 (2048 tokens) | bf16 | grad-ckpt off
- torch 2.10.0+cu128 (CUDA 12.8), transformers 5.24.1, peft 0.22.0
- attention: SDPA backend `flash`
- results folder: `results/overnight/gb10/20261129-0205/rep12/gb10/qwen2.5-1.5b`

## Step time

| run | step ms | tokens/s | peak GiB | vs full | GPU busy | matmul | attention | optimizer | other | memcpy/memset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 636.7 | 3,217 | 18.38 | 1.00 | 87% | 247.8 | 15.7 | 142.5 | 139.5 | 6.5 |
| dx_only | 408.7 | 5,011 | 10.96 | 0.64 | 79% | 174.2 | 15.6 | n/a | 127.0 | 6.4 |
| lora r=16 | 577.9 | 3,544 | 12.37 | 0.91 | 85% | 248.4 | 15.7 | 4.4 | 213.9 | 6.3 |
| top_k 4 | 275.5 | 7,434 | 8.44 | 0.43 | 82% | 124.9 | 5.2 | 17.3 | 78.7 | 0.9 |
| masked 0.01 | 595.9 | 3,437 | 17.17 | 0.94 | 83% | 242.2 | 15.5 | 101.6 | 127.8 | 6.3 |
| masked 0.05 | 593.7 | 3,450 | 17.17 | 0.93 | 82% | 233.3 | 15.4 | 101.4 | 127.8 | 6.3 |
| masked 0.1 | 601.9 | 3,403 | 17.17 | 0.95 | 82% | 244.4 | 16.3 | 101.4 | 128.0 | 6.3 |

Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.

## Ratios

| ratio | value |
|---|---:|
| full / dx_only | 1.558 |
| dW + optimizer share of full step | 0.358 |
| lora / dx_only | 1.414 |
| full / lora | 1.102 |
| top_k 4 / full | 0.433 |
| masked 0.01 / full | 0.936 |
| masked 0.05 / full | 0.932 |
| masked 0.1 / full | 0.945 |

## Wave sweep (M = 2048 tokens, tile 128, 48 SMs)

Dense reference dW 8192x2048: 0.700 ms, 98.1 TFLOP/s.

| active tiles | tiles / SM | ms | TFLOP/s | % of dense |
|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.0134 | 5.02 | 5.1% |
| 2 | 0.042 | 0.0134 | 10.01 | 10.2% |
| 4 | 0.083 | 0.0155 | 17.37 | 17.7% |
| 8 | 0.167 | 0.0412 | 13.03 | 13.3% |
| 16 | 0.333 | 0.0256 | 41.89 | 42.7% |
| 24 | 0.5 | 0.0912 | 17.65 | 18.0% |
| 32 | 0.667 | 0.0399 | 53.84 | 54.9% |
| 48 | 1.0 | 0.0829 | 38.84 | 39.6% |
| 49 | 1.021 | 0.1003 | 32.78 | 33.4% |
| 96 | 2.0 | 0.253 | 25.46 | 25.9% |
| 144 | 3.0 | 0.3596 | 26.88 | 27.4% |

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
| 1. ceiling: full / dx_only >= 1.25 | 1.558 | **PASS** |
| 2. H1: masked-5% step >= 0.9 x full step | 0.932 | **PASS** |
| 3. H2: throughput at <= 48 tiles < 50% of dense | mean 34.9% over 1-48 tiles (max 58.1% at 34; 39.6% at exactly 48 = one full wave) | **PASS** |
| info: one launch per weight at density 0.01 (1-8 tiles each) | 10.8% of dense | - |
| info: one launch per weight at density 0.05 (1-42 tiles each) | 33.4% of dense | - |
| info: one launch per weight at density 0.1 (2-84 tiles each) | 26.6% of dense | - |

**Verdict: GO: all three Phase 0 conditions hold.**

The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive one-block-per-tile kernel in H2.

