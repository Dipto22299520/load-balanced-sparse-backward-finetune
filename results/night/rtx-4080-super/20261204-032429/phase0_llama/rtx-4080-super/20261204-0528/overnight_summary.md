# Overnight Phase 0 validation

- GPU: **NVIDIA GeForce RTX 4080 SUPER**
- started 2026-12-04T05:28:16, ran 0.4 h
- selftest: **skipped**
- 20 timed steps per run, wave sweep with 50 reps per point
- runs: 8 sweeps, 0 with a failed stage

## meta-llama/Llama-3.2-1B

6 repeats | setting: batch 2, grad-ckpt off | attention: cudnn

| metric | mean | std | min | max | CV |
|---|---:|---:|---:|---:|---:|
| full step ms | 268.6 | 0.3 | 268.3 | 269.0 | 0.1% |
| dense_linears step ms | 241.3 | 0.3 | 240.9 | 241.8 | 0.1% |
| dx_only step ms | 157.2 | 0.3 | 156.8 | 157.6 | 0.2% |
| lora step ms | 184.1 | 0.1 | 184.0 | 184.3 | 0.1% |
| top_k_k4 step ms | 127.4 | 0.1 | 127.3 | 127.5 | 0.0% |
| masked_d0.01 step ms | 247.9 | 0.1 | 247.8 | 248.1 | 0.0% |
| masked_d0.05 step ms | 248.1 | 0.2 | 247.7 | 248.2 | 0.1% |
| masked_d0.1 step ms | 248.0 | 0.2 | 247.9 | 248.4 | 0.1% |
| **full / dx_only** | 1.709 | 0.004 | 1.703 | 1.714 | 0.2% |
| **masked 0.05 / full** | 0.924 | 0.001 | 0.923 | 0.925 | 0.1% |
| **masked 0.01 / full** | 0.923 | 0.001 | 0.921 | 0.924 | 0.1% |
| **masked 0.1 / full** | 0.923 | 0.001 | 0.922 | 0.924 | 0.1% |
| **full / lora** | 1.459 | 0.002 | 1.457 | 1.462 | 0.1% |
| **lora / dx_only** | 1.171 | 0.002 | 1.169 | 1.175 | 0.2% |
| **top_k 4 / full** | 0.474 | 0.001 | 0.473 | 0.475 | 0.1% |
| **dense_linears / full** | 0.898 | 0.002 | 0.897 | 0.901 | 0.2% |
| **masked 0.05 / dense_linears** | 1.028 | 0.001 | 1.027 | 1.030 | 0.1% |
| **masked 0.05 / dx_only** | 1.578 | 0.003 | 1.575 | 1.582 | 0.2% |
| wave mean over 1..SMs tiles | 47.5% | 1.5% | 45.4% | 49.4% | 3.2% |
| wave at exactly SMs tiles | 79.1% | 7.4% | 64.5% | 85.4% | 9.3% |

| check | results across repeats |
|---|---|
| 1. ceiling | PASS x6 |
| 2. H1 | PASS x6 |
| 3. H2 | PASS x6 |
| 1b. ceiling over masked FT | pass x6 |
| 2b. H1, same weights trained | pass x6 |
| **verdict** | **GO** x6 |

full-FT step ms in run order (drift / throttling check): 268, 269, 269, 268, 269, 268
runs with a noisy stage (slowest step > 1.5x median): 0

## Variants (meta-llama/Llama-3.2-1B, compared with the mean of the main repeats)

| variant | exit | full / dx_only | masked 0.05 / full | masked 0.05 / dense_linears | full / lora | wave mean | verdict |
|---|---|---:|---:|---:|---:|---:|---|
| main (mean) | | 1.709 | 0.924 | 1.028 | 1.459 | 47.5% | |
| ckpt | 0 | 1.569 | 0.933 | 1.023 | 1.256 | 45.5% | GO |
| block64 | 0 | 1.701 | 0.924 | 1.027 | 1.460 | 23.3% | GO |
