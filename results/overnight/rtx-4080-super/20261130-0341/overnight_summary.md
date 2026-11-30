# Overnight Phase 0 validation

- GPU: **NVIDIA GeForce RTX 4080 SUPER**
- started 2026-11-30T03:41:13, ran 0.8 h
- selftest: **pass**
- 20 timed steps per run, wave sweep with 50 reps per point
- runs: 12 sweeps, 0 with a failed stage

## meta-llama/Llama-3.2-1B

6 repeats | setting: batch 2, grad-ckpt off | attention: cudnn

| metric | mean | std | min | max | CV |
|---|---:|---:|---:|---:|---:|
| full step ms | 268.5 | 0.7 | 267.6 | 269.6 | 0.3% |
| dense_linears step ms | 242.9 | 2.2 | 240.2 | 245.7 | 0.9% |
| dx_only step ms | 164.1 | 9.2 | 156.2 | 178.4 | 5.6% |
| lora step ms | 184.7 | 1.7 | 182.6 | 186.3 | 0.9% |
| top_k_k4 step ms | 134.9 | 8.8 | 126.7 | 146.0 | 6.5% |
| masked_d0.01 step ms | 250.0 | 3.5 | 247.6 | 256.5 | 1.4% |
| masked_d0.05 step ms | 249.5 | 2.3 | 247.4 | 252.5 | 0.9% |
| masked_d0.1 step ms | 248.1 | 0.5 | 247.4 | 249.1 | 0.2% |
| **full / dx_only** | 1.641 | 0.087 | 1.505 | 1.714 | 5.3% |
| **masked 0.05 / full** | 0.929 | 0.007 | 0.923 | 0.940 | 0.8% |
| **masked 0.01 / full** | 0.931 | 0.015 | 0.920 | 0.959 | 1.6% |
| **masked 0.1 / full** | 0.924 | 0.004 | 0.920 | 0.931 | 0.4% |
| **full / lora** | 1.454 | 0.010 | 1.441 | 1.465 | 0.7% |
| **lora / dx_only** | 1.128 | 0.052 | 1.044 | 1.174 | 4.6% |
| **top_k 4 / full** | 0.502 | 0.032 | 0.473 | 0.542 | 6.3% |
| **dense_linears / full** | 0.905 | 0.007 | 0.898 | 0.911 | 0.7% |
| **masked 0.05 / dense_linears** | 1.027 | 0.007 | 1.015 | 1.034 | 0.6% |
| **masked 0.05 / dx_only** | 1.524 | 0.072 | 1.415 | 1.591 | 4.7% |
| wave mean over 1..SMs tiles | 49.1% | 1.0% | 47.9% | 50.7% | 2.1% |
| wave at exactly SMs tiles | 80.9% | 3.5% | 74.7% | 84.4% | 4.3% |

| check | results across repeats |
|---|---|
| 1. ceiling | PASS x6 |
| 2. H1 | PASS x6 |
| 3. H2 | FAIL x1, PASS x5 |
| 1b. ceiling over masked FT | pass x6 |
| 2b. H1, same weights trained | pass x6 |
| **verdict** | **HOLD** x1, **GO** x5 |

full-FT step ms in run order (drift / throttling check): 268, 268, 268, 269, 269, 270
runs with a noisy stage (slowest step > 1.5x median): 0

## Qwen/Qwen2.5-1.5B

6 repeats | setting: batch 1, grad-ckpt on | attention: cudnn

| metric | mean | std | min | max | CV |
|---|---:|---:|---:|---:|---:|
| full step ms | 317.3 | 71.5 | 238.0 | 434.6 | 22.5% |
| dense_linears step ms | 330.0 | 110.8 | 217.8 | 470.2 | 33.6% |
| dx_only step ms | 229.2 | 93.9 | 129.3 | 333.6 | 41.0% |
| lora step ms | 366.8 | 150.0 | 171.0 | 616.4 | 40.9% |
| top_k_k4 step ms | 115.2 | 34.3 | 78.8 | 158.6 | 29.8% |
| masked_d0.01 step ms | 313.8 | 85.4 | 228.0 | 473.7 | 27.2% |
| masked_d0.05 step ms | 297.5 | 48.2 | 227.5 | 362.4 | 16.2% |
| masked_d0.1 step ms | 368.1 | 118.3 | 227.1 | 476.5 | 32.1% |
| **full / dx_only** | 1.556 | 0.599 | 0.976 | 2.488 | 38.5% |
| **masked 0.05 / full** | 0.955 | 0.131 | 0.709 | 1.086 | 13.7% |
| **masked 0.01 / full** | 1.004 | 0.235 | 0.697 | 1.419 | 23.4% |
| **masked 0.1 / full** | 1.170 | 0.318 | 0.702 | 1.461 | 27.2% |
| **full / lora** | 0.968 | 0.358 | 0.529 | 1.392 | 37.0% |
| **lora / dx_only** | 1.688 | 0.570 | 0.993 | 2.483 | 33.8% |
| **top_k 4 / full** | 0.367 | 0.094 | 0.241 | 0.480 | 25.5% |
| **dense_linears / full** | 1.047 | 0.294 | 0.690 | 1.409 | 28.1% |
| **masked 0.05 / dense_linears** | 0.949 | 0.177 | 0.692 | 1.147 | 18.6% |
| **masked 0.05 / dx_only** | 1.438 | 0.419 | 0.941 | 1.913 | 29.2% |
| wave mean over 1..SMs tiles | 37.8% | 1.9% | 34.0% | 39.1% | 5.0% |
| wave at exactly SMs tiles | 66.4% | 2.3% | 62.9% | 68.6% | 3.5% |

| check | results across repeats |
|---|---|
| 1. ceiling | NO-GO x3, PASS x3 |
| 2. H1 | FAIL x1, PASS x5 |
| 3. H2 | PASS x6 |
| 1b. ceiling over masked FT | fail x3, pass x3 |
| 2b. H1, same weights trained | fail x2, pass x4 |
| **verdict** | **GO** x2, **HOLD** x1, **NO-GO** x3 |

full-FT step ms in run order (drift / throttling check): 238, 246, 435, 326, 326, 334
runs with a noisy stage (slowest step > 1.5x median): 15
