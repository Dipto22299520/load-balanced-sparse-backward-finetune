# Overnight Phase 0 validation

- GPU: **NVIDIA GB10**
- started 2026-11-29T02:05:12, ran 2.1 h
- selftest: **pass**
- 20 timed steps per run, wave sweep with 50 reps per point
- runs: 27 sweeps, 0 with a failed stage

## meta-llama/Llama-3.2-1B

12 repeats | setting: batch 2, grad-ckpt off | attention: flash

| metric | mean | std | min | max | CV |
|---|---:|---:|---:|---:|---:|
| full step ms | 527.6 | 11.1 | 505.0 | 545.4 | 2.1% |
| dx_only step ms | 341.2 | 11.6 | 321.8 | 354.1 | 3.4% |
| lora step ms | 432.5 | 11.4 | 413.7 | 449.2 | 2.6% |
| top_k_k4 step ms | 262.7 | 13.0 | 246.9 | 281.4 | 5.0% |
| masked_d0.01 step ms | 475.1 | 10.1 | 457.9 | 487.9 | 2.1% |
| masked_d0.05 step ms | 467.5 | 11.3 | 457.7 | 490.2 | 2.4% |
| masked_d0.1 step ms | 475.1 | 8.4 | 458.4 | 488.0 | 1.8% |
| **full / dx_only** | 1.547 | 0.038 | 1.502 | 1.628 | 2.5% |
| **masked 0.05 / full** | 0.886 | 0.022 | 0.848 | 0.917 | 2.4% |
| **masked 0.01 / full** | 0.901 | 0.025 | 0.849 | 0.942 | 2.8% |
| **masked 0.1 / full** | 0.901 | 0.024 | 0.848 | 0.924 | 2.6% |
| **full / lora** | 1.221 | 0.033 | 1.177 | 1.272 | 2.7% |
| **lora / dx_only** | 1.268 | 0.027 | 1.233 | 1.313 | 2.1% |
| **top_k 4 / full** | 0.498 | 0.019 | 0.472 | 0.530 | 3.8% |
| wave mean over 1..SMs tiles | 35.6% | 0.5% | 34.9% | 36.3% | 1.4% |
| wave at exactly SMs tiles | 37.3% | 1.2% | 36.0% | 39.9% | 3.3% |

| check | results across repeats |
|---|---|
| 1. ceiling | PASS x12 |
| 2. H1 | FAIL x9, PASS x3 |
| 3. H2 | PASS x12 |
| **verdict** | **GO** x3, **HOLD** x9 |

full-FT step ms in run order (drift / throttling check): 530, 545, 537, 529, 532, 523, 522, 541, 505, 527, 525, 514
runs with a noisy stage (slowest step > 1.5x median): 0

## Qwen/Qwen2.5-1.5B

12 repeats | setting: batch 2, grad-ckpt off | attention: flash

| metric | mean | std | min | max | CV |
|---|---:|---:|---:|---:|---:|
| full step ms | 645.3 | 7.0 | 636.6 | 657.8 | 1.1% |
| dx_only step ms | 415.4 | 8.0 | 407.6 | 434.7 | 1.9% |
| lora step ms | 574.7 | 6.4 | 566.5 | 587.9 | 1.1% |
| top_k_k4 step ms | 280.4 | 8.1 | 266.6 | 291.4 | 2.9% |
| masked_d0.01 step ms | 604.3 | 9.0 | 594.5 | 622.2 | 1.5% |
| masked_d0.05 step ms | 599.0 | 5.5 | 593.2 | 608.3 | 0.9% |
| masked_d0.1 step ms | 600.0 | 5.0 | 594.5 | 608.3 | 0.8% |
| **full / dx_only** | 1.554 | 0.024 | 1.513 | 1.598 | 1.5% |
| **masked 0.05 / full** | 0.928 | 0.012 | 0.911 | 0.954 | 1.3% |
| **masked 0.01 / full** | 0.936 | 0.009 | 0.923 | 0.953 | 1.0% |
| **masked 0.1 / full** | 0.930 | 0.012 | 0.904 | 0.945 | 1.3% |
| **full / lora** | 1.123 | 0.013 | 1.102 | 1.143 | 1.1% |
| **lora / dx_only** | 1.384 | 0.022 | 1.348 | 1.414 | 1.6% |
| **top_k 4 / full** | 0.435 | 0.011 | 0.417 | 0.448 | 2.4% |
| wave mean over 1..SMs tiles | 35.5% | 0.6% | 34.7% | 36.6% | 1.7% |
| wave at exactly SMs tiles | 37.2% | 1.3% | 35.5% | 39.6% | 3.6% |

| check | results across repeats |
|---|---|
| 1. ceiling | PASS x12 |
| 2. H1 | PASS x12 |
| 3. H2 | PASS x12 |
| **verdict** | **GO** x12 |

full-FT step ms in run order (drift / throttling check): 658, 653, 640, 649, 651, 644, 637, 638, 642, 651, 644, 637
runs with a noisy stage (slowest step > 1.5x median): 0

## Variants (meta-llama/Llama-3.2-1B, compared with the mean of the main repeats)

| variant | exit | full / dx_only | masked 0.05 / full | full / lora | wave mean | verdict |
|---|---|---:|---:|---:|---:|---|
| main (mean) | | 1.547 | 0.886 | 1.221 | 35.6% | |
| ckpt | 0 | 1.427 | 0.943 | 1.056 | 36.2% | GO |
| block64 | 0 | 1.540 | 0.900 | 1.233 | 14.8% | HOLD |
| math | 0 | 1.232 | 0.930 | 1.118 | 35.7% | HOLD |
