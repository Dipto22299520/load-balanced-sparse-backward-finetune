# Overnight Phase 0 validation

- GPU: **NVIDIA GB10**
- started 2026-11-29T08:44:39, ran 0.8 h
- selftest: **pass**
- 20 timed steps per run, wave sweep with 50 reps per point
- runs: 12 sweeps, 0 with a failed stage

## meta-llama/Llama-3.2-1B

6 repeats | setting: batch 2, grad-ckpt off | attention: flash

| metric | mean | std | min | max | CV |
|---|---:|---:|---:|---:|---:|
| full step ms | 515.1 | 8.8 | 501.7 | 525.3 | 1.7% |
| dense_linears step ms | 445.1 | 7.0 | 438.1 | 456.8 | 1.6% |
| dx_only step ms | 322.3 | 7.2 | 318.9 | 336.9 | 2.2% |
| lora step ms | n/a | | | | |
| top_k_k4 step ms | n/a | | | | |
| masked_d0.01 step ms | 463.1 | 6.6 | 456.5 | 472.8 | 1.4% |
| masked_d0.05 step ms | 467.0 | 11.2 | 456.1 | 485.8 | 2.4% |
| masked_d0.1 step ms | 473.0 | 6.5 | 464.2 | 481.4 | 1.4% |
| **full / dx_only** | 1.599 | 0.029 | 1.559 | 1.633 | 1.8% |
| **masked 0.05 / full** | 0.907 | 0.027 | 0.875 | 0.941 | 2.9% |
| **masked 0.01 / full** | 0.899 | 0.012 | 0.885 | 0.916 | 1.4% |
| **masked 0.1 / full** | 0.918 | 0.020 | 0.888 | 0.946 | 2.2% |
| **full / lora** | n/a | | | | |
| **lora / dx_only** | n/a | | | | |
| **top_k 4 / full** | n/a | | | | |
| **dense_linears / full** | 0.864 | 0.023 | 0.847 | 0.911 | 2.7% |
| **masked 0.05 / dense_linears** | 1.050 | 0.036 | 1.000 | 1.097 | 3.4% |
| **masked 0.05 / dx_only** | 1.450 | 0.051 | 1.377 | 1.523 | 3.5% |
| wave mean over 1..SMs tiles | 35.9% | 0.4% | 35.3% | 36.4% | 1.1% |
| wave at exactly SMs tiles | 37.5% | 0.6% | 36.7% | 38.5% | 1.7% |

| check | results across repeats |
|---|---|
| 1. ceiling | PASS x6 |
| 2. H1 | FAIL x3, PASS x3 |
| 3. H2 | PASS x6 |
| 1b. ceiling over masked FT | pass x6 |
| 2b. H1, same weights trained | pass x6 |
| **verdict** | **GO** x3, **HOLD** x3 |

full-FT step ms in run order (drift / throttling check): 508, 502, 525, 516, 518, 521
runs with a noisy stage (slowest step > 1.5x median): 0

## Qwen/Qwen2.5-1.5B

6 repeats | setting: batch 2, grad-ckpt off | attention: flash

| metric | mean | std | min | max | CV |
|---|---:|---:|---:|---:|---:|
| full step ms | 641.4 | 5.9 | 633.5 | 648.4 | 0.9% |
| dense_linears step ms | 572.6 | 3.2 | 568.1 | 577.4 | 0.6% |
| dx_only step ms | 407.7 | 2.7 | 404.4 | 412.2 | 0.7% |
| lora step ms | n/a | | | | |
| top_k_k4 step ms | n/a | | | | |
| masked_d0.01 step ms | 595.6 | 5.6 | 590.8 | 605.9 | 0.9% |
| masked_d0.05 step ms | 594.4 | 3.7 | 591.2 | 601.4 | 0.6% |
| masked_d0.1 step ms | 598.7 | 8.9 | 589.1 | 610.7 | 1.5% |
| **full / dx_only** | 1.574 | 0.019 | 1.552 | 1.603 | 1.2% |
| **masked 0.05 / full** | 0.927 | 0.010 | 0.916 | 0.942 | 1.1% |
| **masked 0.01 / full** | 0.929 | 0.010 | 0.913 | 0.941 | 1.1% |
| **masked 0.1 / full** | 0.933 | 0.012 | 0.923 | 0.957 | 1.3% |
| **full / lora** | n/a | | | | |
| **lora / dx_only** | n/a | | | | |
| **top_k 4 / full** | n/a | | | | |
| **dense_linears / full** | 0.893 | 0.011 | 0.876 | 0.903 | 1.2% |
| **masked 0.05 / dense_linears** | 1.038 | 0.010 | 1.025 | 1.052 | 1.0% |
| **masked 0.05 / dx_only** | 1.458 | 0.013 | 1.436 | 1.471 | 0.9% |
| wave mean over 1..SMs tiles | 35.3% | 0.6% | 34.4% | 36.2% | 1.7% |
| wave at exactly SMs tiles | 37.0% | 1.2% | 35.6% | 38.6% | 3.3% |

| check | results across repeats |
|---|---|
| 1. ceiling | PASS x6 |
| 2. H1 | PASS x6 |
| 3. H2 | PASS x6 |
| 1b. ceiling over masked FT | pass x6 |
| 2b. H1, same weights trained | pass x6 |
| **verdict** | **GO** x6 |

full-FT step ms in run order (drift / throttling check): 641, 638, 648, 640, 648, 633
runs with a noisy stage (slowest step > 1.5x median): 0
