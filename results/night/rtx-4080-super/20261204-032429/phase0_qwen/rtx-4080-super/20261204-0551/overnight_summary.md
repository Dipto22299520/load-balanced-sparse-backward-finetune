# Overnight Phase 0 validation

- GPU: **NVIDIA GeForce RTX 4080 SUPER**
- started 2026-12-04T05:51:29, ran 0.3 h
- selftest: **skipped**
- 20 timed steps per run, wave sweep with 50 reps per point
- runs: 4 sweeps, 0 with a failed stage

## Qwen/Qwen2.5-1.5B

4 repeats | setting: batch 1, grad-ckpt on | attention: cudnn

| metric | mean | std | min | max | CV |
|---|---:|---:|---:|---:|---:|
| full step ms | 266.2 | 1.5 | 264.6 | 268.3 | 0.6% |
| dense_linears step ms | 246.1 | 0.8 | 245.2 | 246.8 | 0.3% |
| dx_only step ms | 171.5 | 0.5 | 170.9 | 172.2 | 0.3% |
| lora step ms | 332.2 | 2.2 | 330.3 | 335.4 | 0.7% |
| top_k_k4 step ms | 86.7 | 0.4 | 86.3 | 87.3 | 0.5% |
| masked_d0.01 step ms | 256.3 | 1.8 | 255.0 | 258.9 | 0.7% |
| masked_d0.05 step ms | 256.1 | 1.0 | 254.7 | 257.2 | 0.4% |
| masked_d0.1 step ms | 255.5 | 0.7 | 254.7 | 256.4 | 0.3% |
| **full / dx_only** | 1.553 | 0.008 | 1.545 | 1.564 | 0.5% |
| **masked 0.05 / full** | 0.962 | 0.006 | 0.956 | 0.968 | 0.6% |
| **masked 0.01 / full** | 0.963 | 0.010 | 0.951 | 0.973 | 1.0% |
| **masked 0.1 / full** | 0.960 | 0.007 | 0.953 | 0.969 | 0.7% |
| **full / lora** | 0.801 | 0.008 | 0.793 | 0.812 | 1.0% |
| **lora / dx_only** | 1.937 | 0.010 | 1.925 | 1.948 | 0.5% |
| **top_k 4 / full** | 0.326 | 0.001 | 0.324 | 0.328 | 0.4% |
| **dense_linears / full** | 0.924 | 0.004 | 0.919 | 0.929 | 0.5% |
| **masked 0.05 / dense_linears** | 1.041 | 0.002 | 1.038 | 1.042 | 0.2% |
| **masked 0.05 / dx_only** | 1.493 | 0.004 | 1.488 | 1.498 | 0.3% |
| wave mean over 1..SMs tiles | 37.4% | 0.6% | 36.5% | 38.0% | 1.6% |
| wave at exactly SMs tiles | 65.0% | 1.5% | 62.9% | 66.1% | 2.3% |

| check | results across repeats |
|---|---|
| 1. ceiling | PASS x4 |
| 2. H1 | PASS x4 |
| 3. H2 | PASS x4 |
| 1b. ceiling over masked FT | pass x4 |
| 2b. H1, same weights trained | pass x4 |
| **verdict** | **GO** x4 |

full-FT step ms in run order (drift / throttling check): 266, 268, 266, 265
runs with a noisy stage (slowest step > 1.5x median): 4
