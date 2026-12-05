# Night run

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | started 2026-12-05T02:02:07 | ran 6.0 h of a 6.0 h budget | **time budget used up**
- jobs: 215 run, 0 with a non-zero exit

| job | what | exit | minutes |
|---|---|---:|---:|
| selftest | self-test (incl. the write-back kernel) | 0 | 0.2 |
| launchcost_start | launch cost at the start (host speed before the long jobs) | 0 | 0.3 |
| tb1_llama_M2048_B128 | tilebench Llama-3.2-1B M=2048 B=128 | 0 | 0.3 |
| tb1_qwen_M1024_B128 | tilebench Qwen2.5-1.5B M=1024 B=128 | 0 | 0.3 |
| wpass_qwen_b1 | Qwen-1.5B batch 1 (CPU-bound: what the CPU-cost cuts are for), 6 repeats | 0 | 15.9 |
| wpass_qwen_b2 | Qwen-1.5B batch 2 with sparse_dw_model (left out of the grouped run), 4 repeats | 0 | 12.9 |
| wpass_qwen3b | Qwen-3B batch 1 with sparse_dw_model (left out of the grouped run), 4 repeats | 0 | 16.2 |
| launchcost_mid | launch cost halfway | 0 | 0.3 |
| wpass_llama | Llama, 6 densities 0.5-20%, 5 repeats | 0 | 23.1 |
| wpass_llama_loop | Llama with the per-weight write-back (--writeback loop): compare sparse_dw_model / dx_only with wpass_llama | 0 | 5.9 |
| wpass_qwen_b1_loop | Qwen-1.5B batch 1 with the per-weight write-back: compare with wpass_qwen_b1 | 0 | 5.2 |
| wpass_llama_b1 | Llama batch 1 (shorter GPU work per step: closer to CPU-bound), 4 repeats | 0 | 12.0 |
| wpass_llama_chain | Llama: masked -> sparse_opt -> sparse_dw -> sparse_dw_model with the grouped write-back | 0 | 8.6 |
| wpass_llama_block64 | Llama, 64x64 tiles (4x the tiles per launch and per write-back) | 0 | 6.3 |
| tb2_llama_M2048_B128 | tilebench Llama-3.2-1B M=2048 B=128 | 0 | 0.3 |
| launchcost_end | launch cost after the main plan | 0 | 0.3 |
| core rounds | 199 jobs | 0 failed | 253 |

## Core rounds (density 0.05; plain names: Llama-3.2-1B): drift and noise over the night

| round | start | dx_only ms | per-weight eff | pooled/all eff | sparse_dw_fused / dx_only | sparse_dw_fused / lora | fused+split eff | sparse_dw_model / lora | sparse_dw_model / sparse_dw_fused | layer+split eff | all+split eff | sparse_dw_model / dx_only | python us | cuda_op us | group_112 us | scatter_112 us | writeback_loop_112 us | CPU perf % | Qwen2.5-1.5B b1 dx_only ms | Qwen2.5-1.5B b1 sparse_dw_fused / dx_only | Qwen2.5-1.5B b1 sparse_dw_model / dx_only | Qwen2.5-1.5B b1 sparse_dw_model / sparse_dw_fused |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 03:50 | 158.1 | 0.354 | 0.412 | 1.057 | 0.909 | 0.272 | 0.912 | 1.004 | 0.505 | 0.695 | 1.061 | 11.2 | 5.9 | 137.4 | 27.5 | 4267.0 | 124.3 | 126.7 | 1.083 | 1.066 | 0.984 |
| 2 | 03:55 | 158.9 | 0.361 | 0.414 | 1.059 | 0.911 | 0.273 | 0.897 | 0.984 | 0.510 | 0.696 | 1.041 | 5.4 | 16.1 | 138.6 | 29.7 | 4273.1 | 119.5 | 129.6 | 1.040 | 1.044 | 1.004 |
| 3 | 04:00 | 161.9 | 0.357 | 0.413 | 1.024 | 0.899 | 0.369 | 0.904 | 1.006 | 0.511 | 0.697 | 1.030 | 11.1 | 16.4 | 135.6 | 27.4 | 4243.4 | 136.2 | 120.1 | 1.131 | 1.149 | 1.016 |
| 4 | 04:05 | 157.6 | 0.353 | 0.411 | 1.057 | 0.899 | 0.271 | 0.906 | 1.008 | 0.508 | 0.693 | 1.065 | 11.3 | 16.1 | 134.7 | 28.4 | 4243.6 | 117.0 | 128.3 | 1.061 | 1.065 | 1.004 |
| 5 | 04:10 | 158.8 | 0.358 | 0.413 | 1.050 | 0.906 | 0.273 | 0.911 | 1.005 | 0.505 | 0.697 | 1.055 | 5.5 | 16.0 | 135.6 | 27.9 | 4224.1 | 121.7 | 125.3 | 1.087 | 1.068 | 0.983 |
| 6 | 04:15 | 158.1 | 0.357 | 0.411 | 1.063 | 0.916 | 0.276 | 0.905 | 0.988 | 0.505 | 0.695 | 1.050 | 11.3 | 16.8 | 134.6 | 28.3 | 4229.2 | 134.9 | 128.6 | 1.078 | 1.047 | 0.972 |
| 7 | 04:20 | 158.0 | 0.360 | 0.413 | 1.051 | 0.902 | 0.274 | 0.916 | 1.016 | 0.506 | 0.696 | 1.067 | 5.4 | 16.0 | 136.8 | 28.1 | 4261.5 | 120.6 | 118.4 | 1.166 | 1.152 | 0.988 |
| 8 | 04:25 | 164.2 | 0.355 | 0.411 | 0.996 | 0.889 | 0.270 | 0.877 | 0.987 | 0.509 | 0.696 | 0.983 | 5.5 | 16.6 | 137.2 | 30.2 | 4257.1 | 117.9 | 128.3 | 1.054 | 1.046 | 0.992 |
| 9 | 04:30 | 158.4 | 0.356 | 0.412 | 1.067 | 0.912 | 0.440 | 0.897 | 0.984 | 0.514 | 0.695 | 1.050 | 11.3 | 16.3 | 134.8 | 27.9 | 4221.9 | 118.9 | 124.6 | 1.089 | 1.093 | 1.004 |
| 10 | 04:35 | 156.3 | 0.369 | 0.421 | 1.066 | 0.903 | 0.277 | 0.902 | 0.999 | 0.522 | 0.711 | 1.065 | 10.9 | 5.7 | 136.0 | 28.4 | 4215.9 | 126.3 | 128.9 | 1.051 | 1.048 | 0.997 |
| 11 | 04:40 | 161.1 | 0.360 | 0.413 | 1.038 | 0.901 | 0.515 | 0.888 | 0.986 | 0.515 | 0.695 | 1.024 | 11.4 | 5.9 | 134.6 | 28.0 | 4235.0 | 119.1 | 126.2 | 1.084 | 1.067 | 0.984 |
| 12 | 04:46 | 159.9 | 0.361 | 0.412 | 1.033 | 0.897 | 0.272 | 0.912 | 1.017 | 0.509 | 0.695 | 1.050 | 11.2 | 5.9 | 135.1 | 30.8 | 4258.1 | 125.7 | 129.6 | 1.053 | 1.040 | 0.988 |
| 13 | 04:51 | 161.1 | 0.361 | 0.413 | 1.028 | 0.898 | 0.515 | 0.902 | 1.005 | 0.517 | 0.710 | 1.033 | 11.3 | 6.0 | 134.6 | 29.4 | 4216.7 | 116.6 | 126.2 | 1.080 | 1.079 | 0.999 |
| 14 | 04:56 | 158.8 | 0.354 | 0.412 | 1.054 | 0.907 | 0.272 | 0.898 | 0.990 | 0.509 | 0.696 | 1.043 | 11.2 | 16.4 | 133.9 | 27.3 | 4232.2 | 124.3 | 125.0 | 1.091 | 1.101 | 1.009 |
| 15 | 05:01 | 156.5 | 0.364 | 0.416 | 1.065 | 0.906 | 0.275 | 0.915 | 1.011 | 0.514 | 0.702 | 1.076 | 11.7 | 16.4 | 136.1 | 28.1 | 4223.8 | 114.1 | 126.2 | 1.089 | 1.066 | 0.980 |
| 16 | 05:06 | 156.0 | 0.358 | 0.412 | 1.057 | 0.891 | 0.393 | 0.905 | 1.015 | 0.510 | 0.696 | 1.073 | 11.3 | 15.9 | 135.4 | 27.3 | 4263.1 | 115.5 | 128.4 | 1.049 | 1.058 | 1.009 |
| 17 | 05:11 | 161.7 | 0.354 | 0.412 | 1.031 | 0.903 | 0.271 | 0.913 | 1.011 | 0.505 | 0.696 | 1.042 | 11.2 | 7.2 | 137.9 | 29.6 | 4224.1 | 119.9 | 124.5 | 1.080 | 1.085 | 1.005 |
| 18 | 05:16 | 157.8 | 0.355 | 0.412 | 1.052 | 0.902 | 0.272 | 0.902 | 1.000 | 0.506 | 0.695 | 1.052 | 5.5 | 15.8 | 135.0 | 28.1 | 4215.6 | 121.3 | 124.7 | 1.079 | 1.076 | 0.997 |
| 19 | 05:21 | 158.7 | 0.357 | 0.414 | 1.034 | 0.893 | 0.276 | 0.913 | 1.022 | 0.507 | 0.697 | 1.057 | 11.5 | 5.8 | 137.3 | 28.0 | 4261.6 | 112.9 | 129.4 | 1.052 | 1.042 | 0.990 |
| 20 | 05:27 | 156.2 | 0.361 | 0.412 | 1.049 | 0.885 | 0.515 | 0.900 | 1.017 | 0.516 | 0.709 | 1.067 | 5.5 | 7.6 | 136.0 | 28.8 | 4268.4 | 121.5 | 124.8 | 1.074 | 1.075 | 1.001 |
| 21 | 05:32 | 156.3 | 0.357 | 0.413 | 1.057 | 0.895 | 0.273 | 0.908 | 1.015 | 0.505 | 0.696 | 1.072 | 5.5 | 5.9 | 135.1 | 29.4 | 4258.2 | 113.8 | 124.9 | 1.086 | 1.095 | 1.008 |
| 22 | 05:37 | 159.3 | 0.361 | 0.413 | 1.040 | 0.899 | 0.517 | 0.915 | 1.018 | 0.517 | 0.712 | 1.058 | 5.4 | 6.7 | 133.3 | 98.3 | 4225.8 | 116.4 | 128.2 | 1.047 | 1.049 | 1.002 |
| 23 | 05:42 | 160.5 | 0.356 | 0.413 | 1.017 | 0.888 | 0.274 | 0.909 | 1.024 | 0.507 | 0.697 | 1.041 | 11.4 | 6.1 | 134.8 | 28.4 | 4235.4 | 116.3 | 127.2 | 1.060 | 1.064 | 1.004 |
| 24 | 05:47 | 160.8 | 0.361 | 0.414 | 1.048 | 0.916 | 0.518 | 0.917 | 1.001 | 0.518 | 0.709 | 1.049 | 11.3 | 16.0 | 136.2 | 27.4 | 4202.0 | 124.5 | 127.4 | 1.061 | 1.077 | 1.015 |
| 25 | 05:52 | 156.1 | 0.354 | 0.411 | 1.081 | 0.910 | 0.266 | 0.904 | 0.993 | 0.510 | 0.692 | 1.074 | 11.3 | 16.0 | 134.2 | 29.6 | 4251.1 | 121.0 | 125.5 | 1.097 | 1.099 | 1.002 |
| 26 | 05:57 | 158.2 | 0.354 | 0.412 | 1.034 | 0.888 | 0.274 | 0.918 | 1.034 | 0.510 | 0.696 | 1.069 | 11.5 | 16.3 | 136.0 | 28.1 | 4251.2 | 112.7 | 126.5 | 1.076 | 1.062 | 0.988 |
| 27 | 06:02 | 155.9 | 0.357 | 0.413 | 1.063 | 0.899 | 0.271 | 0.905 | 1.007 | 0.508 | 0.697 | 1.071 | 11.5 | 6.0 | 136.1 | 28.5 | 4262.4 | 123.3 | 116.5 | 1.179 | 1.167 | 0.989 |
| 28 | 06:07 | 159.4 | 0.360 | 0.413 | 1.056 | 0.911 | 0.274 | 0.903 | 0.992 | 0.509 | 0.695 | 1.047 | 11.2 | 15.8 | 135.2 | 28.1 | 4262.6 | 114.2 | 126.6 | 1.078 | 1.055 | 0.979 |
| 29 | 06:12 | 159.4 | 0.363 | 0.416 | 1.047 | 0.905 | 0.274 | 0.903 | 0.998 | 0.514 | 0.701 | 1.045 | 11.9 | 5.6 | 134.8 | 27.8 | 4235.9 | 120.0 | 127.1 | 1.057 | 1.073 | 1.015 |
| 30 | 06:18 | 160.0 | 0.361 | 0.412 | 1.036 | 0.897 | 0.273 | 0.903 | 1.006 | 0.509 | 0.696 | 1.042 | 11.3 | 5.9 | 136.6 | 27.5 | 4214.9 | 126.4 | 127.6 | 1.064 | 1.070 | 1.006 |
| 31 | 06:23 | 158.5 | 0.354 | 0.412 | 1.049 | 0.904 | 0.272 | 0.902 | 0.998 | 0.510 | 0.693 | 1.047 | 5.4 | 8.2 | 135.3 | 28.1 | 4263.2 | 121.4 | 127.8 | 1.065 | 1.050 | 0.987 |
| 32 | 06:28 | 160.3 | 0.361 | 0.414 | 1.026 | 0.888 | 0.274 | 0.908 | 1.023 | 0.511 | 0.697 | 1.049 | 5.5 | 15.7 | 134.4 | 27.4 | 4188.6 | 121.9 | 126.7 | 1.080 | 1.071 | 0.991 |
| 33 | 06:33 | 161.1 | 0.354 | 0.412 | 1.037 | 0.907 | 0.272 | 0.911 | 1.005 | 0.510 | 0.695 | 1.042 | 11.2 | 6.6 | 139.4 | 30.3 | 4287.1 | 116.4 | 127.1 | 1.061 | 1.059 | 0.999 |
| 34 | 06:38 | 158.5 | 0.356 | 0.414 | 1.053 | 0.906 | 0.273 | 0.900 | 0.994 | 0.505 | 0.696 | 1.046 | 5.5 | 17.8 | 137.7 | 30.4 | 4244.9 | 116.3 | 127.8 | 1.068 | 1.083 | 1.014 |
| 35 | 06:43 | 162.6 | 0.355 | 0.412 | 1.037 | 0.917 | 0.269 | 0.916 | 0.998 | 0.505 | 0.694 | 1.035 | 11.2 | 15.9 | 137.1 | 27.7 | 4245.6 | 119.7 | 120.2 | 1.110 | 1.142 | 1.029 |
| 36 | 06:48 | 158.7 | 0.354 | 0.412 | 1.035 | 0.891 | 0.272 | 0.889 | 0.999 | 0.505 | 0.692 | 1.033 | 5.4 | 16.2 | 135.2 | 29.2 | 4214.2 | 118.8 | 125.7 | 1.093 | 1.066 | 0.976 |
| 37 | 06:53 | 156.5 | 0.362 | 0.414 | 1.039 | 0.883 | 0.368 | 0.883 | 1.000 | 0.507 | 0.697 | 1.039 | 11.1 | 16.1 | 136.9 | 36.9 | 4235.9 | 117.7 | 126.7 | 1.074 | 1.059 | 0.987 |
| 38 | 06:58 | 156.0 | 0.361 | 0.414 | 1.056 | 0.896 | 0.520 | 0.921 | 1.028 | 0.518 | 0.713 | 1.086 | 11.2 | 6.4 | 134.0 | 28.5 | 4250.5 | 119.7 | 118.8 | 1.141 | 1.143 | 1.001 |
| 39 | 07:04 | 158.0 | 0.360 | 0.412 | 1.059 | 0.910 | 0.273 | 0.908 | 0.998 | 0.505 | 0.696 | 1.057 | 11.5 | 5.8 | 134.1 | 28.6 | 4206.1 | 123.6 | 125.8 | 1.074 | 1.083 | 1.008 |
| 40 | 07:09 | 161.4 | 0.354 | 0.412 | 1.032 | 0.903 | 0.272 | 0.913 | 1.011 | 0.510 | 0.696 | 1.043 | 11.1 | 16.4 | 136.5 | 27.8 | 4262.0 | 124.7 | 126.2 | 1.092 | 1.094 | 1.002 |
| 41 | 07:14 | 158.6 | 0.356 | 0.412 | 1.048 | 0.904 | 0.424 | 0.908 | 1.005 | 0.513 | 0.702 | 1.054 | 5.5 | 16.5 | 135.1 | 28.2 | 4228.8 | 115.2 | 127.9 | 1.064 | 1.057 | 0.993 |
| 42 | 07:19 | 158.5 | 0.360 | 0.411 | 1.047 | 0.898 | 0.272 | 0.914 | 1.018 | 0.509 | 0.696 | 1.066 | 11.1 | 6.0 | 134.2 | 30.8 | 4215.1 | 116.8 | 126.3 | 1.090 | 1.066 | 0.978 |
| 43 | 07:24 | 160.4 | 0.355 | 0.412 | 1.014 | 0.886 | 0.274 | 0.904 | 1.021 | 0.508 | 0.695 | 1.035 | 11.1 | 16.5 | 138.1 | 28.4 | 4253.6 | 118.7 | 125.9 | 1.088 | 1.093 | 1.005 |
| 44 | 07:29 | 159.9 | 0.361 | 0.413 | 1.030 | 0.892 | 0.274 | 0.908 | 1.018 | 0.510 | 0.695 | 1.048 | 11.2 | 7.5 | 134.0 | 28.1 | 4258.0 | 112.7 | 127.7 | 1.072 | 1.056 | 0.986 |
| 45 | 07:34 | 157.8 | 0.360 | 0.412 | 1.050 | 0.900 | 0.273 | 0.893 | 0.992 | 0.509 | 0.696 | 1.042 | 11.3 | 16.1 | 137.9 | 29.0 | 4202.7 | 118.9 | 126.1 | 1.063 | 1.085 | 1.020 |
| 46 | 07:39 | 160.0 | 0.353 | 0.411 | 1.037 | 0.899 | 0.270 | 0.909 | 1.011 | 0.509 | 0.690 | 1.048 | 5.5 | 7.0 | 135.2 | 29.3 | 4230.2 | 119.6 | 128.6 | 1.043 | 1.037 | 0.994 |
| 47 | 07:44 | 160.6 | 0.357 | 0.411 | 1.031 | 0.901 | 0.272 | 0.913 | 1.014 | 0.509 | 0.694 | 1.045 | 11.5 | 16.3 | 136.3 | 30.3 | 4205.2 | 114.7 | 124.8 | 1.079 | 1.089 | 1.010 |
| 48 | 07:50 | 160.5 | 0.360 | 0.413 | 1.029 | 0.894 | 0.271 | 0.910 | 1.019 | 0.509 | 0.696 | 1.048 | 11.2 | 5.8 | 68.3 | 11.2 | 2120.3 | 117.2 | 125.6 | 1.068 | 1.069 | 1.001 |
| 49 | 07:55 | 158.6 | 0.360 | 0.412 | 1.061 | 0.918 | 0.274 | 0.914 | 0.996 | 0.509 | 0.696 | 1.057 | 5.5 | 9.9 | 135.8 | 27.6 | 4210.4 | 126.3 | 126.9 | 1.092 | 1.056 | 0.967 |
| 50 | 08:00 | 159.7 | 0.354 | 0.412 | 1.037 | 0.899 | 0.270 | 0.918 | 1.022 | 0.508 | 0.695 | 1.060 | 5.3 | 16.2 | 330.8 | 30.4 | 4210.9 | 108.4 | n/a | n/a | n/a | n/a |
| **mean ± std** | | 159.0 ± 1.9 | 0.358 ± 0.003 | 0.413 ± 0.002 | 1.044 ± 0.016 | 0.901 ± 0.009 | 0.314 ± 0.085 | 0.906 ± 0.009 | 1.006 ± 0.012 | 0.510 ± 0.004 | 0.697 ± 0.005 | 1.051 ± 0.017 | 9.4 ± 2.8 | 11.8 ± 5.0 | 138.3 ± 29.4 | 29.8 ± 10.3 | 4195.4 ± 300.3 | 119.7 ± 5.2 | 126.0 ± 2.8 | 1.079 ± 0.028 | 1.076 ± 0.030 | 0.997 ± 0.013 |

eff = ideal / measured tile dW time (tilebench). Ratios are means of each round's 2 repeats. us = launchcost's CPU time per call (lower is a faster host).

## GPU over the night

723 samples, every 30 s

| field | min | median | max |
|---|---:|---:|---:|
| clocks.current.sm [MHz] | 210 | 2130 | 2790 |
| clocks.current.memory [MHz] | 405 | 11251 | 11251 |
| temperature.gpu | 37 | 43 | 64 |
| power.draw [W] | 7.29 | 47.78 | 299.64 |
| utilization.gpu [%] | 0 | 0 | 100 |
| memory.used [MiB] | 686 | 8419 | 15574 |

clock event reasons (bitmask, count of samples): 0x0000000000000000 x323, 0x0000000000000001 x399, 0x0000000000000004 x1

compute processes seen on the GPU (samples): ApplicationFrameHost.exe x362, Code.exe x362, CrossDeviceResume.exe x362, Notepad.exe x343, SearchHost.exe x362, ShellExperienceHost.exe x362, ShellHost.exe x362, StartMenuExperienceHost.exe x362, WebExperienceHostApp.exe x362, [Insufficient Permissions] x381, explorer.exe x362, msedge.exe x362, msedgewebview2.exe x362, python.exe x688

## Host CPU over the night

power plan at the start: High performance

722 samples, every 30 s. % Processor Performance = actual clock / base clock x 100 (below ~100: the CPU runs below its base clock).

| counter | min | median | max |
|---|---:|---:|---:|
| % Processor Time | 0.4 | 3.7 | 8.4 |
| % Processor Performance | 130.3 | 139.9 | 162.9 |
| Processor Frequency | 3400.0 | 3400.0 | 3400.0 |

mean during each job (the CPU-bound jobs, e.g. Qwen batch 1, slow down when performance drops):

| job | samples | load % | performance % |
|---|---:|---:|---:|
| selftest | 0 | n/a | n/a |
| launchcost_start | 1 | n/a | n/a |
| tb1_llama_M2048_B128 | 0 | n/a | n/a |
| tb1_qwen_M1024_B128 | 1 | 6 | 162 |
| wpass_qwen_b1 | 32 | 4 | 162 |
| wpass_qwen_b2 | 25 | 4 | 142 |
| wpass_qwen3b | 33 | 4 | 138 |
| launchcost_mid | 0 | n/a | n/a |
| wpass_llama | 46 | 4 | 141 |
| wpass_llama_loop | 12 | 4 | 141 |
| wpass_qwen_b1_loop | 11 | 4 | 139 |
| wpass_llama_b1 | 24 | 4 | 141 |
| wpass_llama_chain | 17 | 4 | 142 |
| wpass_llama_block64 | 12 | 4 | 141 |
| tb2_llama_M2048_B128 | 1 | 3 | 142 |
| launchcost_end | 1 | 4 | 147 |
| core01_launchcost | 0 | n/a | n/a |
| core01_tilebench_llama | 1 | 4 | 148 |
| core01_pair_llama | 5 | 4 | 139 |
| core01_pair_qwen_b1 | 4 | 4 | 140 |
| core02_launchcost | 0 | n/a | n/a |
| core02_tilebench_llama | 1 | 3 | 151 |
| core02_pair_llama | 5 | 4 | 139 |
| core02_pair_qwen_b1 | 4 | 4 | 139 |
| core03_launchcost | 0 | n/a | n/a |
| core03_tilebench_llama | 1 | 3 | 143 |
| core03_pair_llama | 5 | 4 | 139 |
| core03_pair_qwen_b1 | 4 | 4 | 140 |
| core04_launchcost | 1 | 3 | 144 |
| core04_tilebench_llama | 0 | n/a | n/a |
| core04_pair_llama | 5 | 4 | 141 |
| core04_pair_qwen_b1 | 4 | 4 | 139 |
| core05_launchcost | 1 | 2 | 138 |
| core05_tilebench_llama | 0 | n/a | n/a |
| core05_pair_llama | 5 | 4 | 140 |
| core05_pair_qwen_b1 | 4 | 4 | 141 |
| core06_launchcost | 1 | 3 | 139 |
| core06_tilebench_llama | 0 | n/a | n/a |
| core06_pair_llama | 5 | 4 | 141 |
| core06_pair_qwen_b1 | 4 | 4 | 140 |
| core07_launchcost | 1 | 3 | 141 |
| core07_tilebench_llama | 0 | n/a | n/a |
| core07_pair_llama | 5 | 4 | 140 |
| core07_pair_qwen_b1 | 5 | 4 | 139 |
| core08_launchcost | 0 | n/a | n/a |
| core08_tilebench_llama | 0 | n/a | n/a |
| core08_pair_llama | 5 | 4 | 139 |
| core08_pair_qwen_b1 | 4 | 4 | 138 |
| core09_launchcost | 0 | n/a | n/a |
| core09_tilebench_llama | 1 | 2 | 145 |
| core09_pair_llama | 5 | 4 | 140 |
| core09_pair_qwen_b1 | 4 | 4 | 139 |
| core10_launchcost | 1 | 2 | 138 |
| core10_tilebench_llama | 0 | n/a | n/a |
| core10_pair_llama | 5 | 4 | 140 |
| core10_pair_qwen_b1 | 4 | 4 | 139 |
| core11_launchcost | 1 | 3 | 142 |
| core11_tilebench_llama | 0 | n/a | n/a |
| core11_pair_llama | 5 | 4 | 141 |
| core11_pair_qwen_b1 | 4 | 4 | 140 |
| core12_launchcost | 1 | 3 | 141 |
| core12_tilebench_llama | 0 | n/a | n/a |
| core12_pair_llama | 5 | 4 | 141 |
| core12_pair_qwen_b1 | 4 | 4 | 140 |
| core13_launchcost | 1 | 3 | 137 |
| core13_tilebench_llama | 0 | n/a | n/a |
| core13_pair_llama | 6 | 4 | 140 |
| core13_pair_qwen_b1 | 4 | 3 | 138 |
| core14_launchcost | 0 | n/a | n/a |
| core14_tilebench_llama | 1 | 4 | 142 |
| core14_pair_llama | 5 | 4 | 139 |
| core14_pair_qwen_b1 | 4 | 4 | 139 |
| core15_launchcost | 1 | 2 | 140 |
| core15_tilebench_llama | 0 | n/a | n/a |
| core15_pair_llama | 5 | 4 | 140 |
| core15_pair_qwen_b1 | 5 | 4 | 138 |
| core16_launchcost | 1 | 3 | 137 |
| core16_tilebench_llama | 0 | n/a | n/a |
| core16_pair_llama | 5 | 4 | 140 |
| core16_pair_qwen_b1 | 4 | 4 | 141 |
| core17_launchcost | 1 | 2 | 142 |
| core17_tilebench_llama | 0 | n/a | n/a |
| core17_pair_llama | 6 | 4 | 141 |
| core17_pair_qwen_b1 | 4 | 4 | 138 |
| core18_launchcost | 0 | n/a | n/a |
| core18_tilebench_llama | 1 | 1 | 146 |
| core18_pair_llama | 5 | 4 | 140 |
| core18_pair_qwen_b1 | 4 | 4 | 140 |
| core19_launchcost | 1 | 2 | 139 |
| core19_tilebench_llama | 0 | n/a | n/a |
| core19_pair_llama | 5 | 4 | 141 |
| core19_pair_qwen_b1 | 4 | 4 | 138 |
| core20_launchcost | 1 | 3 | 141 |
| core20_tilebench_llama | 0 | n/a | n/a |
| core20_pair_llama | 5 | 4 | 141 |
| core20_pair_qwen_b1 | 4 | 4 | 139 |
| core21_launchcost | 1 | 3 | 141 |
| core21_tilebench_llama | 0 | n/a | n/a |
| core21_pair_llama | 5 | 4 | 141 |
| core21_pair_qwen_b1 | 4 | 4 | 140 |
| core22_launchcost | 1 | 3 | 140 |
| core22_tilebench_llama | 0 | n/a | n/a |
| core22_pair_llama | 6 | 4 | 141 |
| core22_pair_qwen_b1 | 4 | 4 | 139 |
| core23_launchcost | 0 | n/a | n/a |
| core23_tilebench_llama | 1 | 2 | 145 |
| core23_pair_llama | 5 | 4 | 140 |
| core23_pair_qwen_b1 | 4 | 4 | 140 |
| core24_launchcost | 0 | n/a | n/a |
| core24_tilebench_llama | 1 | 3 | 145 |
| core24_pair_llama | 5 | 4 | 141 |
| core24_pair_qwen_b1 | 4 | 4 | 140 |
| core25_launchcost | 1 | 2 | 140 |
| core25_tilebench_llama | 1 | 2 | 140 |
| core25_pair_llama | 5 | 4 | 140 |
| core25_pair_qwen_b1 | 4 | 4 | 139 |
| core26_launchcost | 1 | 3 | 139 |
| core26_tilebench_llama | 0 | n/a | n/a |
| core26_pair_llama | 5 | 4 | 141 |
| core26_pair_qwen_b1 | 5 | 4 | 139 |
| core27_launchcost | 1 | 3 | 138 |
| core27_tilebench_llama | 0 | n/a | n/a |
| core27_pair_llama | 5 | 4 | 140 |
| core27_pair_qwen_b1 | 4 | 4 | 139 |
| core28_launchcost | 0 | n/a | n/a |
| core28_tilebench_llama | 1 | 3 | 145 |
| core28_pair_llama | 5 | 4 | 139 |
| core28_pair_qwen_b1 | 4 | 4 | 140 |
| core29_launchcost | 0 | n/a | n/a |
| core29_tilebench_llama | 1 | 2 | 142 |
| core29_pair_llama | 5 | 4 | 140 |
| core29_pair_qwen_b1 | 4 | 4 | 137 |
| core30_launchcost | 1 | 4 | 141 |
| core30_tilebench_llama | 0 | n/a | n/a |
| core30_pair_llama | 5 | 4 | 140 |
| core30_pair_qwen_b1 | 4 | 4 | 139 |
| core31_launchcost | 1 | 4 | 138 |
| core31_tilebench_llama | 0 | n/a | n/a |
| core31_pair_llama | 5 | 4 | 140 |
| core31_pair_qwen_b1 | 4 | 4 | 139 |
| core32_launchcost | 0 | n/a | n/a |
| core32_tilebench_llama | 1 | 4 | 147 |
| core32_pair_llama | 5 | 4 | 139 |
| core32_pair_qwen_b1 | 4 | 4 | 139 |
| core33_launchcost | 0 | n/a | n/a |
| core33_tilebench_llama | 1 | 3 | 141 |
| core33_pair_llama | 5 | 4 | 139 |
| core33_pair_qwen_b1 | 4 | 4 | 138 |
| core34_launchcost | 1 | 3 | 141 |
| core34_tilebench_llama | 0 | n/a | n/a |
| core34_pair_llama | 5 | 4 | 141 |
| core34_pair_qwen_b1 | 4 | 4 | 139 |
| core35_launchcost | 1 | 2 | 140 |
| core35_tilebench_llama | 0 | n/a | n/a |
| core35_pair_llama | 6 | 4 | 139 |
| core35_pair_qwen_b1 | 4 | 4 | 140 |
| core36_launchcost | 0 | n/a | n/a |
| core36_tilebench_llama | 1 | 3 | 144 |
| core36_pair_llama | 5 | 4 | 140 |
| core36_pair_qwen_b1 | 4 | 4 | 138 |
| core37_launchcost | 0 | n/a | n/a |
| core37_tilebench_llama | 1 | 3 | 142 |
| core37_pair_llama | 5 | 4 | 140 |
| core37_pair_qwen_b1 | 4 | 4 | 139 |
| core38_launchcost | 1 | 2 | 138 |
| core38_tilebench_llama | 0 | n/a | n/a |
| core38_pair_llama | 5 | 4 | 140 |
| core38_pair_qwen_b1 | 4 | 4 | 140 |
| core39_launchcost | 1 | 3 | 138 |
| core39_tilebench_llama | 0 | n/a | n/a |
| core39_pair_llama | 5 | 4 | 141 |
| core39_pair_qwen_b1 | 4 | 4 | 141 |
| core40_launchcost | 1 | 3 | 141 |
| core40_tilebench_llama | 0 | n/a | n/a |
| core40_pair_llama | 6 | 4 | 139 |
| core40_pair_qwen_b1 | 4 | 4 | 139 |
| core41_launchcost | 0 | n/a | n/a |
| core41_tilebench_llama | 1 | 3 | 148 |
| core41_pair_llama | 5 | 4 | 139 |
| core41_pair_qwen_b1 | 4 | 4 | 139 |
| core42_launchcost | 1 | 3 | 142 |
| core42_tilebench_llama | 1 | 3 | 142 |
| core42_pair_llama | 5 | 4 | 140 |
| core42_pair_qwen_b1 | 4 | 4 | 140 |
| core43_launchcost | 1 | 3 | 140 |
| core43_tilebench_llama | 0 | n/a | n/a |
| core43_pair_llama | 5 | 4 | 140 |
| core43_pair_qwen_b1 | 4 | 4 | 139 |
| core44_launchcost | 1 | 3 | 140 |
| core44_tilebench_llama | 0 | n/a | n/a |
| core44_pair_llama | 5 | 4 | 140 |
| core44_pair_qwen_b1 | 4 | 4 | 140 |
| core45_launchcost | 1 | 3 | 139 |
| core45_tilebench_llama | 0 | n/a | n/a |
| core45_pair_llama | 5 | 4 | 141 |
| core45_pair_qwen_b1 | 4 | 4 | 141 |
| core46_launchcost | 1 | 4 | 138 |
| core46_tilebench_llama | 0 | n/a | n/a |
| core46_pair_llama | 6 | 4 | 140 |
| core46_pair_qwen_b1 | 4 | 4 | 138 |
| core47_launchcost | 0 | n/a | n/a |
| core47_tilebench_llama | 1 | 2 | 144 |
| core47_pair_llama | 5 | 4 | 140 |
| core47_pair_qwen_b1 | 4 | 4 | 138 |
| core48_launchcost | 1 | 3 | 143 |
| core48_tilebench_llama | 0 | n/a | n/a |
| core48_pair_llama | 5 | 4 | 140 |
| core48_pair_qwen_b1 | 5 | 4 | 139 |
| core49_launchcost | 1 | 4 | 139 |
| core49_tilebench_llama | 0 | n/a | n/a |
| core49_pair_llama | 5 | 4 | 141 |
| core49_pair_qwen_b1 | 5 | 4 | 139 |
| core50_launchcost | 0 | n/a | n/a |
| core50_tilebench_llama | 1 | 3 | 144 |
| core50_pair_llama | 5 | 4 | 140 |

## selftest

self-test (incl. the write-back kernel) | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261205-020207\selftest`

15 passed, 0 skipped, 0 failed

## launchcost_start

launch cost at the start (host speed before the long jobs) | exit 0 | 0.3 min | `results\night\rtx-4080-super\20261205-020207\launchcost_start`

Intel(R) Core(TM) i7-14700K | power plan High performance | load 1.9% | performance 107.7% | GPU NVIDIA GeForce RTX 4080 SUPER

| item | us per call | us per op | what |
|---|---:|---:|---|
| python | 5.5 | 5.53 | pure Python, sum(range(1000)): the host's single-thread speed |
| torch_cpu_op | 2.3 | 2.34 | one PyTorch op on a CPU tensor (dispatcher, no CUDA) |
| cuda_op | 8.4 | 8.39 | one tiny CUDA kernel launched by PyTorch |
| index_select | 7.7 | 7.72 | one index_select (a sparse_dw gather) |
| bmm | 9.3 | 9.32 | one small cuBLAS bmm (a sparse_dw tile matmul) |
| sync | 2.3 | 2.32 | torch.cuda.synchronize() with nothing queued (round trip) |
| fused_1w | 18.0 | 17.96 | tile_dw_fused, one weight (one sparse_dw_fused launch; ~112 per backward) |
| group_7 | 53.6 | 7.65 | TileGroup over 7 weights, check=False (one sparse_dw_layer launch) |
| group_7_checked | 62.9 | 8.99 | the same with check=True (inputs validated) |
| group_112 | 69.4 | 0.62 | TileGroup over 112 weights, check=False (one sparse_dw_model launch) |
| group_112_checked | 178.8 | 1.60 | the same with check=True (inputs validated) |
| set_grad_112 | 67.8 | 0.60 | split a launch's output and set 112 .grad (DeferredWPass.flush) |
| scatter_112 | 12.0 | 0.11 | TileGroup.scatter: the write-back of 112 weights in one launch (--writeback grouped) |
| writeback_loop_112 | 1405.0 | 12.54 | the write-back as one indexed copy per weight, 112 weights (--writeback loop) |
| adamw_112 | 273.1 | 2.44 | fused AdamW step over 112 tile tensors (TileAdamW's step) |
| adamw_1 | 35.5 | 35.45 | fused AdamW step over the same tiles as one tensor |

## tb1_llama_M2048_B128

tilebench Llama-3.2-1B M=2048 B=128 | exit 0 | 0.3 min | `results\night\rtx-4080-super\20261205-020207\tb1_llama_M2048_B128`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 2048 | tile 128 | dense dW 39.25 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.20 | 1.68 (12%) | 0.55 (37%) | 0.52 (39%) | 2.12 | 4.35 |
| 0.01 | 608 | 0.40 | 1.72 (23%) | 1.02 (39%) | 0.98 (41%) | 2.37 | 3.92 |
| 0.02 | 1152 | 0.76 | 2.50 (30%) | 1.95 (39%) | 1.85 (41%) | 3.02 | 4.79 |
| 0.05 | 2960 | 1.96 | 5.37 (36%) | 4.90 (40%) | 4.75 (41%) | 6.70 | 11.57 |
| 0.1 | 5920 | 3.91 | 10.31 (38%) | 9.55 (41%) | 9.48 (41%) | 13.05 | 22.80 |
| 0.2 | 11888 | 7.86 | skipped: gathered tiles do not fit | | | | |

Triton kernels (tiles read in place). fused: one launch per weight, layer: one per decoder layer, all: one for the model, +split: split-K load balancing.

| density | tiles | ideal ms | fused | fused+split | layer | layer+split | all | all+split |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.20 | 3.56 (6%) | 4.93 (4%) | 1.57 (13%) | 1.06 (19%) | 0.56 (36%) | 0.53 (38%) |
| 0.01 | 608 | 0.40 | 2.34 (17%) | 4.97 (8%) | 1.41 (28%) | 1.41 (28%) | 0.91 (44%) | 0.91 (44%) |
| 0.02 | 1152 | 0.76 | 2.60 (29%) | 3.62 (21%) | 2.04 (37%) | 2.04 (37%) | 1.49 (51%) | 1.49 (51%) |
| 0.05 | 2960 | 1.96 | 3.75 (52%) | 3.66 (53%) | 3.67 (53%) | 3.67 (53%) | 2.73 (72%) | 2.74 (71%) |
| 0.1 | 5920 | 3.91 | 6.13 (64%) | 6.28 (62%) | 5.11 (77%) | 5.11 (77%) | 4.15 (94%) | 4.16 (94%) |
| 0.2 | 11888 | 7.86 | 9.96 (79%) | 10.45 (75%) | 10.32 (76%) | 9.36 (84%) | 8.02 (98%) | 8.03 (98%) |


## tb1_qwen_M1024_B128

tilebench Qwen2.5-1.5B M=1024 B=128 | exit 0 | 0.3 min | `results\night\rtx-4080-super\20261205-020207\tb1_qwen_M1024_B128`

NVIDIA GeForce RTX 4080 SUPER | Qwen/Qwen2.5-1.5B | tokens 1024 | tile 128 | dense dW 26.90 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 448 | 0.15 | 2.85 (5%) | 0.47 (32%) | 0.38 (39%) | 3.50 | 7.46 |
| 0.01 | 784 | 0.26 | 2.91 (9%) | 0.78 (34%) | 0.66 (40%) | 3.41 | 7.18 |
| 0.02 | 1652 | 0.56 | 2.53 (22%) | 1.44 (39%) | 1.39 (40%) | 3.99 | 7.74 |
| 0.05 | 3976 | 1.34 | 4.53 (30%) | 3.49 (38%) | 3.30 (41%) | 5.02 | 8.74 |
| 0.1 | 7952 | 2.68 | 7.52 (36%) | 6.69 (40%) | 6.58 (41%) | 8.62 | 14.79 |
| 0.2 | 16016 | 5.39 | 14.40 (37%) | 13.35 (40%) | 13.23 (41%) | 17.19 | 29.10 |

Triton kernels (tiles read in place). fused: one launch per weight, layer: one per decoder layer, all: one for the model, +split: split-K load balancing.

| density | tiles | ideal ms | fused | fused+split | layer | layer+split | all | all+split |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 448 | 0.15 | 3.10 (5%) | 3.11 (5%) | 1.93 (8%) | 1.62 (9%) | 0.44 (34%) | 0.44 (34%) |
| 0.01 | 784 | 0.26 | 3.13 (8%) | 3.11 (8%) | 1.74 (15%) | 1.75 (15%) | 0.66 (40%) | 0.66 (40%) |
| 0.02 | 1652 | 0.56 | 3.28 (17%) | 3.28 (17%) | 2.12 (26%) | 2.12 (26%) | 1.18 (47%) | 1.19 (47%) |
| 0.05 | 3976 | 1.34 | 3.60 (37%) | 3.60 (37%) | 2.98 (45%) | 2.96 (45%) | 1.99 (67%) | 1.99 (67%) |
| 0.1 | 7952 | 2.68 | 5.00 (54%) | 4.99 (54%) | 4.26 (63%) | 4.28 (62%) | 3.04 (88%) | 3.04 (88%) |
| 0.2 | 16016 | 5.39 | 7.49 (72%) | 7.49 (72%) | 7.16 (75%) | 7.26 (74%) | 5.68 (95%) | 5.62 (96%) |


## wpass_qwen_b1

Qwen-1.5B batch 1 (CPU-bound: what the CPU-cost cuts are for), 6 repeats | exit 0 | 15.9 min | `results\night\rtx-4080-super\20261205-020207\wpass_qwen_b1`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_layer, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 6 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count. One launch per weight.
- `sparse_dw_layer`: the W pass deferred: dX at once, then one grouped Triton launch per decoder layer for all of its weights' tiles.
- `sparse_dw_model`: the whole W pass deferred to the end of backward: one grouped launch for every tile of the model (every linear's X and dY stay alive until then).
- tile optimizer write-back: grouped (grouped: one Triton launch for every weight; loop: one indexed copy per weight)
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### Qwen/Qwen2.5-1.5B

batch 1 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 102.5 ± 0.6 | 62.4 ± 0.1 | n/a | 6.91 ± 0.00 |
| lora | 126.5 ± 0.1 | 73.7 ± 0.1 | 2.7 ± 0.0 | 7.67 ± 0.00 |
| sparse_dw_fused_d0.01 | 106.5 ± 0.5 | 64.4 ± 0.1 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_layer_d0.01 | 105.9 ± 0.5 | 63.0 ± 0.1 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_model_d0.01 | 105.2 ± 0.5 | 63.0 ± 0.0 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_fused_d0.05 | 110.5 ± 0.4 | 65.6 ± 0.0 | 4.2 ± 0.0 | 7.96 ± 0.00 |
| sparse_dw_layer_d0.05 | 110.2 ± 0.2 | 64.3 ± 0.0 | 4.2 ± 0.0 | 7.97 ± 0.00 |
| sparse_dw_model_d0.05 | 110.3 ± 2.5 | 64.5 ± 0.9 | 4.2 ± 0.0 | 7.96 ± 0.00 |
| sparse_dw_fused_d0.1 | 114.6 ± 0.3 | 66.8 ± 0.1 | 6.4 ± 0.0 | 8.29 ± 0.00 |
| sparse_dw_layer_d0.1 | 114.3 ± 0.6 | 65.7 ± 0.0 | 6.4 ± 0.0 | 8.28 ± 0.00 |
| sparse_dw_model_d0.1 | 112.9 ± 0.5 | 65.2 ± 0.0 | 6.4 ± 0.0 | 8.27 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.039 ± 0.005 | 1.91 ± 0.09 | n/a |
| 0.05 | n/a | n/a | 1.078 ± 0.010 | 3.11 ± 0.08 | n/a |
| 0.1 | n/a | n/a | 1.117 ± 0.009 | 4.38 ± 0.12 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / masked | gap recovered | sparse_dw_layer / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.033 ± 0.008 | 0.52 ± 0.06 | n/a |
| 0.05 | n/a | n/a | 1.075 ± 0.008 | 1.83 ± 0.08 | n/a |
| 0.1 | n/a | n/a | 1.115 ± 0.007 | 3.22 ± 0.08 | n/a |

sparse_dw_layer / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_layer) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.026 ± 0.007 | 0.52 ± 0.08 | n/a |
| 0.05 | n/a | n/a | 1.076 ± 0.020 | 2.07 ± 0.87 | n/a |
| 0.1 | n/a | n/a | 1.101 ± 0.006 | 2.79 ± 0.08 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / sparse_dw_fused | sparse_dw_model / sparse_dw_fused | sparse_dw_model / sparse_dw_layer |
|---:|---:|---:|---:|
| 0.01 | 0.994 ± 0.006 | 0.987 ± 0.006 | 0.993 ± 0.006 |
| 0.05 | 0.997 ± 0.004 | 0.998 ± 0.023 | 1.001 ± 0.023 |
| 0.1 | 0.998 ± 0.004 | 0.986 ± 0.004 | 0.988 ± 0.002 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_layer / lora | sparse_dw_fused / lora |
|---:|---:|---:|---:|
| 0.01 | 0.831 ± 0.003 | 0.837 ± 0.004 | 0.842 ± 0.004 |
| 0.05 | 0.872 ± 0.019 | 0.871 ± 0.002 | 0.874 ± 0.003 |
| 0.1 | 0.893 ± 0.004 | 0.904 ± 0.005 | 0.906 ± 0.003 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## wpass_qwen_b2

Qwen-1.5B batch 2 with sparse_dw_model (left out of the grouped run), 4 repeats | exit 0 | 12.9 min | `results\night\rtx-4080-super\20261205-020207\wpass_qwen_b2`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 4 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count. One launch per weight.
- `sparse_dw_model`: the whole W pass deferred to the end of backward: one grouped launch for every tile of the model (every linear's X and dY stay alive until then).
- tile optimizer write-back: grouped (grouped: one Triton launch for every weight; loop: one indexed copy per weight)
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### Qwen/Qwen2.5-1.5B

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 200.1 ± 0.6 | 124.5 ± 0.2 | n/a | 10.96 ± 0.00 |
| lora | 250.4 ± 0.9 | 156.8 ± 9.2 | 3.0 ± 0.2 | 12.37 ± 0.00 |
| sparse_dw_fused_d0.01 | 205.4 ± 0.9 | 126.5 ± 0.5 | 1.5 ± 0.0 | 12.32 ± 0.00 |
| sparse_dw_model_d0.01 | 204.9 ± 2.6 | 126.9 ± 2.6 | 1.5 ± 0.0 | 12.32 ± 0.00 |
| sparse_dw_fused_d0.05 | 210.7 ± 0.5 | 129.2 ± 0.0 | 4.2 ± 0.0 | 12.65 ± 0.00 |
| sparse_dw_model_d0.05 | 208.6 ± 0.3 | 128.0 ± 0.1 | 4.2 ± 0.0 | 12.66 ± 0.00 |
| sparse_dw_fused_d0.1 | 215.5 ± 0.4 | 132.1 ± 0.1 | 6.4 ± 0.0 | 12.97 ± 0.00 |
| sparse_dw_model_d0.1 | 212.7 ± 0.4 | 130.0 ± 0.2 | 6.4 ± 0.0 | 12.97 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.026 ± 0.002 | 2.02 ± 0.49 | n/a |
| 0.05 | n/a | n/a | 1.053 ± 0.005 | 4.69 ± 0.14 | n/a |
| 0.1 | n/a | n/a | 1.077 ± 0.002 | 7.60 ± 0.13 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.024 ± 0.016 | 2.46 ± 2.59 | n/a |
| 0.05 | n/a | n/a | 1.042 ± 0.003 | 3.52 ± 0.21 | n/a |
| 0.1 | n/a | n/a | 1.063 ± 0.005 | 5.50 ± 0.11 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / sparse_dw_fused |
|---:|---:|
| 0.01 | 0.998 ± 0.017 |
| 0.05 | 0.990 ± 0.003 |
| 0.1 | 0.987 ± 0.003 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_fused / lora |
|---:|---:|---:|
| 0.01 | 0.818 ± 0.013 | 0.820 ± 0.002 |
| 0.05 | 0.833 ± 0.003 | 0.841 ± 0.004 |
| 0.1 | 0.849 ± 0.004 | 0.860 ± 0.002 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## wpass_qwen3b

Qwen-3B batch 1 with sparse_dw_model (left out of the grouped run), 4 repeats | exit 0 | 16.2 min | `results\night\rtx-4080-super\20261205-020207\wpass_qwen3b`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 4 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count. One launch per weight.
- `sparse_dw_model`: the whole W pass deferred to the end of backward: one grouped launch for every tile of the model (every linear's X and dY stay alive until then).
- tile optimizer write-back: grouped (grouped: one Triton launch for every weight; loop: one indexed copy per weight)
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### Qwen/Qwen2.5-3B

batch 1 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 192.6 ± 2.0 | 131.6 ± 0.3 | n/a | 11.11 ± 0.00 |
| lora | 235.8 ± 1.6 | 241.6 ± 4.6 | 5.8 ± 0.4 | 12.33 ± 0.00 |
| sparse_dw_fused_d0.01 | 194.6 ± 0.6 | 145.7 ± 3.8 | 3.1 ± 0.1 | 12.31 ± 0.00 |
| sparse_dw_model_d0.01 | 196.9 ± 2.1 | 137.5 ± 1.4 | 2.8 ± 0.0 | 12.31 ± 0.00 |
| sparse_dw_fused_d0.05 | 201.9 ± 0.5 | 145.9 ± 6.3 | 7.6 ± 0.3 | 12.94 ± 0.00 |
| sparse_dw_model_d0.05 | 200.3 ± 0.9 | 136.5 ± 1.3 | 7.2 ± 0.1 | 12.94 ± 0.00 |
| sparse_dw_fused_d0.1 | 212.6 ± 2.2 | 150.0 ± 7.5 | 15.1 ± 0.7 | 13.71 ± 0.00 |
| sparse_dw_model_d0.1 | 209.7 ± 0.7 | 140.3 ± 2.2 | 13.8 ± 0.3 | 13.69 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.010 ± 0.011 | 14.10 ± 3.96 | n/a |
| 0.05 | n/a | n/a | 1.048 ± 0.012 | 14.28 ± 6.08 | n/a |
| 0.1 | n/a | n/a | 1.104 ± 0.018 | 18.33 ± 7.37 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.023 ± 0.014 | 5.84 ± 1.52 | n/a |
| 0.05 | n/a | n/a | 1.040 ± 0.009 | 4.86 ± 1.22 | n/a |
| 0.1 | n/a | n/a | 1.089 ± 0.013 | 8.68 ± 2.35 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / sparse_dw_fused |
|---:|---:|
| 0.01 | 1.012 ± 0.013 |
| 0.05 | 0.992 ± 0.006 |
| 0.1 | 0.987 ± 0.008 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_fused / lora |
|---:|---:|---:|
| 0.01 | 0.835 ± 0.013 | 0.825 ± 0.006 |
| 0.05 | 0.850 ± 0.005 | 0.856 ± 0.005 |
| 0.1 | 0.889 ± 0.004 | 0.902 ± 0.009 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## launchcost_mid

launch cost halfway | exit 0 | 0.3 min | `results\night\rtx-4080-super\20261205-020207\launchcost_mid`

Intel(R) Core(TM) i7-14700K | power plan High performance | load 2.7% | performance 116.4% | GPU NVIDIA GeForce RTX 4080 SUPER

| item | us per call | us per op | what |
|---|---:|---:|---|
| python | 11.3 | 11.33 | pure Python, sum(range(1000)): the host's single-thread speed |
| torch_cpu_op | 8.4 | 8.45 | one PyTorch op on a CPU tensor (dispatcher, no CUDA) |
| cuda_op | 16.4 | 16.39 | one tiny CUDA kernel launched by PyTorch |
| index_select | 20.2 | 20.21 | one index_select (a sparse_dw gather) |
| bmm | 30.8 | 30.80 | one small cuBLAS bmm (a sparse_dw tile matmul) |
| sync | 6.1 | 6.12 | torch.cuda.synchronize() with nothing queued (round trip) |
| fused_1w | 15.5 | 15.46 | tile_dw_fused, one weight (one sparse_dw_fused launch; ~112 per backward) |
| group_7 | 46.8 | 6.69 | TileGroup over 7 weights, check=False (one sparse_dw_layer launch) |
| group_7_checked | 63.3 | 9.04 | the same with check=True (inputs validated) |
| group_112 | 71.9 | 0.64 | TileGroup over 112 weights, check=False (one sparse_dw_model launch) |
| group_112_checked | 174.3 | 1.56 | the same with check=True (inputs validated) |
| set_grad_112 | 211.7 | 1.89 | split a launch's output and set 112 .grad (DeferredWPass.flush) |
| scatter_112 | 11.6 | 0.10 | TileGroup.scatter: the write-back of 112 weights in one launch (--writeback grouped) |
| writeback_loop_112 | 1296.0 | 11.57 | the write-back as one indexed copy per weight, 112 weights (--writeback loop) |
| adamw_112 | 246.8 | 2.20 | fused AdamW step over 112 tile tensors (TileAdamW's step) |
| adamw_1 | 87.8 | 87.78 | fused AdamW step over the same tiles as one tensor |

## wpass_llama

Llama, 6 densities 0.5-20%, 5 repeats | exit 0 | 23.1 min | `results\night\rtx-4080-super\20261205-020207\wpass_llama`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 5 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count. One launch per weight.
- `sparse_dw_model`: the whole W pass deferred to the end of backward: one grouped launch for every tile of the model (every linear's X and dY stay alive until then).
- tile optimizer write-back: grouped (grouped: one Triton launch for every weight; loop: one indexed copy per weight)
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### meta-llama/Llama-3.2-1B

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 158.8 ± 3.1 | 100.9 ± 0.2 | n/a | 8.09 ± 0.00 |
| dense_linears | 240.4 ± 0.2 | 139.8 ± 0.3 | 45.5 ± 0.1 | 12.44 ± 0.00 |
| lora | 184.2 ± 1.2 | 115.7 ± 9.0 | 1.8 ± 0.1 | 8.88 ± 0.00 |
| sparse_dw_fused_d0.005 | 164.4 ± 2.0 | 101.6 ± 0.3 | 1.0 ± 0.0 | 8.84 ± 0.00 |
| sparse_dw_model_d0.005 | 165.8 ± 1.6 | 101.2 ± 0.1 | 1.0 ± 0.0 | 8.84 ± 0.00 |
| sparse_dw_fused_d0.01 | 164.7 ± 1.9 | 101.9 ± 0.3 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_model_d0.01 | 167.1 ± 2.7 | 101.6 ± 0.1 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_fused_d0.02 | 164.0 ± 1.8 | 102.1 ± 0.2 | 1.7 ± 0.0 | 8.92 ± 0.00 |
| sparse_dw_model_d0.02 | 166.7 ± 2.5 | 102.0 ± 0.2 | 1.7 ± 0.0 | 8.92 ± 0.00 |
| sparse_dw_fused_d0.05 | 165.9 ± 1.5 | 104.1 ± 0.2 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_model_d0.05 | 166.5 ± 3.6 | 103.3 ± 0.3 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_fused_d0.1 | 169.6 ± 1.7 | 105.9 ± 0.2 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| sparse_dw_model_d0.1 | 167.5 ± 1.7 | 104.5 ± 0.3 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| sparse_dw_fused_d0.2 | 176.6 ± 0.3 | 109.7 ± 0.2 | 9.3 ± 0.0 | 9.92 ± 0.00 |
| sparse_dw_model_d0.2 | 175.2 ± 0.7 | 108.3 ± 0.2 | 9.3 ± 0.0 | 9.91 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.005 | n/a | n/a | 1.035 ± 0.016 | 0.73 ± 0.22 | 0.19 ± 0.00 |
| 0.01 | n/a | n/a | 1.037 ± 0.019 | 0.95 ± 0.42 | 0.39 ± 0.00 |
| 0.02 | n/a | n/a | 1.033 ± 0.026 | 1.21 ± 0.16 | 0.78 ± 0.00 |
| 0.05 | n/a | n/a | 1.045 ± 0.024 | 3.19 ± 0.24 | 1.95 ± 0.01 |
| 0.1 | n/a | n/a | 1.068 ± 0.016 | 4.95 ± 0.24 | 3.89 ± 0.02 |
| 0.2 | n/a | n/a | 1.112 ± 0.023 | 8.82 ± 0.19 | 7.78 ± 0.04 |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.005 | n/a | n/a | 1.044 ± 0.023 | 0.27 ± 0.30 | 0.19 ± 0.00 |
| 0.01 | n/a | n/a | 1.052 ± 0.018 | 0.64 ± 0.22 | 0.39 ± 0.00 |
| 0.02 | n/a | n/a | 1.050 ± 0.019 | 1.07 ± 0.23 | 0.78 ± 0.00 |
| 0.05 | n/a | n/a | 1.048 ± 0.038 | 2.42 ± 0.32 | 1.95 ± 0.01 |
| 0.1 | n/a | n/a | 1.055 ± 0.021 | 3.56 ± 0.33 | 3.89 ± 0.02 |
| 0.2 | n/a | n/a | 1.104 ± 0.022 | 7.42 ± 0.18 | 7.78 ± 0.04 |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / sparse_dw_fused |
|---:|---:|
| 0.005 | 1.009 ± 0.018 |
| 0.01 | 1.015 ± 0.024 |
| 0.02 | 1.016 ± 0.014 |
| 0.05 | 1.003 ± 0.023 |
| 0.1 | 0.988 ± 0.017 |
| 0.2 | 0.992 ± 0.003 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_fused / lora |
|---:|---:|---:|
| 0.005 | 0.900 ± 0.011 | 0.893 ± 0.012 |
| 0.01 | 0.907 ± 0.016 | 0.894 ± 0.008 |
| 0.02 | 0.905 ± 0.014 | 0.891 ± 0.013 |
| 0.05 | 0.904 ± 0.021 | 0.901 ± 0.010 |
| 0.1 | 0.909 ± 0.008 | 0.921 ± 0.010 |
| 0.2 | 0.951 ± 0.008 | 0.959 ± 0.008 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## wpass_llama_loop

Llama with the per-weight write-back (--writeback loop): compare sparse_dw_model / dx_only with wpass_llama | exit 0 | 5.9 min | `results\night\rtx-4080-super\20261205-020207\wpass_llama_loop`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 5 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_model`: the whole W pass deferred to the end of backward: one grouped launch for every tile of the model (every linear's X and dY stay alive until then).
- tile optimizer write-back: loop (grouped: one Triton launch for every weight; loop: one indexed copy per weight)
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### meta-llama/Llama-3.2-1B

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 157.7 ± 2.4 | 101.0 ± 0.2 | n/a | 8.09 ± 0.00 |
| sparse_dw_model_d0.01 | 166.9 ± 1.4 | 102.0 ± 0.6 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_model_d0.05 | 167.1 ± 2.1 | 103.3 ± 0.3 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_model_d0.2 | 176.4 ± 1.6 | 110.1 ± 3.7 | 9.5 ± 0.4 | 9.91 ± 0.00 |

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.058 ± 0.019 | 0.97 ± 0.57 | n/a |
| 0.05 | n/a | n/a | 1.060 ± 0.025 | 2.22 ± 0.35 | n/a |
| 0.2 | n/a | n/a | 1.119 ± 0.026 | 9.04 ± 3.81 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

## wpass_qwen_b1_loop

Qwen-1.5B batch 1 with the per-weight write-back: compare with wpass_qwen_b1 | exit 0 | 5.2 min | `results\night\rtx-4080-super\20261205-020207\wpass_qwen_b1_loop`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 5 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_model`: the whole W pass deferred to the end of backward: one grouped launch for every tile of the model (every linear's X and dY stay alive until then).
- tile optimizer write-back: loop (grouped: one Triton launch for every weight; loop: one indexed copy per weight)
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### Qwen/Qwen2.5-1.5B

batch 1 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 127.9 ± 1.3 | 80.8 ± 5.5 | n/a | 6.91 ± 0.00 |
| sparse_dw_model_d0.05 | 138.5 ± 2.3 | 94.8 ± 2.9 | 6.5 ± 0.1 | 7.96 ± 0.00 |
| sparse_dw_model_d0.1 | 139.2 ± 1.1 | 90.6 ± 8.3 | 9.4 ± 1.1 | 8.27 ± 0.00 |

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.05 | n/a | n/a | 1.083 ± 0.022 | 14.02 ± 7.16 | n/a |
| 0.1 | n/a | n/a | 1.088 ± 0.012 | 9.80 ± 11.55 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

## wpass_llama_b1

Llama batch 1 (shorter GPU work per step: closer to CPU-bound), 4 repeats | exit 0 | 12.0 min | `results\night\rtx-4080-super\20261205-020207\wpass_llama_b1`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_layer, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 4 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count. One launch per weight.
- `sparse_dw_layer`: the W pass deferred: dX at once, then one grouped Triton launch per decoder layer for all of its weights' tiles.
- `sparse_dw_model`: the whole W pass deferred to the end of backward: one grouped launch for every tile of the model (every linear's X and dY stay alive until then).
- tile optimizer write-back: grouped (grouped: one Triton launch for every weight; loop: one indexed copy per weight)
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### meta-llama/Llama-3.2-1B

batch 1 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 99.2 ± 5.0 | 59.9 ± 2.6 | n/a | 5.20 ± 0.00 |
| lora | 119.9 ± 3.2 | 90.3 ± 9.4 | 2.9 ± 0.4 | 5.63 ± 0.00 |
| sparse_dw_fused_d0.01 | 104.0 ± 1.7 | 62.6 ± 1.3 | 1.2 ± 0.0 | 5.62 ± 0.00 |
| sparse_dw_layer_d0.01 | 108.0 ± 2.0 | 66.2 ± 1.7 | 1.3 ± 0.0 | 5.62 ± 0.00 |
| sparse_dw_model_d0.01 | 100.1 ± 8.3 | 60.3 ± 5.0 | 1.2 ± 0.1 | 5.62 ± 0.00 |
| sparse_dw_fused_d0.05 | 101.0 ± 10.6 | 60.9 ± 2.8 | 3.1 ± 0.1 | 5.85 ± 0.00 |
| sparse_dw_layer_d0.05 | 108.7 ± 2.5 | 66.3 ± 2.9 | 3.5 ± 0.2 | 5.85 ± 0.00 |
| sparse_dw_model_d0.05 | 110.2 ± 6.8 | 65.9 ± 3.8 | 3.5 ± 0.3 | 5.84 ± 0.00 |
| sparse_dw_fused_d0.1 | 104.3 ± 10.3 | 60.6 ± 4.3 | 5.7 ± 0.4 | 6.12 ± 0.00 |
| sparse_dw_layer_d0.1 | 113.3 ± 1.6 | 65.1 ± 0.6 | 6.0 ± 0.0 | 6.12 ± 0.00 |
| sparse_dw_model_d0.1 | 105.1 ± 7.3 | 59.4 ± 3.8 | 5.6 ± 0.4 | 6.12 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.051 ± 0.067 | 2.63 ± 3.00 | n/a |
| 0.05 | n/a | n/a | 1.021 ± 0.126 | 0.98 ± 4.16 | n/a |
| 0.1 | n/a | n/a | 1.055 ± 0.133 | 0.71 ± 5.46 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / masked | gap recovered | sparse_dw_layer / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.091 ± 0.061 | 6.27 ± 3.33 | n/a |
| 0.05 | n/a | n/a | 1.098 ± 0.071 | 6.38 ± 2.35 | n/a |
| 0.1 | n/a | n/a | 1.145 ± 0.071 | 5.20 ± 3.04 | n/a |

sparse_dw_layer / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_layer) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.012 ± 0.117 | 0.39 ± 6.73 | n/a |
| 0.05 | n/a | n/a | 1.112 ± 0.059 | 5.92 ± 3.30 | n/a |
| 0.1 | n/a | n/a | 1.062 ± 0.099 | -0.52 ± 4.53 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / sparse_dw_fused | sparse_dw_model / sparse_dw_fused | sparse_dw_model / sparse_dw_layer |
|---:|---:|---:|---:|
| 0.01 | 1.038 ± 0.013 | 0.961 ± 0.066 | 0.926 ± 0.063 |
| 0.05 | 1.087 ± 0.146 | 1.100 ± 0.120 | 1.015 ± 0.068 |
| 0.1 | 1.094 ± 0.103 | 1.019 ± 0.158 | 0.928 ± 0.069 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_layer / lora | sparse_dw_fused / lora |
|---:|---:|---:|---:|
| 0.01 | 0.835 ± 0.074 | 0.901 ± 0.024 | 0.868 ± 0.026 |
| 0.05 | 0.919 ± 0.032 | 0.907 ± 0.034 | 0.843 ± 0.086 |
| 0.1 | 0.877 ± 0.057 | 0.946 ± 0.038 | 0.872 ± 0.105 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## wpass_llama_chain

Llama: masked -> sparse_opt -> sparse_dw -> sparse_dw_model with the grouped write-back | exit 0 | 8.6 min | `results\night\rtx-4080-super\20261205-020207\wpass_llama_chain`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 3 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_model`: the whole W pass deferred to the end of backward: one grouped launch for every tile of the model (every linear's X and dY stay alive until then).
- tile optimizer write-back: grouped (grouped: one Triton launch for every weight; loop: one indexed copy per weight)
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### meta-llama/Llama-3.2-1B

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 158.4 ± 3.4 | 101.2 ± 0.3 | n/a | 8.09 ± 0.00 |
| masked_d0.05 | 247.2 ± 0.2 | 139.8 ± 0.2 | 45.7 ± 0.0 | 12.44 ± 0.00 |
| sparse_opt_d0.05 | 199.2 ± 0.1 | 140.0 ± 0.1 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_d0.05 | 172.5 ± 0.8 | 104.4 ± 0.6 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_model_d0.05 | 167.9 ± 0.3 | 103.2 ± 0.1 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| masked_d0.2 | 247.3 ± 0.3 | 140.0 ± 0.1 | 45.7 ± 0.0 | 12.44 ± 0.00 |
| sparse_opt_d0.2 | 207.7 ± 0.1 | 140.2 ± 0.2 | 9.3 ± 0.0 | 9.92 ± 0.00 |
| sparse_dw_d0.2 | 210.1 ± 0.0 | 120.5 ± 0.2 | 9.3 ± 0.0 | 9.92 ± 0.00 |
| sparse_dw_model_d0.2 | 175.3 ± 0.5 | 108.5 ± 0.1 | 9.3 ± 0.0 | 9.91 ± 0.00 |

| density | sparse_opt / masked | gap recovered | sparse_opt / dx_only | masked / dx_only | sparse_opt / dense_linears |
|---:|---:|---:|---:|---:|---:|
| 0.05 | n/a | n/a | n/a | n/a | n/a |
| 0.2 | n/a | n/a | n/a | n/a | n/a |

gap recovered = (masked - sparse_opt) / (masked - dx_only): the share of everything a sparse backward could save that the optimizer change alone already saves. sparse_opt / dx_only is what is left for a sparse W-pass. Ratios are paired within each repeat.

| density | sparse_dw / masked | gap recovered | sparse_dw / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.698 ± 0.004 | 84.2% ± 3.3 | 1.089 ± 0.023 | 3.11 ± 0.54 | n/a |
| 0.2 | 0.850 ± 0.001 | 41.8% ± 1.8 | 1.327 ± 0.028 | 19.26 ± 0.36 | n/a |

sparse_dw / dx_only is what is left after both changes (the tile optimizer and the tile dW, with its gathers). tile dW ms = matmul(sparse_dw) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.679 ± 0.001 | 89.4% ± 3.5 | 1.060 ± 0.022 | 1.95 ± 0.39 | n/a |
| 0.2 | 0.709 ± 0.003 | 81.1% ± 3.8 | 1.107 ± 0.027 | 7.22 ± 0.29 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

## wpass_llama_block64

Llama, 64x64 tiles (4x the tiles per launch and per write-back) | exit 0 | 6.3 min | `results\night\rtx-4080-super\20261205-020207\wpass_llama_block64`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 64 | 20 timed steps | 3 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count. One launch per weight.
- `sparse_dw_model`: the whole W pass deferred to the end of backward: one grouped launch for every tile of the model (every linear's X and dY stay alive until then).
- tile optimizer write-back: grouped (grouped: one Triton launch for every weight; loop: one indexed copy per weight)
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### meta-llama/Llama-3.2-1B

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 156.0 ± 0.2 | 101.3 ± 0.5 | n/a | 8.09 ± 0.00 |
| sparse_dw_fused_d0.01 | 163.0 ± 3.6 | 102.1 ± 0.1 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_model_d0.01 | 165.2 ± 2.2 | 102.0 ± 0.1 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_fused_d0.05 | 166.0 ± 1.8 | 103.8 ± 0.1 | 2.6 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_model_d0.05 | 168.4 ± 2.1 | 104.2 ± 0.2 | 2.6 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_fused_d0.1 | 169.3 ± 0.4 | 106.6 ± 0.1 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| sparse_dw_model_d0.1 | 169.3 ± 1.4 | 105.0 ± 0.3 | 4.9 ± 0.0 | 9.36 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.045 ± 0.023 | 0.86 ± 0.55 | n/a |
| 0.05 | n/a | n/a | 1.064 ± 0.011 | 2.55 ± 0.47 | n/a |
| 0.1 | n/a | n/a | 1.085 ± 0.002 | 5.33 ± 0.60 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.059 ± 0.015 | 0.68 ± 0.61 | n/a |
| 0.05 | n/a | n/a | 1.080 ± 0.015 | 2.91 ± 0.65 | n/a |
| 0.1 | n/a | n/a | 1.086 ± 0.009 | 3.72 ± 0.56 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / sparse_dw_fused |
|---:|---:|
| 0.01 | 1.014 ± 0.030 |
| 0.05 | 1.015 ± 0.024 |
| 0.1 | 1.000 ± 0.007 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

## tb2_llama_M2048_B128

tilebench Llama-3.2-1B M=2048 B=128 | exit 0 | 0.3 min | `results\night\rtx-4080-super\20261205-020207\tb2_llama_M2048_B128`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 2048 | tile 128 | dense dW 39.31 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.20 | 1.71 (12%) | 0.55 (37%) | 0.50 (40%) | 2.35 | 5.53 |
| 0.01 | 608 | 0.40 | 1.80 (22%) | 1.05 (38%) | 0.99 (41%) | 2.50 | 4.09 |
| 0.02 | 1152 | 0.76 | 4.95 (15%) | 1.98 (38%) | 1.88 (41%) | 6.92 | 12.27 |
| 0.05 | 2960 | 1.96 | 5.44 (36%) | 4.91 (40%) | 4.74 (41%) | 6.74 | 11.49 |
| 0.1 | 5920 | 3.92 | 11.75 (33%) | 9.71 (40%) | 9.50 (41%) | 14.89 | 25.99 |
| 0.2 | 11888 | 7.87 | skipped: gathered tiles do not fit | | | | |

Triton kernels (tiles read in place). fused: one launch per weight, layer: one per decoder layer, all: one for the model, +split: split-K load balancing.

| density | tiles | ideal ms | fused | fused+split | layer | layer+split | all | all+split |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.20 | 2.48 (8%) | 4.87 (4%) | 1.68 (12%) | 1.13 (18%) | 0.53 (38%) | 0.53 (38%) |
| 0.01 | 608 | 0.40 | 2.46 (16%) | 4.97 (8%) | 1.50 (27%) | 1.50 (27%) | 0.92 (44%) | 0.92 (44%) |
| 0.02 | 1152 | 0.76 | 5.58 (14%) | 9.16 (8%) | 2.17 (35%) | 2.19 (35%) | 1.57 (49%) | 1.57 (49%) |
| 0.05 | 2960 | 1.96 | 4.62 (42%) | 7.21 (27%) | 6.16 (32%) | 5.33 (37%) | 4.08 (48%) | 3.81 (51%) |
| 0.1 | 5920 | 3.92 | 10.49 (37%) | 9.42 (42%) | 8.06 (49%) | 8.37 (47%) | 6.92 (57%) | 7.24 (54%) |
| 0.2 | 11888 | 7.87 | 15.40 (51%) | 14.04 (56%) | 12.15 (65%) | 12.34 (64%) | 11.22 (70%) | 10.50 (75%) |


## launchcost_end

launch cost after the main plan | exit 0 | 0.3 min | `results\night\rtx-4080-super\20261205-020207\launchcost_end`

Intel(R) Core(TM) i7-14700K | power plan High performance | load 4.0% | performance 118.7% | GPU NVIDIA GeForce RTX 4080 SUPER

| item | us per call | us per op | what |
|---|---:|---:|---|
| python | 11.3 | 11.32 | pure Python, sum(range(1000)): the host's single-thread speed |
| torch_cpu_op | 8.3 | 8.27 | one PyTorch op on a CPU tensor (dispatcher, no CUDA) |
| cuda_op | 5.7 | 5.66 | one tiny CUDA kernel launched by PyTorch |
| index_select | 19.3 | 19.30 | one index_select (a sparse_dw gather) |
| bmm | 30.9 | 30.94 | one small cuBLAS bmm (a sparse_dw tile matmul) |
| sync | 5.8 | 5.77 | torch.cuda.synchronize() with nothing queued (round trip) |
| fused_1w | 15.8 | 15.80 | tile_dw_fused, one weight (one sparse_dw_fused launch; ~112 per backward) |
| group_7 | 56.3 | 8.04 | TileGroup over 7 weights, check=False (one sparse_dw_layer launch) |
| group_7_checked | 83.3 | 11.90 | the same with check=True (inputs validated) |
| group_112 | 92.2 | 0.82 | TileGroup over 112 weights, check=False (one sparse_dw_model launch) |
| group_112_checked | 310.3 | 2.77 | the same with check=True (inputs validated) |
| set_grad_112 | 216.9 | 1.94 | split a launch's output and set 112 .grad (DeferredWPass.flush) |
| scatter_112 | 30.3 | 0.27 | TileGroup.scatter: the write-back of 112 weights in one launch (--writeback grouped) |
| writeback_loop_112 | 4265.5 | 38.09 | the write-back as one indexed copy per weight, 112 weights (--writeback loop) |
| adamw_112 | 247.8 | 2.21 | fused AdamW step over 112 tile tensors (TileAdamW's step) |
| adamw_1 | 91.5 | 91.47 | fused AdamW step over the same tiles as one tensor |

