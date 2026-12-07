# Night run

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | started 2026-12-07T02:07:05 | ran 6.0 h of a 6.0 h budget | **time budget used up**
- jobs: 236 run, 0 with a non-zero exit
- CPU pinning: performance cores 0-15 (16 logical processors) (jobs marked unpinned run on every core)

| job | what | exit | minutes |
|---|---|---:|---:|
| selftest | self-test | 0 | 0.4 |
| launchcost_start | launch cost, pinned to the performance cores | 0 | 0.2 |
| launchcost_start_unpinned | launch cost, unpinned (Windows picks the cores) | 0 | 0.2 |
| pin_qwen_b1 | Qwen-1.5B batch 1 (CPU-bound), pinned, 5 repeats | 0 | 13.6 |
| pin_qwen_b1_loop | Qwen-1.5B batch 1 with the per-weight write-back, pinned: compare sparse_dw_model / dx_only with pin_qwen_b1 | 0 | 3.5 |
| pin_llama_b1 | Llama batch 1, pinned, 4 repeats (unreadable in the wpass run) | 0 | 8.5 |
| pin_llama | Llama batch 2, pinned, 5 repeats: sparse_dw_model against sparse_dw_fused again | 0 | 9.2 |
| pin_llama_loop | Llama batch 2 with the per-weight write-back, pinned: compare with pin_llama | 0 | 4.5 |
| launchcost_mid | launch cost halfway, pinned | 0 | 0.2 |
| unpinned_qwen_b1 | Qwen-1.5B batch 1 unpinned (control for pin_qwen_b1) | 0 | 9.0 |
| launchcost_end | launch cost after the main plan, pinned | 0 | 0.2 |
| launchcost_end_unpinned | launch cost after the main plan, unpinned | 0 | 0.3 |
| core rounds | 224 jobs | 0 failed | 309 |

## Core rounds (density 0.05; plain names: Llama-3.2-1B): drift and noise over the night

| round | start | dx_only ms | sparse_dw_fused / dx_only | sparse_dw_model / sparse_dw_fused | sparse_dw_model / dx_only | python us | cuda_op us | group_112 us | scatter_112 us | writeback_loop_112 us | CPU perf % | Qwen2.5-1.5B b1 dx_only ms | Qwen2.5-1.5B b1 sparse_dw_fused / dx_only | Qwen2.5-1.5B b1 sparse_dw_fused / lora | Qwen2.5-1.5B b1 sparse_dw_model / dx_only | Qwen2.5-1.5B b1 sparse_dw_model / lora | Qwen2.5-1.5B b1 sparse_dw_model / sparse_dw_fused | unpinned CPU perf % | unpinned Qwen2.5-1.5B b1 dx_only ms | unpinned Qwen2.5-1.5B b1 sparse_dw_fused / dx_only | unpinned Qwen2.5-1.5B b1 sparse_dw_fused / lora | unpinned Qwen2.5-1.5B b1 sparse_dw_model / dx_only | unpinned Qwen2.5-1.5B b1 sparse_dw_model / lora | unpinned Qwen2.5-1.5B b1 sparse_dw_model / sparse_dw_fused | unpinned cuda_op us | unpinned group_112 us | unpinned python us | unpinned scatter_112 us | unpinned writeback_loop_112 us |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 02:57 | 156.0 | 1.038 | 0.993 | 1.031 | 5.3 | 5.8 | 66.2 | 9.4 | 1291.6 | 122.2 | 103.2 | 1.076 | 0.874 | 1.059 | 0.860 | 0.985 | 120.5 | 106.6 | 1.150 | 0.636 | 1.116 | 0.617 | 0.971 | 5.2 | 135.5 | 5.5 | 27.9 | 4258.4 |
| 2 | 03:03 | 155.7 | 1.037 | 0.993 | 1.030 | 5.5 | 13.9 | 65.9 | 26.0 | 1349.1 | 117.9 | 102.7 | 1.078 | 0.871 | 1.066 | 0.861 | 0.988 | 116.9 | 106.7 | 1.147 | 0.637 | 1.117 | 0.620 | 0.974 | 6.0 | 71.5 | 5.5 | 28.0 | 4261.1 |
| 3 | 03:10 | 155.7 | 1.039 | 0.993 | 1.031 | 5.3 | 9.5 | 66.3 | 9.8 | 1480.8 | 104.6 | 103.0 | 1.077 | 0.873 | 1.061 | 0.860 | 0.985 | 116.9 | 106.7 | 1.146 | 0.641 | 1.118 | 0.626 | 0.976 | 6.3 | 135.8 | 5.4 | 27.3 | 4195.1 |
| 4 | 03:17 | 155.7 | 1.036 | 0.994 | 1.030 | 5.4 | 11.4 | 65.9 | 9.6 | 1367.2 | 116.2 | 103.0 | 1.073 | 0.868 | 1.064 | 0.861 | 0.992 | 116.3 | 106.7 | 1.146 | 0.639 | 1.115 | 0.622 | 0.974 | 5.8 | 66.8 | 5.5 | 29.9 | 4303.1 |
| 5 | 03:24 | 155.7 | 1.038 | 0.994 | 1.031 | 5.4 | 5.6 | 67.4 | 9.7 | 1326.0 | 119.4 | 103.3 | 1.071 | 0.839 | 1.061 | 0.832 | 0.991 | 126.9 | 106.8 | 1.138 | 0.636 | 1.114 | 0.622 | 0.979 | 5.7 | 135.6 | 11.1 | 27.1 | 4242.9 |
| 6 | 03:31 | 155.8 | 1.036 | 0.994 | 1.030 | 5.3 | 12.2 | 66.6 | 9.6 | 1311.0 | 111.1 | 103.4 | 1.070 | 0.870 | 1.059 | 0.862 | 0.990 | 125.9 | 106.6 | 1.145 | 0.638 | 1.119 | 0.624 | 0.977 | 15.8 | 141.2 | 5.4 | 27.3 | 4288.6 |
| 7 | 03:38 | 155.8 | 1.036 | 0.995 | 1.031 | 5.4 | 5.3 | 66.9 | 9.8 | 1241.7 | 123.8 | 103.0 | 1.073 | 0.838 | 1.063 | 0.830 | 0.991 | 117.0 | 106.3 | 1.151 | 0.639 | 1.119 | 0.621 | 0.973 | 15.2 | 157.4 | 5.5 | 27.8 | 4237.6 |
| 8 | 03:45 | 155.8 | 1.036 | 0.994 | 1.030 | 5.4 | 8.1 | 66.0 | 8.8 | 1559.5 | 119.0 | 103.3 | 1.071 | 0.869 | 1.058 | 0.858 | 0.987 | 127.5 | 106.5 | 1.152 | 0.640 | 1.119 | 0.622 | 0.971 | 16.3 | 139.6 | 5.4 | 27.4 | 4251.2 |
| 9 | 03:52 | 155.7 | 1.038 | 0.994 | 1.031 | 5.4 | 5.6 | 66.7 | 9.4 | 1270.1 | 114.6 | 102.8 | 1.076 | 0.843 | 1.064 | 0.834 | 0.989 | 119.9 | 106.6 | 1.146 | 0.641 | 1.117 | 0.625 | 0.974 | 6.3 | 141.9 | 5.5 | 27.1 | 4297.4 |
| 10 | 03:59 | 155.6 | 1.038 | 0.994 | 1.032 | 5.4 | 6.1 | 64.7 | 9.5 | 1447.2 | 117.7 | 103.2 | 1.074 | 0.871 | 1.058 | 0.859 | 0.986 | 119.7 | 106.7 | 1.166 | 0.652 | 1.119 | 0.625 | 0.960 | 5.8 | 135.6 | 11.2 | 24.0 | 4212.8 |
| 11 | 04:06 | 155.6 | 1.040 | 0.993 | 1.032 | 5.4 | 5.5 | 65.6 | 9.4 | 1408.5 | 114.9 | 103.0 | 1.073 | 0.865 | 1.064 | 0.858 | 0.991 | 123.7 | 106.4 | 1.147 | 0.642 | 1.118 | 0.626 | 0.975 | 5.8 | 145.4 | 11.4 | 26.0 | 4241.9 |
| 12 | 04:13 | 155.9 | 1.036 | 0.994 | 1.030 | 5.4 | 6.2 | 66.0 | 9.5 | 1556.8 | 119.1 | 103.3 | 1.071 | 0.872 | 1.060 | 0.862 | 0.989 | 120.8 | 106.6 | 1.135 | 0.631 | 1.114 | 0.619 | 0.981 | 5.8 | 139.5 | 11.2 | 26.1 | 4252.1 |
| 13 | 04:20 | 155.8 | 1.037 | 0.996 | 1.033 | 5.4 | 5.9 | 74.5 | 9.6 | 1364.8 | 114.0 | 103.0 | 1.074 | 0.867 | 1.062 | 0.858 | 0.989 | 128.0 | 106.6 | 1.140 | 0.642 | 1.114 | 0.628 | 0.977 | 5.6 | 135.7 | 5.4 | 25.1 | 4397.6 |
| 14 | 04:27 | 155.8 | 1.037 | 0.993 | 1.030 | 5.3 | 12.9 | 66.7 | 9.2 | 1209.6 | 116.5 | 103.3 | 1.071 | 0.871 | 1.055 | 0.858 | 0.985 | 118.2 | 106.6 | 1.152 | 0.645 | 1.115 | 0.624 | 0.968 | 6.3 | 136.6 | 5.4 | 23.2 | 4203.3 |
| 15 | 04:34 | 155.9 | 1.035 | 0.995 | 1.030 | 5.3 | 6.2 | 68.3 | 9.4 | 1289.2 | 122.6 | 102.8 | 1.085 | 0.863 | 1.061 | 0.845 | 0.978 | 125.4 | 106.4 | 1.147 | 0.639 | 1.119 | 0.623 | 0.975 | 5.7 | 143.8 | 5.4 | 29.0 | 4268.9 |
| 16 | 04:41 | 155.8 | 1.040 | 0.992 | 1.031 | 5.5 | 6.5 | 68.3 | 9.1 | 1303.7 | 124.8 | 103.2 | 1.074 | 0.861 | 1.059 | 0.849 | 0.986 | 119.3 | 106.6 | 1.142 | 0.637 | 1.116 | 0.622 | 0.977 | 6.0 | 134.8 | 11.1 | 27.3 | 4211.6 |
| 17 | 04:48 | 155.9 | 1.036 | 0.994 | 1.029 | 5.4 | 5.4 | 66.3 | 9.7 | 1539.4 | 119.3 | 102.7 | 1.078 | 0.839 | 1.066 | 0.830 | 0.989 | 121.6 | 106.5 | 1.145 | 0.637 | 1.118 | 0.622 | 0.977 | 15.7 | 135.6 | 5.4 | 28.2 | 4275.9 |
| 18 | 04:55 | 155.7 | 1.039 | 0.993 | 1.032 | 5.3 | 5.6 | 67.2 | 9.5 | 1324.7 | 121.4 | 103.2 | 1.070 | 0.841 | 1.061 | 0.834 | 0.992 | 109.1 | 106.6 | 1.142 | 0.637 | 1.116 | 0.623 | 0.978 | 5.7 | 90.3 | 5.3 | 28.4 | 4259.6 |
| 19 | 05:02 | 155.9 | 1.036 | 0.993 | 1.029 | 5.3 | 5.6 | 66.6 | 9.9 | 1445.0 | 124.8 | 102.5 | 1.085 | 0.851 | 1.068 | 0.838 | 0.984 | 121.3 | 106.4 | 1.145 | 0.637 | 1.119 | 0.622 | 0.977 | 16.0 | 136.9 | 11.1 | 27.4 | 4201.6 |
| 20 | 05:09 | 155.8 | 1.038 | 0.993 | 1.031 | 5.5 | 5.6 | 71.5 | 9.3 | 1177.0 | 115.2 | 102.8 | 1.077 | 0.852 | 1.064 | 0.842 | 0.988 | 121.5 | 106.4 | 1.144 | 0.639 | 1.122 | 0.626 | 0.980 | 5.6 | 141.9 | 11.3 | 30.2 | 4245.9 |
| 21 | 05:16 | 156.0 | 1.036 | 0.994 | 1.029 | 5.3 | 5.9 | 65.5 | 9.9 | 1445.7 | 110.5 | 102.4 | 1.082 | 0.840 | 1.067 | 0.828 | 0.985 | 118.2 | 106.9 | 1.138 | 0.637 | 1.113 | 0.623 | 0.978 | 5.8 | 136.8 | 5.4 | 26.7 | 4246.9 |
| 22 | 05:23 | 155.9 | 1.038 | 0.992 | 1.030 | 5.3 | 5.3 | 65.7 | 9.3 | 1328.0 | 113.4 | 102.8 | 1.074 | 0.845 | 1.063 | 0.836 | 0.990 | 121.1 | 106.6 | 1.141 | 0.633 | 1.116 | 0.620 | 0.978 | 16.9 | 173.5 | 5.4 | 27.3 | 4223.9 |
| 23 | 05:29 | 155.8 | 1.036 | 0.993 | 1.029 | 5.4 | 5.8 | 66.1 | 9.2 | 1441.9 | 120.4 | 102.1 | 1.088 | 0.864 | 1.073 | 0.853 | 0.986 | 123.8 | 106.5 | 1.136 | 0.635 | 1.117 | 0.624 | 0.983 | 6.2 | 321.1 | 11.1 | 29.5 | 4269.8 |
| 24 | 05:36 | 155.9 | 1.037 | 0.993 | 1.030 | 5.5 | 6.0 | 66.0 | 9.6 | 1448.8 | 121.3 | 102.7 | 1.085 | 0.875 | 1.063 | 0.858 | 0.980 | 118.2 | 106.7 | 1.141 | 0.641 | 1.114 | 0.626 | 0.977 | 6.5 | 139.3 | 5.4 | 25.5 | 4274.1 |
| 25 | 05:43 | 155.9 | 1.036 | 0.993 | 1.029 | 5.3 | 6.1 | 65.9 | 9.8 | 1443.5 | 110.6 | 102.3 | 1.082 | 0.845 | 1.075 | 0.840 | 0.993 | 110.9 | 106.6 | 1.144 | 0.635 | 1.117 | 0.620 | 0.977 | 6.0 | 137.5 | 11.1 | 27.8 | 4270.2 |
| 26 | 05:50 | 155.7 | 1.039 | 0.994 | 1.032 | 5.4 | 6.0 | 65.9 | 8.8 | 1441.8 | 122.7 | 102.4 | 1.086 | 0.873 | 1.070 | 0.861 | 0.986 | 114.3 | 106.8 | 1.149 | 0.642 | 1.114 | 0.622 | 0.969 | 15.6 | 139.5 | 5.5 | 25.8 | 4225.1 |
| 27 | 05:57 | 155.7 | 1.038 | 0.992 | 1.030 | 5.4 | 5.8 | 66.0 | 9.7 | 1329.7 | 103.9 | 102.2 | 1.085 | 0.853 | 1.076 | 0.846 | 0.991 | 119.3 | 106.3 | 1.142 | 0.634 | 1.122 | 0.623 | 0.983 | 5.6 | 136.5 | 5.4 | 26.8 | 4248.9 |
| 28 | 06:04 | 155.7 | 1.039 | 0.994 | 1.032 | 5.4 | 5.9 | 66.5 | 9.4 | 1434.2 | 113.1 | 102.4 | 1.082 | 0.871 | 1.071 | 0.862 | 0.990 | 113.1 | 106.6 | 1.147 | 0.640 | 1.119 | 0.624 | 0.975 | 16.1 | 140.9 | 5.4 | 23.6 | 4212.3 |
| 29 | 06:11 | 155.8 | 1.036 | 0.994 | 1.030 | 5.4 | 7.2 | 65.3 | 9.1 | 1339.9 | 115.6 | 102.4 | 1.083 | 0.854 | 1.068 | 0.842 | 0.986 | 118.4 | 106.4 | 1.140 | 0.637 | 1.119 | 0.625 | 0.982 | 6.1 | 136.9 | 11.1 | 27.2 | 4191.9 |
| 30 | 06:18 | 155.7 | 1.039 | 0.993 | 1.031 | 5.4 | 6.0 | 66.8 | 9.5 | 1447.9 | 117.3 | 102.2 | 1.084 | 0.845 | 1.069 | 0.833 | 0.986 | 111.6 | 106.6 | 1.144 | 0.641 | 1.116 | 0.625 | 0.975 | 6.2 | 138.1 | 5.5 | 26.8 | 4226.2 |
| 31 | 06:25 | 155.6 | 1.036 | 0.996 | 1.032 | 5.3 | 5.8 | 65.8 | 9.2 | 1436.5 | 121.7 | 102.6 | 1.082 | 0.843 | 1.068 | 0.832 | 0.987 | 120.6 | 106.5 | 1.141 | 0.637 | 1.120 | 0.626 | 0.981 | 16.3 | 135.6 | 11.2 | 27.2 | 4264.6 |
| 32 | 06:32 | 155.7 | 1.039 | 0.992 | 1.031 | 5.4 | 5.9 | 66.5 | 9.3 | 1454.3 | 125.9 | 102.1 | 1.087 | 0.839 | 1.074 | 0.829 | 0.988 | 118.1 | 106.4 | 1.144 | 0.640 | 1.121 | 0.626 | 0.979 | 16.1 | 135.7 | 5.4 | 24.9 | 4210.6 |
| 33 | 06:39 | 155.8 | 1.036 | 0.994 | 1.029 | 5.4 | 5.4 | 65.5 | 9.6 | 1503.5 | 117.7 | 102.7 | 1.080 | 0.871 | 1.066 | 0.860 | 0.987 | 125.4 | 106.7 | 1.153 | 0.642 | 1.114 | 0.620 | 0.966 | 16.1 | 141.7 | 5.5 | 32.3 | 4211.9 |
| 34 | 06:46 | 155.5 | 1.039 | 0.994 | 1.033 | 5.4 | 6.0 | 66.1 | 9.9 | 1447.5 | 113.6 | 102.3 | 1.083 | 0.827 | 1.074 | 0.821 | 0.992 | 122.9 | 106.5 | 1.150 | 0.643 | 1.119 | 0.625 | 0.973 | 6.0 | 137.5 | 5.4 | 29.6 | 4237.1 |
| 35 | 06:53 | 155.8 | 1.039 | 0.992 | 1.030 | 5.4 | 5.9 | 70.3 | 10.0 | 1197.3 | 116.2 | 102.9 | 1.076 | 0.871 | 1.068 | 0.864 | 0.992 | 122.9 | 106.5 | 1.151 | 0.639 | 1.119 | 0.621 | 0.973 | 16.3 | 137.9 | 11.1 | 27.3 | 4189.2 |
| 36 | 07:00 | 155.7 | 1.037 | 0.994 | 1.031 | 5.4 | 6.3 | 65.0 | 9.2 | 1504.3 | 125.4 | 102.2 | 1.083 | 0.850 | 1.071 | 0.841 | 0.990 | 114.2 | 107.5 | 1.131 | 0.636 | 1.108 | 0.623 | 0.979 | 10.3 | 135.8 | 11.1 | 25.6 | 4234.6 |
| 37 | 07:07 | 155.8 | 1.038 | 0.992 | 1.029 | 5.2 | 6.1 | 65.7 | 26.2 | 1410.2 | 109.5 | 102.6 | 1.078 | 0.870 | 1.069 | 0.862 | 0.991 | 122.7 | 106.3 | 1.142 | 0.637 | 1.122 | 0.627 | 0.983 | 6.1 | 137.3 | 11.2 | 26.6 | 4235.1 |
| 38 | 07:14 | 155.7 | 1.036 | 0.996 | 1.032 | 5.3 | 5.6 | 66.0 | 9.6 | 1414.4 | 121.9 | 102.5 | 1.086 | 0.860 | 1.070 | 0.847 | 0.985 | 117.2 | 106.4 | 1.133 | 0.633 | 1.117 | 0.624 | 0.985 | 6.2 | 135.8 | 5.4 | 27.4 | 4200.2 |
| 39 | 07:21 | 155.7 | 1.039 | 0.993 | 1.032 | 5.3 | 6.5 | 65.9 | 9.5 | 1399.4 | 112.3 | 103.0 | 1.075 | 0.849 | 1.063 | 0.840 | 0.990 | 126.2 | 106.4 | 1.143 | 0.637 | 1.119 | 0.624 | 0.979 | 6.9 | 150.1 | 11.3 | 27.0 | 4259.0 |
| 40 | 07:28 | 155.8 | 1.034 | 0.994 | 1.028 | 5.3 | 6.3 | 64.8 | 9.6 | 1433.2 | 116.3 | 102.7 | 1.079 | 0.846 | 1.064 | 0.834 | 0.986 | 112.6 | 106.1 | 1.143 | 0.634 | 1.119 | 0.620 | 0.979 | 6.0 | 136.4 | 11.1 | 27.9 | 4239.0 |
| 41 | 07:35 | 155.3 | 1.039 | 0.995 | 1.034 | 5.3 | 5.8 | 66.6 | 9.4 | 1375.4 | 114.2 | 102.8 | 1.074 | 0.870 | 1.064 | 0.861 | 0.991 | 114.1 | 106.3 | 1.137 | 0.634 | 1.122 | 0.626 | 0.987 | 15.7 | 135.2 | 11.1 | 23.9 | 4215.4 |
| 42 | 07:42 | 155.8 | 1.036 | 0.993 | 1.029 | 5.3 | 6.7 | 66.0 | 9.4 | 1553.0 | 112.4 | 102.7 | 1.076 | 0.870 | 1.068 | 0.863 | 0.992 | 119.4 | 106.0 | 1.139 | 0.633 | 1.119 | 0.621 | 0.982 | 5.7 | 135.8 | 5.4 | 27.3 | 4224.0 |
| 43 | 07:49 | 155.8 | 1.037 | 0.995 | 1.032 | 5.4 | 7.1 | 65.6 | 9.8 | 1252.8 | 123.6 | 103.3 | 1.069 | 0.869 | 1.056 | 0.859 | 0.988 | 118.7 | 106.6 | 1.142 | 0.637 | 1.116 | 0.623 | 0.977 | 5.6 | 135.6 | 11.4 | 24.4 | 4226.1 |
| 44 | 07:55 | 155.4 | 1.037 | 0.994 | 1.031 | 5.3 | 14.2 | 66.6 | 9.4 | 1498.3 | 120.7 | 103.0 | 1.070 | 0.865 | 1.063 | 0.859 | 0.993 | 109.1 | 106.4 | 1.146 | 0.639 | 1.119 | 0.623 | 0.976 | 15.9 | 136.7 | 5.4 | 27.5 | 4209.1 |
| 45 | 08:02 | n/a | n/a | n/a | n/a | 5.4 | 6.0 | 65.4 | 9.6 | 1328.5 | 112.3 | 103.0 | 1.072 | 0.852 | 1.061 | 0.843 | 0.990 | 117.8 | 106.3 | 1.152 | 0.641 | 1.121 | 0.624 | 0.973 | 15.6 | 146.9 | 11.2 | 28.8 | 4245.1 |
| **mean ± std** | | 155.8 ± 0.1 | 1.037 ± 0.001 | 0.994 ± 0.001 | 1.031 ± 0.001 | 5.4 ± 0.1 | 6.8 ± 2.3 | 66.6 ± 1.7 | 10.2 ± 3.5 | 1390.5 ± 97.7 | 117.1 ± 5.3 | 102.8 ± 0.4 | 1.078 ± 0.006 | 0.858 ± 0.013 | 1.065 ± 0.005 | 0.848 ± 0.013 | 0.988 ± 0.003 | 119.3 ± 4.8 | 106.5 ± 0.2 | 1.144 ± 0.006 | 0.638 ± 0.004 | 1.118 ± 0.003 | 0.623 ± 0.002 | 0.977 ± 0.005 | 9.4 ± 4.8 | 139.5 ± 32.8 | 7.9 ± 2.9 | 27.1 ± 1.8 | 4242.1 ± 36.9 |

eff = ideal / measured tile dW time (tilebench). Ratios are means of each round's 2 repeats. us = launchcost's CPU time per call (lower is a faster host).

### Pinned to the performance cores vs unpinned (core rounds)

| measure | pinned | unpinned | unpinned / pinned |
|---|---:|---:|---:|
| python us | 5.4 ± 0.1 | 7.9 ± 2.9 | 1.464 |
| cuda_op us | 6.8 ± 2.3 | 9.4 ± 4.8 | 1.372 |
| group_112 us | 66.6 ± 1.7 | 139.5 ± 32.8 | 2.095 |
| scatter_112 us | 10.2 ± 3.5 | 27.1 ± 1.8 | 2.651 |
| writeback_loop_112 us | 1390.5 ± 97.7 | 4242.1 ± 36.9 | 3.051 |
| CPU perf % | 117.1 ± 5.3 | 119.3 ± 4.8 | 1.018 |
| Qwen2.5-1.5B b1 dx_only ms | 102.8 ± 0.4 | 106.5 ± 0.2 | 1.036 |
| Qwen2.5-1.5B b1 sparse_dw_fused / dx_only | 1.078 ± 0.006 | 1.144 ± 0.006 | 1.062 |
| Qwen2.5-1.5B b1 sparse_dw_fused / lora | 0.858 ± 0.013 | 0.638 ± 0.004 | 0.744 |
| Qwen2.5-1.5B b1 sparse_dw_model / dx_only | 1.065 ± 0.005 | 1.118 ± 0.003 | 1.049 |
| Qwen2.5-1.5B b1 sparse_dw_model / lora | 0.848 ± 0.013 | 0.623 ± 0.002 | 0.735 |
| Qwen2.5-1.5B b1 sparse_dw_model / sparse_dw_fused | 0.988 ± 0.003 | 0.977 ± 0.005 | 0.988 |

## GPU over the night

4329 samples, every 5 s (30 s before the pinned plan)

| field | min | median | max |
|---|---:|---:|---:|
| clocks.current.sm [MHz] | 210 | 2595 | 2790 |
| clocks.current.memory [MHz] | 405 | 11251 | 11251 |
| temperature.gpu | 38 | 44 | 63 |
| power.draw [W] | 9.2 | 50.72 | 283.99 |
| utilization.gpu [%] | 0 | 0 | 100 |
| memory.used [MiB] | 978 | 8796 | 11920 |

clock event reasons (bitmask, count of samples): 0x0000000000000000 x2848, 0x0000000000000001 x1481

GPU while busy (utilization >= 50%), per job (core rounds pooled). idle = samples where the driver lowered the clock because the GPU ran out of work.

| job | samples | SM MHz | W | idle |
|---|---:|---:|---:|---:|
| pin_qwen_b1 | 38 | 2760 | 266 | 3% |
| pin_qwen_b1_loop | 10 | 2760 | 231 | 0% |
| pin_llama_b1 | 26 | 2760 | 232 | 0% |
| pin_llama | 38 | 2760 | 264 | 0% |
| pin_llama_loop | 19 | 2760 | 263 | 0% |
| unpinned_qwen_b1 | 21 | 2775 | 229 | 0% |
| core: pair_qwen_b1 | 255 | 2760 | 260 | 0% |
| core: pair_qwen_b1_unpinned | 286 | 2775 | 203 | 10% |
| core: pair_llama | 252 | 2760 | 263 | 0% |

compute processes seen on the GPU (samples): Code.exe x362, CrossDeviceResume.exe x362, Notepad.exe x357, SearchHost.exe x362, ShellExperienceHost.exe x358, ShellHost.exe x362, StartMenuExperienceHost.exe x362, [Insufficient Permissions] x5070, explorer.exe x362, msedge.exe x362, msedgewebview2.exe x362, python.exe x692

## Host CPU over the night

power plan at the start: High performance

2166 samples, every 10 s. % Processor Performance = actual clock / base clock x 100 (below ~100: the CPU runs below its base clock).

| counter | min | median | max |
|---|---:|---:|---:|
| % Processor Time | 0.0 | 3.9 | 29.7 |
| % Processor Performance | 126.7 | 159.2 | 164.1 |
| Processor Frequency | 3400.0 | 3400.0 | 3400.0 |

mean during each job (the CPU-bound jobs, e.g. Qwen batch 1, slow down when performance drops):

| job | samples | load % | performance % |
|---|---:|---:|---:|
| selftest | 2 | 30 | 159 |
| launchcost_start | 1 | 4 | 160 |
| launchcost_start_unpinned | 2 | 3 | 158 |
| pin_qwen_b1 | 81 | 5 | 160 |
| pin_qwen_b1_loop | 21 | 4 | 161 |
| pin_llama_b1 | 51 | 4 | 161 |
| pin_llama | 55 | 4 | 161 |
| pin_llama_loop | 27 | 4 | 161 |
| launchcost_mid | 1 | 3 | 162 |
| unpinned_qwen_b1 | 54 | 4 | 136 |
| launchcost_end | 1 | 3 | 154 |
| launchcost_end_unpinned | 2 | 2 | 147 |
| core01_launchcost | 1 | 3 | 152 |
| core01_pair_qwen_b1 | 12 | 4 | 162 |
| core01_launchcost_unpinned | 2 | 3 | 150 |
| core01_pair_qwen_b1_unpinned | 18 | 4 | 136 |
| core01_pair_llama | 8 | 4 | 158 |
| core02_launchcost_unpinned | 2 | 3 | 151 |
| core02_pair_qwen_b1_unpinned | 19 | 4 | 136 |
| core02_launchcost | 1 | 3 | 150 |
| core02_pair_qwen_b1 | 12 | 4 | 162 |
| core02_pair_llama | 8 | 4 | 161 |
| core03_launchcost | 1 | 3 | 159 |
| core03_pair_qwen_b1 | 12 | 4 | 162 |
| core03_launchcost_unpinned | 2 | 3 | 154 |
| core03_pair_qwen_b1_unpinned | 19 | 4 | 137 |
| core03_pair_llama | 7 | 4 | 161 |
| core04_launchcost_unpinned | 1 | 3 | 150 |
| core04_pair_qwen_b1_unpinned | 19 | 4 | 136 |
| core04_launchcost | 1 | 4 | 155 |
| core04_pair_qwen_b1 | 12 | 4 | 161 |
| core04_pair_llama | 8 | 4 | 161 |
| core05_launchcost | 1 | 3 | 157 |
| core05_pair_qwen_b1 | 12 | 4 | 162 |
| core05_launchcost_unpinned | 2 | 4 | 152 |
| core05_pair_qwen_b1_unpinned | 19 | 4 | 136 |
| core05_pair_llama | 7 | 4 | 160 |
| core06_launchcost_unpinned | 1 | 4 | 143 |
| core06_pair_qwen_b1_unpinned | 19 | 4 | 136 |
| core06_launchcost | 1 | 3 | 141 |
| core06_pair_qwen_b1 | 12 | 4 | 162 |
| core06_pair_llama | 8 | 4 | 161 |
| core07_launchcost | 1 | 3 | 161 |
| core07_pair_qwen_b1 | 12 | 4 | 162 |
| core07_launchcost_unpinned | 1 | 2 | 148 |
| core07_pair_qwen_b1_unpinned | 19 | 4 | 136 |
| core07_pair_llama | 8 | 3 | 160 |
| core08_launchcost_unpinned | 2 | 3 | 149 |
| core08_pair_qwen_b1_unpinned | 19 | 4 | 137 |
| core08_launchcost | 1 | 4 | 137 |
| core08_pair_qwen_b1 | 12 | 4 | 161 |
| core08_pair_llama | 7 | 4 | 161 |
| core09_launchcost | 1 | 2 | 158 |
| core09_pair_qwen_b1 | 12 | 4 | 162 |
| core09_launchcost_unpinned | 2 | 3 | 152 |
| core09_pair_qwen_b1_unpinned | 19 | 4 | 137 |
| core09_pair_llama | 8 | 4 | 159 |
| core10_launchcost_unpinned | 2 | 2 | 150 |
| core10_pair_qwen_b1_unpinned | 20 | 5 | 137 |
| core10_launchcost | 1 | 4 | 137 |
| core10_pair_qwen_b1 | 12 | 4 | 162 |
| core10_pair_llama | 7 | 4 | 161 |
| core11_launchcost | 1 | 3 | 159 |
| core11_pair_qwen_b1 | 12 | 4 | 162 |
| core11_launchcost_unpinned | 2 | 3 | 152 |
| core11_pair_qwen_b1_unpinned | 18 | 4 | 136 |
| core11_pair_llama | 8 | 4 | 158 |
| core12_launchcost_unpinned | 2 | 3 | 151 |
| core12_pair_qwen_b1_unpinned | 19 | 4 | 136 |
| core12_launchcost | 2 | 3 | 147 |
| core12_pair_qwen_b1 | 12 | 4 | 162 |
| core12_pair_llama | 8 | 4 | 161 |
| core13_launchcost | 1 | 2 | 160 |
| core13_pair_qwen_b1 | 12 | 4 | 162 |
| core13_launchcost_unpinned | 2 | 3 | 153 |
| core13_pair_qwen_b1_unpinned | 18 | 4 | 136 |
| core13_pair_llama | 8 | 4 | 158 |
| core14_launchcost_unpinned | 2 | 3 | 151 |
| core14_pair_qwen_b1_unpinned | 19 | 4 | 136 |
| core14_launchcost | 1 | 3 | 153 |
| core14_pair_qwen_b1 | 12 | 4 | 162 |
| core14_pair_llama | 8 | 3 | 161 |
| core15_launchcost | 1 | 2 | 156 |
| core15_pair_qwen_b1 | 12 | 4 | 161 |
| core15_launchcost_unpinned | 2 | 4 | 152 |
| core15_pair_qwen_b1_unpinned | 19 | 4 | 136 |
| core15_pair_llama | 8 | 4 | 160 |
| core16_launchcost_unpinned | 1 | 3 | 150 |
| core16_pair_qwen_b1_unpinned | 19 | 4 | 136 |
| core16_launchcost | 1 | 2 | 137 |
| core16_pair_qwen_b1 | 12 | 4 | 162 |
| core16_pair_llama | 8 | 4 | 162 |
| core17_launchcost | 2 | 3 | 159 |
| core17_pair_qwen_b1 | 12 | 4 | 162 |
| core17_launchcost_unpinned | 2 | 3 | 149 |
| core17_pair_qwen_b1_unpinned | 19 | 4 | 137 |
| core17_pair_llama | 7 | 3 | 160 |
| core18_launchcost_unpinned | 2 | 3 | 151 |
| core18_pair_qwen_b1_unpinned | 19 | 4 | 136 |
| core18_launchcost | 1 | 3 | 145 |
| core18_pair_qwen_b1 | 12 | 4 | 161 |
| core18_pair_llama | 8 | 3 | 161 |
| core19_launchcost | 1 | 3 | 161 |
| core19_pair_qwen_b1 | 12 | 4 | 162 |
| core19_launchcost_unpinned | 1 | 3 | 147 |
| core19_pair_qwen_b1_unpinned | 19 | 4 | 136 |
| core19_pair_llama | 8 | 4 | 160 |
| core20_launchcost_unpinned | 2 | 2 | 147 |
| core20_pair_qwen_b1_unpinned | 19 | 4 | 137 |
| core20_launchcost | 1 | 2 | 135 |
| core20_pair_qwen_b1 | 12 | 4 | 162 |
| core20_pair_llama | 7 | 4 | 161 |
| core21_launchcost | 2 | 3 | 160 |
| core21_pair_qwen_b1 | 12 | 4 | 162 |
| core21_launchcost_unpinned | 2 | 3 | 151 |
| core21_pair_qwen_b1_unpinned | 19 | 4 | 136 |
| core21_pair_llama | 8 | 4 | 158 |
| core22_launchcost_unpinned | 2 | 3 | 150 |
| core22_pair_qwen_b1_unpinned | 18 | 4 | 136 |
| core22_launchcost | 2 | 3 | 145 |
| core22_pair_qwen_b1 | 12 | 4 | 162 |
| core22_pair_llama | 8 | 4 | 161 |
| core23_launchcost | 1 | 2 | 160 |
| core23_pair_qwen_b1 | 12 | 4 | 162 |
| core23_launchcost_unpinned | 2 | 3 | 150 |
| core23_pair_qwen_b1_unpinned | 19 | 4 | 136 |
| core23_pair_llama | 7 | 4 | 160 |
| core24_launchcost_unpinned | 1 | 3 | 146 |
| core24_pair_qwen_b1_unpinned | 19 | 4 | 136 |
| core24_launchcost | 1 | 3 | 147 |
| core24_pair_qwen_b1 | 12 | 4 | 162 |
| core24_pair_llama | 8 | 4 | 161 |
| core25_launchcost | 1 | 3 | 160 |
| core25_pair_qwen_b1 | 12 | 4 | 162 |
| core25_launchcost_unpinned | 1 | 3 | 147 |
| core25_pair_qwen_b1_unpinned | 19 | 4 | 136 |
| core25_pair_llama | 8 | 4 | 159 |
| core26_launchcost_unpinned | 2 | 3 | 151 |
| core26_pair_qwen_b1_unpinned | 18 | 4 | 137 |
| core26_launchcost | 2 | 2 | 146 |
| core26_pair_qwen_b1 | 12 | 4 | 162 |
| core26_pair_llama | 7 | 3 | 162 |
| core27_launchcost | 1 | 2 | 161 |
| core27_pair_qwen_b1 | 12 | 4 | 162 |
| core27_launchcost_unpinned | 2 | 3 | 153 |
| core27_pair_qwen_b1_unpinned | 18 | 4 | 136 |
| core27_pair_llama | 8 | 4 | 157 |
| core28_launchcost_unpinned | 2 | 3 | 153 |
| core28_pair_qwen_b1_unpinned | 19 | 4 | 137 |
| core28_launchcost | 1 | 3 | 136 |
| core28_pair_qwen_b1 | 12 | 4 | 161 |
| core28_pair_llama | 8 | 4 | 161 |
| core29_launchcost | 2 | 3 | 160 |
| core29_pair_qwen_b1 | 12 | 4 | 162 |
| core29_launchcost_unpinned | 2 | 3 | 149 |
| core29_pair_qwen_b1_unpinned | 18 | 4 | 136 |
| core29_pair_llama | 8 | 4 | 160 |
| core30_launchcost_unpinned | 2 | 3 | 152 |
| core30_pair_qwen_b1_unpinned | 18 | 4 | 137 |
| core30_launchcost | 1 | 3 | 147 |
| core30_pair_qwen_b1 | 12 | 4 | 162 |
| core30_pair_llama | 8 | 4 | 161 |
| core31_launchcost | 1 | 3 | 160 |
| core31_pair_qwen_b1 | 12 | 4 | 162 |
| core31_launchcost_unpinned | 1 | 3 | 151 |
| core31_pair_qwen_b1_unpinned | 19 | 4 | 137 |
| core31_pair_llama | 8 | 4 | 159 |
| core32_launchcost_unpinned | 2 | 3 | 151 |
| core32_pair_qwen_b1_unpinned | 18 | 4 | 136 |
| core32_launchcost | 2 | 3 | 147 |
| core32_pair_qwen_b1 | 12 | 4 | 162 |
| core32_pair_llama | 8 | 4 | 161 |
| core33_launchcost | 1 | 3 | 158 |
| core33_pair_qwen_b1 | 12 | 4 | 162 |
| core33_launchcost_unpinned | 2 | 3 | 150 |
| core33_pair_qwen_b1_unpinned | 18 | 4 | 137 |
| core33_pair_llama | 7 | 4 | 160 |
| core34_launchcost_unpinned | 1 | 3 | 148 |
| core34_pair_qwen_b1_unpinned | 19 | 4 | 136 |
| core34_launchcost | 1 | 3 | 145 |
| core34_pair_qwen_b1 | 12 | 4 | 162 |
| core34_pair_llama | 8 | 4 | 161 |
| core35_launchcost | 1 | 3 | 156 |
| core35_pair_qwen_b1 | 12 | 4 | 162 |
| core35_launchcost_unpinned | 1 | 2 | 149 |
| core35_pair_qwen_b1_unpinned | 19 | 4 | 136 |
| core35_pair_llama | 8 | 3 | 159 |
| core36_launchcost_unpinned | 2 | 3 | 150 |
| core36_pair_qwen_b1_unpinned | 18 | 4 | 136 |
| core36_launchcost | 1 | 4 | 135 |
| core36_pair_qwen_b1 | 12 | 4 | 162 |
| core36_pair_llama | 8 | 3 | 161 |
| core37_launchcost | 1 | 3 | 159 |
| core37_pair_qwen_b1 | 12 | 4 | 161 |
| core37_launchcost_unpinned | 2 | 3 | 152 |
| core37_pair_qwen_b1_unpinned | 18 | 4 | 137 |
| core37_pair_llama | 8 | 4 | 158 |
| core38_launchcost_unpinned | 2 | 3 | 152 |
| core38_pair_qwen_b1_unpinned | 18 | 4 | 137 |
| core38_launchcost | 1 | 3 | 159 |
| core38_pair_qwen_b1 | 12 | 4 | 162 |
| core38_pair_llama | 8 | 4 | 161 |
| core39_launchcost | 1 | 2 | 160 |
| core39_pair_qwen_b1 | 12 | 4 | 162 |
| core39_launchcost_unpinned | 2 | 3 | 151 |
| core39_pair_qwen_b1_unpinned | 19 | 4 | 136 |
| core39_pair_llama | 7 | 4 | 161 |
| core40_launchcost_unpinned | 1 | 3 | 148 |
| core40_pair_qwen_b1_unpinned | 18 | 4 | 137 |
| core40_launchcost | 1 | 3 | 158 |
| core40_pair_qwen_b1 | 12 | 4 | 162 |
| core40_pair_llama | 8 | 4 | 161 |
| core41_launchcost | 1 | 2 | 157 |
| core41_pair_qwen_b1 | 12 | 4 | 162 |
| core41_launchcost_unpinned | 2 | 3 | 153 |
| core41_pair_qwen_b1_unpinned | 19 | 4 | 137 |
| core41_pair_llama | 7 | 4 | 160 |
| core42_launchcost_unpinned | 1 | 3 | 148 |
| core42_pair_qwen_b1_unpinned | 19 | 4 | 137 |
| core42_launchcost | 1 | 3 | 147 |
| core42_pair_qwen_b1 | 12 | 4 | 162 |
| core42_pair_llama | 8 | 4 | 161 |
| core43_launchcost | 1 | 3 | 161 |
| core43_pair_qwen_b1 | 12 | 4 | 162 |
| core43_launchcost_unpinned | 2 | 3 | 146 |
| core43_pair_qwen_b1_unpinned | 18 | 4 | 137 |
| core43_pair_llama | 8 | 3 | 159 |
| core44_launchcost_unpinned | 2 | 3 | 152 |
| core44_pair_qwen_b1_unpinned | 18 | 4 | 137 |
| core44_launchcost | 1 | 3 | 158 |
| core44_pair_qwen_b1 | 12 | 4 | 162 |
| core44_pair_llama | 8 | 3 | 161 |
| core45_launchcost | 1 | 4 | 161 |
| core45_pair_qwen_b1 | 12 | 4 | 162 |
| core45_launchcost_unpinned | 2 | 3 | 150 |
| core45_pair_qwen_b1_unpinned | 19 | 4 | 136 |

## selftest

self-test | exit 0 | 0.4 min | `results\night\rtx-4080-super\20261207-020705\selftest`

15 passed, 0 skipped, 0 failed

## launchcost_start

launch cost, pinned to the performance cores | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261207-020705\launchcost_start`

Intel(R) Core(TM) i7-14700K | affinity 16 of 28 (0xffff) | power plan High performance | load 0.3% | performance 130.0% | GPU NVIDIA GeForce RTX 4080 SUPER

| item | us per call | us per op | what |
|---|---:|---:|---|
| python | 5.5 | 5.45 | pure Python, sum(range(1000)): the host's single-thread speed |
| torch_cpu_op | 2.3 | 2.34 | one PyTorch op on a CPU tensor (dispatcher, no CUDA) |
| cuda_op | 6.7 | 6.71 | one tiny CUDA kernel launched by PyTorch |
| index_select | 7.2 | 7.22 | one index_select (a sparse_dw gather) |
| bmm | 12.0 | 11.96 | one small cuBLAS bmm (a sparse_dw tile matmul) |
| sync | 2.3 | 2.34 | torch.cuda.synchronize() with nothing queued (round trip) |
| fused_1w | 16.6 | 16.58 | tile_dw_fused, one weight (one sparse_dw_fused launch; ~112 per backward) |
| group_7 | 49.3 | 7.05 | TileGroup over 7 weights, check=False (one sparse_dw_layer launch) |
| group_7_checked | 59.4 | 8.48 | the same with check=True (inputs validated) |
| group_112 | 66.1 | 0.59 | TileGroup over 112 weights, check=False (one sparse_dw_model launch) |
| group_112_checked | 174.6 | 1.56 | the same with check=True (inputs validated) |
| set_grad_112 | 68.3 | 0.61 | split a launch's output and set 112 .grad (DeferredWPass.flush) |
| scatter_112 | 9.5 | 0.08 | TileGroup.scatter: the write-back of 112 weights in one launch (--writeback grouped) |
| writeback_loop_112 | 1681.7 | 15.02 | the write-back as one indexed copy per weight, 112 weights (--writeback loop) |
| adamw_112 | 238.8 | 2.13 | fused AdamW step over 112 tile tensors (TileAdamW's step) |
| adamw_1 | 36.6 | 36.57 | fused AdamW step over the same tiles as one tensor |

## launchcost_start_unpinned

launch cost, unpinned (Windows picks the cores) | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261207-020705\launchcost_start_unpinned`

Intel(R) Core(TM) i7-14700K | affinity 28 of 28 (0xfffffff) | power plan High performance | load 11.4% | performance 123.0% | GPU NVIDIA GeForce RTX 4080 SUPER

| item | us per call | us per op | what |
|---|---:|---:|---|
| python | 5.4 | 5.39 | pure Python, sum(range(1000)): the host's single-thread speed |
| torch_cpu_op | 2.6 | 2.63 | one PyTorch op on a CPU tensor (dispatcher, no CUDA) |
| cuda_op | 6.6 | 6.58 | one tiny CUDA kernel launched by PyTorch |
| index_select | 7.1 | 7.08 | one index_select (a sparse_dw gather) |
| bmm | 11.2 | 11.15 | one small cuBLAS bmm (a sparse_dw tile matmul) |
| sync | 2.3 | 2.25 | torch.cuda.synchronize() with nothing queued (round trip) |
| fused_1w | 22.1 | 22.15 | tile_dw_fused, one weight (one sparse_dw_fused launch; ~112 per backward) |
| group_7 | 50.0 | 7.14 | TileGroup over 7 weights, check=False (one sparse_dw_layer launch) |
| group_7_checked | 60.4 | 8.63 | the same with check=True (inputs validated) |
| group_112 | 66.3 | 0.59 | TileGroup over 112 weights, check=False (one sparse_dw_model launch) |
| group_112_checked | 173.9 | 1.55 | the same with check=True (inputs validated) |
| set_grad_112 | 66.8 | 0.60 | split a launch's output and set 112 .grad (DeferredWPass.flush) |
| scatter_112 | 11.6 | 0.10 | TileGroup.scatter: the write-back of 112 weights in one launch (--writeback grouped) |
| writeback_loop_112 | 1674.7 | 14.95 | the write-back as one indexed copy per weight, 112 weights (--writeback loop) |
| adamw_112 | 240.6 | 2.15 | fused AdamW step over 112 tile tensors (TileAdamW's step) |
| adamw_1 | 35.6 | 35.58 | fused AdamW step over the same tiles as one tensor |

## pin_qwen_b1

Qwen-1.5B batch 1 (CPU-bound), pinned, 5 repeats | exit 0 | 13.6 min | `results\night\rtx-4080-super\20261207-020705\pin_qwen_b1`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_layer, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 5 repeats, arm order rotated each repeat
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
| dx_only | 102.5 ± 0.3 | 62.6 ± 0.2 | n/a | 6.91 ± 0.00 |
| lora | 129.9 ± 3.7 | 73.9 ± 0.1 | 2.7 ± 0.0 | 7.67 ± 0.00 |
| sparse_dw_fused_d0.01 | 107.0 ± 0.8 | 64.7 ± 0.5 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_layer_d0.01 | 106.9 ± 1.3 | 63.4 ± 0.7 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_model_d0.01 | 106.7 ± 3.6 | 63.0 ± 0.0 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_fused_d0.05 | 111.2 ± 0.6 | 65.8 ± 0.5 | 4.3 ± 0.3 | 7.96 ± 0.00 |
| sparse_dw_layer_d0.05 | 110.9 ± 0.3 | 64.4 ± 0.2 | 4.2 ± 0.0 | 7.97 ± 0.00 |
| sparse_dw_model_d0.05 | 109.8 ± 0.3 | 64.3 ± 0.2 | 4.2 ± 0.0 | 7.96 ± 0.00 |
| sparse_dw_fused_d0.1 | 115.0 ± 0.5 | 66.9 ± 0.3 | 6.4 ± 0.0 | 8.29 ± 0.00 |
| sparse_dw_layer_d0.1 | 114.9 ± 0.4 | 65.8 ± 0.2 | 6.4 ± 0.0 | 8.28 ± 0.00 |
| sparse_dw_model_d0.1 | 113.2 ± 0.4 | 65.2 ± 0.0 | 6.4 ± 0.0 | 8.27 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.043 ± 0.007 | 2.14 ± 0.59 | n/a |
| 0.05 | n/a | n/a | 1.084 ± 0.008 | 3.23 ± 0.32 | n/a |
| 0.1 | n/a | n/a | 1.122 ± 0.004 | 4.35 ± 0.11 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / masked | gap recovered | sparse_dw_layer / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.043 ± 0.012 | 0.84 ± 0.79 | n/a |
| 0.05 | n/a | n/a | 1.082 ± 0.005 | 1.84 ± 0.05 | n/a |
| 0.1 | n/a | n/a | 1.120 ± 0.003 | 3.22 ± 0.08 | n/a |

sparse_dw_layer / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_layer) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.041 ± 0.037 | 0.43 ± 0.19 | n/a |
| 0.05 | n/a | n/a | 1.070 ± 0.005 | 1.75 ± 0.06 | n/a |
| 0.1 | n/a | n/a | 1.104 ± 0.004 | 2.68 ± 0.17 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / sparse_dw_fused | sparse_dw_model / sparse_dw_fused | sparse_dw_model / sparse_dw_layer |
|---:|---:|---:|---:|
| 0.01 | 1.000 ± 0.006 | 0.998 ± 0.036 | 0.998 ± 0.039 |
| 0.05 | 0.998 ± 0.006 | 0.987 ± 0.007 | 0.990 ± 0.003 |
| 0.1 | 0.999 ± 0.004 | 0.984 ± 0.004 | 0.985 ± 0.004 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_layer / lora | sparse_dw_fused / lora |
|---:|---:|---:|---:|
| 0.01 | 0.822 ± 0.016 | 0.824 ± 0.030 | 0.824 ± 0.026 |
| 0.05 | 0.846 ± 0.024 | 0.855 ± 0.024 | 0.856 ± 0.022 |
| 0.1 | 0.872 ± 0.026 | 0.885 ± 0.028 | 0.886 ± 0.027 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## pin_qwen_b1_loop

Qwen-1.5B batch 1 with the per-weight write-back, pinned: compare sparse_dw_model / dx_only with pin_qwen_b1 | exit 0 | 3.5 min | `results\night\rtx-4080-super\20261207-020705\pin_qwen_b1_loop`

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
| dx_only | 102.9 ± 0.1 | 62.4 ± 0.0 | n/a | 6.91 ± 0.00 |
| sparse_dw_model_d0.05 | 110.6 ± 0.2 | 64.3 ± 0.0 | 4.2 ± 0.0 | 7.96 ± 0.00 |
| sparse_dw_model_d0.1 | 114.1 ± 0.4 | 65.2 ± 0.0 | 6.4 ± 0.0 | 8.27 ± 0.00 |

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.05 | n/a | n/a | 1.075 ± 0.002 | 1.81 ± 0.05 | n/a |
| 0.1 | n/a | n/a | 1.109 ± 0.005 | 2.78 ± 0.01 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

## pin_llama_b1

Llama batch 1, pinned, 4 repeats (unreadable in the wpass run) | exit 0 | 8.5 min | `results\night\rtx-4080-super\20261207-020705\pin_llama_b1`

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
| dx_only | 80.1 ± 0.1 | 51.0 ± 0.1 | n/a | 5.20 ± 0.00 |
| lora | 93.4 ± 0.2 | 57.1 ± 0.1 | 1.7 ± 0.0 | 5.63 ± 0.00 |
| sparse_dw_fused_d0.01 | 81.9 ± 0.3 | 52.0 ± 0.0 | 1.0 ± 0.0 | 5.62 ± 0.00 |
| sparse_dw_layer_d0.01 | 81.5 ± 0.1 | 51.2 ± 0.1 | 1.0 ± 0.0 | 5.62 ± 0.00 |
| sparse_dw_model_d0.01 | 80.7 ± 0.0 | 51.3 ± 0.1 | 1.0 ± 0.0 | 5.62 ± 0.00 |
| sparse_dw_fused_d0.05 | 84.1 ± 0.0 | 52.7 ± 0.1 | 2.7 ± 0.0 | 5.85 ± 0.00 |
| sparse_dw_layer_d0.05 | 84.4 ± 0.1 | 52.3 ± 0.1 | 2.7 ± 0.0 | 5.85 ± 0.00 |
| sparse_dw_model_d0.05 | 83.5 ± 0.0 | 52.1 ± 0.0 | 2.7 ± 0.0 | 5.84 ± 0.00 |
| sparse_dw_fused_d0.1 | 87.7 ± 0.1 | 53.8 ± 0.1 | 4.9 ± 0.0 | 6.12 ± 0.00 |
| sparse_dw_layer_d0.1 | 88.0 ± 0.1 | 53.1 ± 0.0 | 4.9 ± 0.0 | 6.12 ± 0.00 |
| sparse_dw_model_d0.1 | 87.3 ± 0.3 | 52.9 ± 0.0 | 4.9 ± 0.0 | 6.12 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.023 ± 0.005 | 1.04 ± 0.08 | n/a |
| 0.05 | n/a | n/a | 1.050 ± 0.002 | 1.70 ± 0.12 | n/a |
| 0.1 | n/a | n/a | 1.095 ± 0.002 | 2.80 ± 0.14 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / masked | gap recovered | sparse_dw_layer / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.018 ± 0.002 | 0.26 ± 0.14 | n/a |
| 0.05 | n/a | n/a | 1.055 ± 0.002 | 1.34 ± 0.11 | n/a |
| 0.1 | n/a | n/a | 1.099 ± 0.001 | 2.13 ± 0.09 | n/a |

sparse_dw_layer / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_layer) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.008 ± 0.001 | 0.29 ± 0.11 | n/a |
| 0.05 | n/a | n/a | 1.043 ± 0.001 | 1.15 ± 0.09 | n/a |
| 0.1 | n/a | n/a | 1.090 ± 0.004 | 1.91 ± 0.08 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / sparse_dw_fused | sparse_dw_model / sparse_dw_fused | sparse_dw_model / sparse_dw_layer |
|---:|---:|---:|---:|
| 0.01 | 0.995 ± 0.003 | 0.984 ± 0.004 | 0.989 ± 0.001 |
| 0.05 | 1.004 ± 0.000 | 0.993 ± 0.001 | 0.989 ± 0.001 |
| 0.1 | 1.003 ± 0.002 | 0.995 ± 0.004 | 0.992 ± 0.004 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_layer / lora | sparse_dw_fused / lora |
|---:|---:|---:|---:|
| 0.01 | 0.863 ± 0.002 | 0.873 ± 0.002 | 0.877 ± 0.004 |
| 0.05 | 0.893 ± 0.002 | 0.904 ± 0.002 | 0.900 ± 0.002 |
| 0.1 | 0.934 ± 0.005 | 0.942 ± 0.002 | 0.939 ± 0.002 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## pin_llama

Llama batch 2, pinned, 5 repeats: sparse_dw_model against sparse_dw_fused again | exit 0 | 9.2 min | `results\night\rtx-4080-super\20261207-020705\pin_llama`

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
| dx_only | 155.8 ± 0.2 | 101.0 ± 0.1 | n/a | 8.09 ± 0.00 |
| lora | 182.4 ± 0.2 | 111.6 ± 0.0 | 1.7 ± 0.0 | 8.88 ± 0.00 |
| sparse_dw_fused_d0.01 | 157.9 ± 0.2 | 101.7 ± 0.1 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_model_d0.01 | 156.8 ± 0.1 | 101.5 ± 0.1 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_fused_d0.05 | 161.9 ± 0.3 | 103.7 ± 0.1 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_model_d0.05 | 160.6 ± 0.2 | 103.2 ± 0.1 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_fused_d0.1 | 166.6 ± 0.2 | 105.8 ± 0.1 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| sparse_dw_model_d0.1 | 164.5 ± 0.2 | 104.6 ± 0.0 | 4.9 ± 0.0 | 9.36 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.013 ± 0.002 | 0.68 ± 0.06 | n/a |
| 0.05 | n/a | n/a | 1.039 ± 0.003 | 2.65 ± 0.11 | n/a |
| 0.1 | n/a | n/a | 1.069 ± 0.002 | 4.72 ± 0.06 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.007 ± 0.002 | 0.45 ± 0.07 | n/a |
| 0.05 | n/a | n/a | 1.031 ± 0.002 | 2.16 ± 0.10 | n/a |
| 0.1 | n/a | n/a | 1.056 ± 0.002 | 3.53 ± 0.09 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / sparse_dw_fused |
|---:|---:|
| 0.01 | 0.993 ± 0.002 |
| 0.05 | 0.992 ± 0.001 |
| 0.1 | 0.987 ± 0.000 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_fused / lora |
|---:|---:|---:|
| 0.01 | 0.860 ± 0.001 | 0.866 ± 0.000 |
| 0.05 | 0.880 ± 0.002 | 0.888 ± 0.002 |
| 0.1 | 0.902 ± 0.002 | 0.914 ± 0.002 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## pin_llama_loop

Llama batch 2 with the per-weight write-back, pinned: compare with pin_llama | exit 0 | 4.5 min | `results\night\rtx-4080-super\20261207-020705\pin_llama_loop`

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
| dx_only | 155.8 ± 0.1 | 101.0 ± 0.1 | n/a | 8.09 ± 0.00 |
| sparse_dw_model_d0.01 | 157.7 ± 0.2 | 101.6 ± 0.1 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_model_d0.05 | 161.1 ± 0.2 | 103.2 ± 0.0 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_model_d0.2 | 174.1 ± 0.2 | 108.4 ± 0.1 | 9.3 ± 0.0 | 9.91 ± 0.00 |

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.012 ± 0.002 | 0.53 ± 0.12 | n/a |
| 0.05 | n/a | n/a | 1.034 ± 0.002 | 2.13 ± 0.07 | n/a |
| 0.2 | n/a | n/a | 1.117 ± 0.002 | 7.35 ± 0.11 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

## launchcost_mid

launch cost halfway, pinned | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261207-020705\launchcost_mid`

Intel(R) Core(TM) i7-14700K | affinity 16 of 28 (0xffff) | power plan High performance | load 0.4% | performance 109.3% | GPU NVIDIA GeForce RTX 4080 SUPER

| item | us per call | us per op | what |
|---|---:|---:|---|
| python | 5.4 | 5.38 | pure Python, sum(range(1000)): the host's single-thread speed |
| torch_cpu_op | 2.3 | 2.31 | one PyTorch op on a CPU tensor (dispatcher, no CUDA) |
| cuda_op | 5.8 | 5.76 | one tiny CUDA kernel launched by PyTorch |
| index_select | 7.4 | 7.36 | one index_select (a sparse_dw gather) |
| bmm | 9.1 | 9.13 | one small cuBLAS bmm (a sparse_dw tile matmul) |
| sync | 2.2 | 2.24 | torch.cuda.synchronize() with nothing queued (round trip) |
| fused_1w | 15.2 | 15.25 | tile_dw_fused, one weight (one sparse_dw_fused launch; ~112 per backward) |
| group_7 | 46.8 | 6.69 | TileGroup over 7 weights, check=False (one sparse_dw_layer launch) |
| group_7_checked | 59.1 | 8.45 | the same with check=True (inputs validated) |
| group_112 | 66.0 | 0.59 | TileGroup over 112 weights, check=False (one sparse_dw_model launch) |
| group_112_checked | 173.1 | 1.55 | the same with check=True (inputs validated) |
| set_grad_112 | 66.5 | 0.59 | split a launch's output and set 112 .grad (DeferredWPass.flush) |
| scatter_112 | 10.0 | 0.09 | TileGroup.scatter: the write-back of 112 weights in one launch (--writeback grouped) |
| writeback_loop_112 | 1494.0 | 13.34 | the write-back as one indexed copy per weight, 112 weights (--writeback loop) |
| adamw_112 | 240.8 | 2.15 | fused AdamW step over 112 tile tensors (TileAdamW's step) |
| adamw_1 | 37.3 | 37.33 | fused AdamW step over the same tiles as one tensor |

## unpinned_qwen_b1

Qwen-1.5B batch 1 unpinned (control for pin_qwen_b1) | exit 0 | 9.0 min | `results\night\rtx-4080-super\20261207-020705\unpinned_qwen_b1`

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

batch 1 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 106.6 ± 0.4 | 62.5 ± 0.0 | n/a | 6.91 ± 0.00 |
| lora | 190.4 ± 1.2 | 73.5 ± 0.0 | 2.7 ± 0.0 | 7.67 ± 0.00 |
| sparse_dw_fused_d0.05 | 122.2 ± 1.3 | 65.5 ± 0.1 | 4.2 ± 0.0 | 7.96 ± 0.00 |
| sparse_dw_model_d0.05 | 118.9 ± 0.2 | 64.1 ± 0.1 | 4.2 ± 0.0 | 7.96 ± 0.00 |
| sparse_dw_fused_d0.1 | 124.5 ± 0.1 | 66.8 ± 0.1 | 6.4 ± 0.0 | 8.29 ± 0.00 |
| sparse_dw_model_d0.1 | 122.9 ± 0.4 | 65.2 ± 0.1 | 6.4 ± 0.0 | 8.27 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.05 | n/a | n/a | 1.147 ± 0.010 | 3.04 ± 0.09 | n/a |
| 0.1 | n/a | n/a | 1.168 ± 0.004 | 4.32 ± 0.07 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.05 | n/a | n/a | 1.116 ± 0.005 | 1.64 ± 0.11 | n/a |
| 0.1 | n/a | n/a | 1.153 ± 0.005 | 2.73 ± 0.09 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / sparse_dw_fused |
|---:|---:|
| 0.05 | 0.973 ± 0.010 |
| 0.1 | 0.987 ± 0.003 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_fused / lora |
|---:|---:|---:|
| 0.05 | 0.624 ± 0.004 | 0.642 ± 0.010 |
| 0.1 | 0.646 ± 0.005 | 0.654 ± 0.004 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## launchcost_end

launch cost after the main plan, pinned | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261207-020705\launchcost_end`

Intel(R) Core(TM) i7-14700K | affinity 16 of 28 (0xffff) | power plan High performance | load 0.1% | performance 120.8% | GPU NVIDIA GeForce RTX 4080 SUPER

| item | us per call | us per op | what |
|---|---:|---:|---|
| python | 5.3 | 5.34 | pure Python, sum(range(1000)): the host's single-thread speed |
| torch_cpu_op | 2.5 | 2.46 | one PyTorch op on a CPU tensor (dispatcher, no CUDA) |
| cuda_op | 5.4 | 5.36 | one tiny CUDA kernel launched by PyTorch |
| index_select | 16.0 | 15.97 | one index_select (a sparse_dw gather) |
| bmm | 9.4 | 9.38 | one small cuBLAS bmm (a sparse_dw tile matmul) |
| sync | 2.3 | 2.26 | torch.cuda.synchronize() with nothing queued (round trip) |
| fused_1w | 15.0 | 14.96 | tile_dw_fused, one weight (one sparse_dw_fused launch; ~112 per backward) |
| group_7 | 46.5 | 6.64 | TileGroup over 7 weights, check=False (one sparse_dw_layer launch) |
| group_7_checked | 59.8 | 8.54 | the same with check=True (inputs validated) |
| group_112 | 71.5 | 0.64 | TileGroup over 112 weights, check=False (one sparse_dw_model launch) |
| group_112_checked | 194.6 | 1.74 | the same with check=True (inputs validated) |
| set_grad_112 | 67.5 | 0.60 | split a launch's output and set 112 .grad (DeferredWPass.flush) |
| scatter_112 | 9.8 | 0.09 | TileGroup.scatter: the write-back of 112 weights in one launch (--writeback grouped) |
| writeback_loop_112 | 1276.6 | 11.40 | the write-back as one indexed copy per weight, 112 weights (--writeback loop) |
| adamw_112 | 242.1 | 2.16 | fused AdamW step over 112 tile tensors (TileAdamW's step) |
| adamw_1 | 39.6 | 39.62 | fused AdamW step over the same tiles as one tensor |

## launchcost_end_unpinned

launch cost after the main plan, unpinned | exit 0 | 0.3 min | `results\night\rtx-4080-super\20261207-020705\launchcost_end_unpinned`

Intel(R) Core(TM) i7-14700K | affinity 28 of 28 (0xfffffff) | power plan High performance | load 0.7% | performance 124.8% | GPU NVIDIA GeForce RTX 4080 SUPER

| item | us per call | us per op | what |
|---|---:|---:|---|
| python | 11.1 | 11.14 | pure Python, sum(range(1000)): the host's single-thread speed |
| torch_cpu_op | 8.0 | 8.04 | one PyTorch op on a CPU tensor (dispatcher, no CUDA) |
| cuda_op | 5.6 | 5.59 | one tiny CUDA kernel launched by PyTorch |
| index_select | 19.1 | 19.05 | one index_select (a sparse_dw gather) |
| bmm | 32.4 | 32.35 | one small cuBLAS bmm (a sparse_dw tile matmul) |
| sync | 5.8 | 5.84 | torch.cuda.synchronize() with nothing queued (round trip) |
| fused_1w | 49.2 | 49.24 | tile_dw_fused, one weight (one sparse_dw_fused launch; ~112 per backward) |
| group_7 | 107.7 | 15.39 | TileGroup over 7 weights, check=False (one sparse_dw_layer launch) |
| group_7_checked | 138.6 | 19.80 | the same with check=True (inputs validated) |
| group_112 | 135.0 | 1.21 | TileGroup over 112 weights, check=False (one sparse_dw_model launch) |
| group_112_checked | 317.9 | 2.84 | the same with check=True (inputs validated) |
| set_grad_112 | 214.4 | 1.92 | split a launch's output and set 112 .grad (DeferredWPass.flush) |
| scatter_112 | 25.4 | 0.23 | TileGroup.scatter: the write-back of 112 weights in one launch (--writeback grouped) |
| writeback_loop_112 | 4270.6 | 38.13 | the write-back as one indexed copy per weight, 112 weights (--writeback loop) |
| adamw_112 | 500.9 | 4.47 | fused AdamW step over 112 tile tensors (TileAdamW's step) |
| adamw_1 | 88.2 | 88.25 | fused AdamW step over the same tiles as one tensor |

