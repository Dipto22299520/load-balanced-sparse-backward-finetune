# Night run

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | started 2026-12-04T20:35:27 | ran 3.0 h of a 3.0 h budget | **time budget used up**
- jobs: 58 run, 0 with a non-zero exit

| job | what | exit | minutes |
|---|---|---:|---:|
| selftest | self-test (first grouped-kernel compiles) | 0 | 0.3 |
| tb1_llama_M2048_B128 | tilebench Llama-3.2-1B M=2048 B=128 | 0 | 0.8 |
| tb1_llama_M2048_B64 | tilebench Llama-3.2-1B M=2048 B=64 | 0 | 0.6 |
| tb1_qwen_M1024_B128 | tilebench Qwen2.5-1.5B M=1024 B=128 | 0 | 0.7 |
| tb1_llama_M1024_B128 | tilebench Llama-3.2-1B M=1024 B=128 | 0 | 0.3 |
| tb1_llama_M4096_B128 | tilebench Llama-3.2-1B M=4096 B=128 | 0 | 0.6 |
| grouped_llama | Llama, 6 densities 0.5-20%: per-weight vs per-layer vs per-backward launches vs LoRA, 5 repeats | 0 | 33.3 |
| grouped_qwen_b1 | Qwen-1.5B batch 1 (CPU-bound: fewer launches should help most), 3 repeats | 0 | 12.5 |
| grouped_qwen_b2 | Qwen-1.5B batch 2, 4 repeats (no sparse_dw_model: does not fit) | 0 | 13.6 |
| grouped_qwen3b | Qwen-3B batch 1, 4 repeats (no sparse_dw_model: does not fit) | 0 | 16.7 |
| grouped_llama_block64 | Llama, 64x64 tiles (4x the tiles: more per-tile work to group) | 0 | 10.4 |
| tb2_llama_M2048_B128 | tilebench Llama-3.2-1B M=2048 B=128 | 0 | 0.3 |
| tb2_llama_M2048_B64 | tilebench Llama-3.2-1B M=2048 B=64 | 0 | 0.3 |
| tb2_qwen_M1024_B128 | tilebench Qwen2.5-1.5B M=1024 B=128 | 0 | 0.4 |
| core rounds | 44 jobs | 0 failed | 90 |

## Core rounds (Llama-3.2-1B, density 0.05): drift and noise over the night

| round | start | dx_only ms | per-weight eff | pooled/all eff | sparse_dw_fused / dx_only | sparse_dw_fused / lora | fused+split eff | sparse_dw_layer / lora | sparse_dw_model / lora | sparse_dw_layer / sparse_dw_fused | sparse_dw_model / sparse_dw_fused | layer+split eff | all+split eff |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 22:06 | 156.8 | 0.358 | 0.412 | 1.041 | 0.887 | 0.272 | 0.891 | 0.883 | 1.005 | 0.996 | 0.510 | 0.649 |
| 2 | 22:10 | 156.6 | 0.357 | 0.412 | 1.040 | 0.885 | 0.274 | 0.891 | 0.882 | 1.007 | 0.996 | 0.511 | 0.648 |
| 3 | 22:14 | 156.7 | 0.357 | 0.411 | 1.042 | 0.888 | 0.274 | 0.893 | 0.882 | 1.005 | 0.994 | 0.510 | 0.649 |
| 4 | 22:18 | 156.7 | 0.357 | 0.411 | 1.042 | 0.887 | 0.272 | 0.890 | 0.880 | 1.004 | 0.993 | 0.512 | 0.649 |
| 5 | 22:22 | 156.7 | 0.357 | 0.411 | 1.040 | 0.886 | 0.273 | 0.892 | 0.882 | 1.007 | 0.995 | 0.511 | 0.650 |
| 6 | 22:27 | 157.0 | 0.358 | 0.411 | 1.039 | 0.885 | 0.271 | 0.889 | 0.881 | 1.004 | 0.995 | 0.511 | 0.650 |
| 7 | 22:31 | 156.8 | 0.357 | 0.412 | 1.040 | 0.887 | 0.276 | 0.889 | 0.881 | 1.003 | 0.994 | 0.511 | 0.650 |
| 8 | 22:35 | 156.8 | 0.357 | 0.411 | 1.040 | 0.885 | 0.267 | 0.889 | 0.880 | 1.005 | 0.994 | 0.511 | 0.647 |
| 9 | 22:39 | 157.0 | 0.371 | 0.427 | 1.037 | 0.888 | 0.280 | 0.893 | 0.884 | 1.006 | 0.996 | 0.529 | 0.673 |
| 10 | 22:43 | 156.9 | 0.357 | 0.412 | 1.037 | 0.885 | 0.273 | 0.892 | 0.883 | 1.008 | 0.998 | 0.511 | 0.648 |
| 11 | 22:47 | 157.0 | 0.357 | 0.412 | 1.038 | 0.888 | 0.273 | 0.893 | 0.884 | 1.005 | 0.995 | 0.507 | 0.647 |
| 12 | 22:51 | 157.3 | 0.357 | 0.412 | 1.037 | 0.886 | 0.272 | 0.889 | 0.882 | 1.004 | 0.996 | 0.509 | 0.647 |
| 13 | 22:55 | 157.0 | 0.358 | 0.412 | 1.041 | 0.887 | 0.272 | 0.891 | 0.882 | 1.004 | 0.995 | 0.508 | 0.650 |
| 14 | 23:00 | 156.9 | 0.358 | 0.412 | 1.041 | 0.887 | 0.273 | 0.893 | 0.882 | 1.007 | 0.995 | 0.509 | 0.649 |
| 15 | 23:04 | 157.0 | 0.358 | 0.412 | 1.040 | 0.887 | 0.271 | 0.892 | 0.882 | 1.006 | 0.994 | 0.507 | 0.648 |
| 16 | 23:08 | 156.9 | 0.357 | 0.412 | 1.040 | 0.886 | 0.273 | 0.892 | 0.882 | 1.007 | 0.996 | 0.508 | 0.650 |
| 17 | 23:12 | 156.8 | 0.358 | 0.411 | 1.041 | 0.886 | 0.268 | 0.891 | 0.881 | 1.006 | 0.994 | 0.508 | 0.650 |
| 18 | 23:16 | 156.8 | 0.358 | 0.411 | 1.041 | 0.887 | 0.272 | 0.890 | 0.882 | 1.004 | 0.995 | 0.508 | 0.648 |
| 19 | 23:20 | 156.9 | 0.358 | 0.412 | 1.041 | 0.887 | 0.271 | 0.894 | 0.882 | 1.007 | 0.994 | 0.510 | 0.648 |
| 20 | 23:24 | 156.7 | 0.358 | 0.412 | 1.041 | 0.887 | 0.273 | 0.891 | 0.882 | 1.004 | 0.995 | 0.511 | 0.649 |
| 21 | 23:28 | 156.9 | 0.358 | 0.412 | 1.041 | 0.886 | 0.272 | 0.890 | 0.880 | 1.005 | 0.993 | 0.513 | 0.651 |
| 22 | 23:33 | 157.0 | 0.358 | 0.411 | 1.042 | 0.887 | 0.272 | 0.890 | 0.880 | 1.003 | 0.991 | 0.512 | 0.649 |
| **mean ± std** | | 156.875 ± 0.159 | 0.358 ± 0.003 | 0.412 ± 0.003 | 1.040 ± 0.002 | 0.886 ± 0.001 | 0.272 ± 0.003 | 0.891 ± 0.001 | 0.882 ± 0.001 | 1.005 ± 0.001 | 0.995 ± 0.001 | 0.511 ± 0.004 | 0.650 ± 0.005 |

eff = ideal / measured tile dW time (tilebench). Ratios are means of each round's 2 repeats.

## GPU over the night

364 samples, every 30 s

| field | min | median | max |
|---|---:|---:|---:|
| clocks.current.sm [MHz] | 210 | 2595 | 2790 |
| clocks.current.memory [MHz] | 405 | 11251 | 11251 |
| temperature.gpu | 36 | 42 | 65 |
| power.draw [W] | 9.6 | 56.17 | 297.44 |
| utilization.gpu [%] | 0 | 0 | 100 |
| memory.used [MiB] | 724 | 9469 | 15556 |

clock event reasons (bitmask, count of samples): 0x0000000000000000 x255, 0x0000000000000001 x107, 0x0000000000000004 x2

compute processes seen on the GPU (samples): ApplicationFrameHost.exe x182, Code.exe x182, CrossDeviceResume.exe x182, LockApp.exe x182, Notepad.exe x182, SearchHost.exe x182, ShellHost.exe x182, StartMenuExperienceHost.exe x182, WidgetBoard.exe x182, [Insufficient Permissions] x382, explorer.exe x182, msedge.exe x182, msedgewebview2.exe x182, python.exe x351

## selftest

self-test (first grouped-kernel compiles) | exit 0 | 0.3 min | `results\night\rtx-4080-super\20261204-203527\selftest`

15 passed, 0 skipped, 0 failed

## tb1_llama_M2048_B128

tilebench Llama-3.2-1B M=2048 B=128 | exit 0 | 0.8 min | `results\night\rtx-4080-super\20261204-203527\tb1_llama_M2048_B128`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 2048 | tile 128 | dense dW 39.22 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.20 | 5.48 (4%) | 0.64 (31%) | 0.52 (39%) | 6.54 | 12.46 |
| 0.01 | 608 | 0.40 | 4.99 (8%) | 1.07 (38%) | 1.01 (40%) | 6.16 | 11.49 |
| 0.02 | 1152 | 0.76 | 4.88 (16%) | 1.97 (39%) | 1.88 (41%) | 6.77 | 12.21 |
| 0.05 | 2960 | 1.95 | 5.48 (36%) | 4.92 (40%) | 4.76 (41%) | 6.80 | 11.69 |
| 0.1 | 5920 | 3.91 | 10.37 (38%) | 9.58 (41%) | 9.50 (41%) | 13.28 | 23.11 |
| 0.2 | 11888 | 7.85 | skipped: gathered tiles do not fit | | | | |

Triton kernels (tiles read in place). fused: one launch per weight, layer: one per decoder layer, all: one for the model, +split: split-K load balancing.

| density | tiles | ideal ms | fused | fused+split | layer | layer+split | all | all+split |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.20 | 5.61 (4%) | 11.62 (2%) | 2.62 (8%) | 2.61 (8%) | 0.80 (25%) | 0.80 (25%) |
| 0.01 | 608 | 0.40 | 5.62 (7%) | 11.84 (3%) | 2.61 (15%) | 2.61 (15%) | 1.19 (34%) | 1.19 (34%) |
| 0.02 | 1152 | 0.76 | 5.57 (14%) | 9.23 (8%) | 2.60 (29%) | 2.59 (29%) | 1.76 (43%) | 1.77 (43%) |
| 0.05 | 2960 | 1.95 | 5.37 (36%) | 7.25 (27%) | 3.83 (51%) | 3.83 (51%) | 3.01 (65%) | 3.01 (65%) |
| 0.1 | 5920 | 3.91 | 6.21 (63%) | 8.97 (44%) | 5.28 (74%) | 5.29 (74%) | 4.38 (89%) | 4.38 (89%) |
| 0.2 | 11888 | 7.85 | 10.00 (78%) | 10.10 (78%) | 9.54 (82%) | 9.43 (83%) | 8.16 (96%) | 8.20 (96%) |


## tb1_llama_M2048_B64

tilebench Llama-3.2-1B M=2048 B=64 | exit 0 | 0.6 min | `results\night\rtx-4080-super\20261204-203527\tb1_llama_M2048_B64`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 2048 | tile 64 | dense dW 39.33 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 1152 | 0.19 | 5.12 (4%) | 0.98 (20%) | 0.93 (20%) | 7.43 | 12.89 |
| 0.01 | 2384 | 0.39 | 4.64 (8%) | 1.97 (20%) | 1.90 (21%) | 6.80 | 11.84 |
| 0.02 | 4736 | 0.78 | 4.83 (16%) | 3.81 (21%) | 3.74 (21%) | 7.44 | 12.24 |
| 0.05 | 11888 | 1.97 | 9.90 (20%) | 9.38 (21%) | 9.34 (21%) | 13.66 | 22.56 |
| 0.1 | 23776 | 3.94 | skipped: gathered tiles do not fit | | | | |
| 0.2 | 47504 | 7.87 | skipped: gathered tiles do not fit | | | | |

Triton kernels (tiles read in place). fused: one launch per weight, layer: one per decoder layer, all: one for the model, +split: split-K load balancing.

| density | tiles | ideal ms | fused | fused+split | layer | layer+split | all | all+split |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 1152 | 0.19 | 5.53 (3%) | 11.82 (2%) | 2.63 (7%) | 2.61 (7%) | 1.14 (17%) | 1.14 (17%) |
| 0.01 | 2384 | 0.39 | 5.98 (7%) | 9.27 (4%) | 2.59 (15%) | 2.61 (15%) | 1.75 (23%) | 1.75 (23%) |
| 0.02 | 4736 | 0.78 | 5.48 (14%) | 9.11 (9%) | 3.03 (26%) | 3.03 (26%) | 2.62 (30%) | 2.62 (30%) |
| 0.05 | 11888 | 1.97 | 5.50 (36%) | 7.38 (27%) | 4.43 (44%) | 4.43 (44%) | 3.91 (50%) | 3.90 (50%) |
| 0.1 | 23776 | 3.94 | 6.38 (62%) | 7.11 (55%) | 5.76 (68%) | 5.80 (68%) | 5.04 (78%) | 5.01 (79%) |
| 0.2 | 47504 | 7.87 | 10.20 (77%) | 10.36 (76%) | 9.65 (82%) | 9.61 (82%) | 9.08 (87%) | 9.05 (87%) |


## tb1_qwen_M1024_B128

tilebench Qwen2.5-1.5B M=1024 B=128 | exit 0 | 0.7 min | `results\night\rtx-4080-super\20261204-203527\tb1_qwen_M1024_B128`

NVIDIA GeForce RTX 4080 SUPER | Qwen/Qwen2.5-1.5B | tokens 1024 | tile 128 | dense dW 26.78 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 448 | 0.15 | 9.19 (2%) | 1.22 (12%) | 0.40 (37%) | 11.36 | 21.04 |
| 0.01 | 784 | 0.26 | 9.07 (3%) | 1.09 (24%) | 0.68 (38%) | 10.63 | 20.73 |
| 0.02 | 1652 | 0.55 | 8.85 (6%) | 1.46 (38%) | 1.40 (40%) | 12.80 | 22.40 |
| 0.05 | 3976 | 1.33 | 8.34 (16%) | 3.49 (38%) | 3.31 (40%) | 12.21 | 21.15 |
| 0.1 | 7952 | 2.66 | 7.75 (34%) | 6.71 (40%) | 6.59 (40%) | 11.78 | 20.27 |
| 0.2 | 16016 | 5.36 | 14.38 (37%) | 13.34 (40%) | 13.22 (41%) | 17.11 | 28.95 |

Triton kernels (tiles read in place). fused: one launch per weight, layer: one per decoder layer, all: one for the model, +split: split-K load balancing.

| density | tiles | ideal ms | fused | fused+split | layer | layer+split | all | all+split |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 448 | 0.15 | 9.99 (2%) | 9.99 (2%) | 4.56 (3%) | 4.55 (3%) | 1.24 (12%) | 1.23 (12%) |
| 0.01 | 784 | 0.26 | 10.01 (3%) | 10.01 (3%) | 4.59 (6%) | 4.63 (6%) | 1.23 (21%) | 1.23 (21%) |
| 0.02 | 1652 | 0.55 | 9.96 (6%) | 9.92 (6%) | 4.61 (12%) | 4.58 (12%) | 1.58 (35%) | 1.58 (35%) |
| 0.05 | 3976 | 1.33 | 9.96 (13%) | 9.94 (13%) | 4.62 (29%) | 4.58 (29%) | 2.42 (55%) | 2.43 (55%) |
| 0.1 | 7952 | 2.66 | 4.99 (53%) | 4.98 (53%) | 4.31 (62%) | 4.31 (62%) | 3.25 (82%) | 3.24 (82%) |
| 0.2 | 16016 | 5.36 | 7.47 (72%) | 7.50 (72%) | 7.14 (75%) | 7.23 (74%) | 5.77 (93%) | 5.78 (93%) |


## tb1_llama_M1024_B128

tilebench Llama-3.2-1B M=1024 B=128 | exit 0 | 0.3 min | `results\night\rtx-4080-super\20261204-203527\tb1_llama_M1024_B128`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 1024 | tile 128 | dense dW 19.72 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.10 | 1.65 (6%) | 0.31 (32%) | 0.27 (38%) | 1.95 | 3.91 |
| 0.01 | 608 | 0.20 | 1.55 (13%) | 0.57 (35%) | 0.52 (39%) | 2.11 | 4.11 |
| 0.02 | 1152 | 0.38 | 1.50 (25%) | 1.00 (38%) | 0.96 (40%) | 2.27 | 4.42 |
| 0.05 | 2960 | 0.98 | 3.14 (31%) | 2.58 (38%) | 2.45 (40%) | 3.65 | 5.67 |
| 0.1 | 5920 | 1.97 | 5.39 (36%) | 4.98 (39%) | 4.89 (40%) | 6.09 | 10.38 |
| 0.2 | 11888 | 3.95 | 10.29 (38%) | 9.90 (40%) | 9.82 (40%) | 12.35 | 21.48 |

Triton kernels (tiles read in place). fused: one launch per weight, layer: one per decoder layer, all: one for the model, +split: split-K load balancing.

| density | tiles | ideal ms | fused | fused+split | layer | layer+split | all | all+split |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.10 | 1.77 (6%) | 1.77 (6%) | 1.52 (7%) | 1.28 (8%) | 0.44 (23%) | 0.44 (23%) |
| 0.01 | 608 | 0.20 | 1.75 (12%) | 1.75 (12%) | 1.27 (16%) | 1.27 (16%) | 0.64 (32%) | 0.64 (32%) |
| 0.02 | 1152 | 0.38 | 1.80 (21%) | 1.87 (20%) | 1.86 (21%) | 1.86 (21%) | 0.94 (41%) | 0.93 (41%) |
| 0.05 | 2960 | 0.98 | 2.13 (46%) | 2.12 (46%) | 2.13 (46%) | 2.15 (46%) | 1.59 (62%) | 1.59 (62%) |
| 0.1 | 5920 | 1.97 | 3.23 (61%) | 3.23 (61%) | 2.95 (67%) | 3.03 (65%) | 2.35 (84%) | 2.30 (86%) |
| 0.2 | 11888 | 3.95 | 5.22 (76%) | 5.21 (76%) | 4.99 (79%) | 5.02 (79%) | 4.22 (94%) | 4.23 (93%) |


## tb1_llama_M4096_B128

tilebench Llama-3.2-1B M=4096 B=128 | exit 0 | 0.6 min | `results\night\rtx-4080-super\20261204-203527\tb1_llama_M4096_B128`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 4096 | tile 128 | dense dW 75.66 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.39 | 1.99 (19%) | 1.01 (38%) | 0.97 (40%) | 2.26 | 4.51 |
| 0.01 | 608 | 0.77 | 4.82 (16%) | 2.03 (38%) | 1.94 (40%) | 6.11 | 11.23 |
| 0.02 | 1152 | 1.47 | 4.65 (32%) | 3.72 (39%) | 3.65 (40%) | 6.66 | 11.75 |
| 0.05 | 2960 | 3.77 | 10.27 (37%) | 9.52 (40%) | 9.35 (40%) | 15.14 | 25.57 |
| 0.1 | 5920 | 7.54 | skipped: gathered tiles do not fit | | | | |
| 0.2 | 11888 | 15.14 | skipped: gathered tiles do not fit | | | | |

Triton kernels (tiles read in place). fused: one launch per weight, layer: one per decoder layer, all: one for the model, +split: split-K load balancing.

| density | tiles | ideal ms | fused | fused+split | layer | layer+split | all | all+split |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.39 | 5.41 (7%) | 12.56 (3%) | 2.61 (15%) | 2.60 (15%) | 1.23 (32%) | 1.23 (32%) |
| 0.01 | 608 | 0.77 | 5.13 (15%) | 11.75 (7%) | 2.60 (30%) | 2.60 (30%) | 1.99 (39%) | 1.99 (39%) |
| 0.02 | 1152 | 1.47 | 5.15 (28%) | 9.00 (16%) | 3.54 (41%) | 3.54 (41%) | 3.11 (47%) | 3.11 (47%) |
| 0.05 | 2960 | 3.77 | 6.77 (56%) | 8.89 (42%) | 6.92 (54%) | 6.87 (55%) | 5.55 (68%) | 5.55 (68%) |
| 0.1 | 5920 | 7.54 | 11.53 (65%) | 11.28 (67%) | 9.58 (79%) | 9.55 (79%) | 8.51 (89%) | 8.53 (88%) |
| 0.2 | 11888 | 15.14 | 19.52 (78%) | 19.57 (77%) | 18.26 (83%) | 18.31 (83%) | 16.13 (94%) | 16.19 (94%) |


## grouped_llama

Llama, 6 densities 0.5-20%: per-weight vs per-layer vs per-backward launches vs LoRA, 5 repeats | exit 0 | 33.3 min | `results\night\rtx-4080-super\20261204-203527\grouped_llama`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_layer, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 5 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count. One launch per weight.
- `sparse_dw_layer`: the W pass deferred: dX at once, then one grouped Triton launch per decoder layer for all of its weights' tiles.
- `sparse_dw_model`: the whole W pass deferred to the end of backward: one grouped launch for every tile of the model (every linear's X and dY stay alive until then).
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### meta-llama/Llama-3.2-1B

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 156.6 ± 0.2 | 100.6 ± 0.0 | n/a | 8.09 ± 0.00 |
| dense_linears | 240.5 ± 0.1 | 139.6 ± 0.2 | 45.5 ± 0.1 | 12.44 ± 0.00 |
| lora | 183.8 ± 0.1 | 111.3 ± 0.1 | 1.7 ± 0.0 | 8.88 ± 0.00 |
| sparse_dw_fused_d0.005 | 159.3 ± 0.1 | 101.2 ± 0.1 | 1.0 ± 0.0 | 8.84 ± 0.00 |
| sparse_dw_layer_d0.005 | 158.9 ± 0.2 | 100.8 ± 0.1 | 1.0 ± 0.0 | 8.84 ± 0.00 |
| sparse_dw_model_d0.005 | 158.3 ± 0.2 | 100.7 ± 0.0 | 1.0 ± 0.0 | 8.84 ± 0.00 |
| sparse_dw_fused_d0.01 | 159.6 ± 0.2 | 101.4 ± 0.2 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_layer_d0.01 | 159.3 ± 0.2 | 101.2 ± 0.0 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_model_d0.01 | 158.6 ± 0.2 | 101.1 ± 0.1 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_fused_d0.02 | 160.4 ± 0.1 | 101.8 ± 0.0 | 1.7 ± 0.0 | 8.92 ± 0.00 |
| sparse_dw_layer_d0.02 | 160.8 ± 0.1 | 101.9 ± 0.0 | 1.7 ± 0.0 | 8.92 ± 0.00 |
| sparse_dw_model_d0.02 | 159.7 ± 0.1 | 101.7 ± 0.1 | 1.7 ± 0.0 | 8.92 ± 0.00 |
| sparse_dw_fused_d0.05 | 163.0 ± 0.2 | 103.4 ± 0.1 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_layer_d0.05 | 163.7 ± 0.1 | 103.4 ± 0.1 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_model_d0.05 | 162.1 ± 0.1 | 102.8 ± 0.1 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_fused_d0.1 | 167.8 ± 0.1 | 105.3 ± 0.1 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| sparse_dw_layer_d0.1 | 167.8 ± 0.3 | 105.1 ± 0.6 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| sparse_dw_model_d0.1 | 166.1 ± 0.2 | 104.2 ± 0.1 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| sparse_dw_fused_d0.2 | 176.4 ± 0.1 | 109.3 ± 0.0 | 9.3 ± 0.0 | 9.92 ± 0.00 |
| sparse_dw_layer_d0.2 | 176.5 ± 0.1 | 108.4 ± 0.0 | 9.3 ± 0.0 | 9.92 ± 0.00 |
| sparse_dw_model_d0.2 | 174.8 ± 0.1 | 108.0 ± 0.0 | 9.3 ± 0.0 | 9.91 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.005 | n/a | n/a | 1.017 ± 0.001 | 0.59 ± 0.08 | 0.19 ± 0.00 |
| 0.01 | n/a | n/a | 1.019 ± 0.002 | 0.80 ± 0.18 | 0.39 ± 0.00 |
| 0.02 | n/a | n/a | 1.024 ± 0.001 | 1.20 ± 0.04 | 0.78 ± 0.00 |
| 0.05 | n/a | n/a | 1.041 ± 0.002 | 2.75 ± 0.08 | 1.95 ± 0.01 |
| 0.1 | n/a | n/a | 1.071 ± 0.002 | 4.74 ± 0.05 | 3.90 ± 0.02 |
| 0.2 | n/a | n/a | 1.126 ± 0.002 | 8.72 ± 0.06 | 7.80 ± 0.05 |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / masked | gap recovered | sparse_dw_layer / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.005 | n/a | n/a | 1.015 ± 0.002 | 0.18 ± 0.05 | 0.19 ± 0.00 |
| 0.01 | n/a | n/a | 1.017 ± 0.003 | 0.60 ± 0.05 | 0.39 ± 0.00 |
| 0.02 | n/a | n/a | 1.026 ± 0.002 | 1.27 ± 0.05 | 0.78 ± 0.00 |
| 0.05 | n/a | n/a | 1.045 ± 0.002 | 2.76 ± 0.06 | 1.95 ± 0.01 |
| 0.1 | n/a | n/a | 1.071 ± 0.003 | 4.53 ± 0.60 | 3.90 ± 0.02 |
| 0.2 | n/a | n/a | 1.127 ± 0.002 | 7.82 ± 0.03 | 7.80 ± 0.05 |

sparse_dw_layer / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_layer) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.005 | n/a | n/a | 1.011 ± 0.002 | 0.13 ± 0.05 | 0.19 ± 0.00 |
| 0.01 | n/a | n/a | 1.013 ± 0.002 | 0.53 ± 0.07 | 0.39 ± 0.00 |
| 0.02 | n/a | n/a | 1.020 ± 0.002 | 1.06 ± 0.04 | 0.78 ± 0.00 |
| 0.05 | n/a | n/a | 1.035 ± 0.002 | 2.21 ± 0.12 | 1.95 ± 0.01 |
| 0.1 | n/a | n/a | 1.061 ± 0.003 | 3.60 ± 0.06 | 3.90 ± 0.02 |
| 0.2 | n/a | n/a | 1.116 ± 0.002 | 7.36 ± 0.07 | 7.80 ± 0.05 |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / sparse_dw_fused | sparse_dw_model / sparse_dw_fused | sparse_dw_model / sparse_dw_layer |
|---:|---:|---:|---:|
| 0.005 | 0.998 ± 0.001 | 0.994 ± 0.001 | 0.996 ± 0.002 |
| 0.01 | 0.998 ± 0.002 | 0.994 ± 0.001 | 0.996 ± 0.002 |
| 0.02 | 1.002 ± 0.001 | 0.996 ± 0.001 | 0.994 ± 0.001 |
| 0.05 | 1.004 ± 0.002 | 0.994 ± 0.001 | 0.990 ± 0.002 |
| 0.1 | 1.000 ± 0.002 | 0.990 ± 0.002 | 0.990 ± 0.001 |
| 0.2 | 1.001 ± 0.000 | 0.991 ± 0.001 | 0.991 ± 0.001 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_layer / lora | sparse_dw_fused / lora |
|---:|---:|---:|---:|
| 0.005 | 0.861 ± 0.001 | 0.864 ± 0.001 | 0.866 ± 0.000 |
| 0.01 | 0.863 ± 0.001 | 0.867 ± 0.001 | 0.868 ± 0.001 |
| 0.02 | 0.869 ± 0.001 | 0.874 ± 0.001 | 0.872 ± 0.001 |
| 0.05 | 0.882 ± 0.001 | 0.890 ± 0.001 | 0.887 ± 0.001 |
| 0.1 | 0.903 ± 0.001 | 0.913 ± 0.002 | 0.913 ± 0.001 |
| 0.2 | 0.951 ± 0.001 | 0.960 ± 0.001 | 0.959 ± 0.001 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## grouped_qwen_b1

Qwen-1.5B batch 1 (CPU-bound: fewer launches should help most), 3 repeats | exit 0 | 12.5 min | `results\night\rtx-4080-super\20261204-203527\grouped_qwen_b1`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_layer, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 3 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count. One launch per weight.
- `sparse_dw_layer`: the W pass deferred: dX at once, then one grouped Triton launch per decoder layer for all of its weights' tiles.
- `sparse_dw_model`: the whole W pass deferred to the end of backward: one grouped launch for every tile of the model (every linear's X and dY stay alive until then).
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### Qwen/Qwen2.5-1.5B

batch 1 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 106.1 ± 0.4 | 62.3 ± 0.0 | n/a | 6.91 ± 0.00 |
| lora | 190.7 ± 1.5 | 73.5 ± 0.0 | 2.7 ± 0.0 | 7.67 ± 0.00 |
| sparse_dw_fused_d0.01 | 124.3 ± 0.4 | 64.2 ± 0.0 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_layer_d0.01 | 119.1 ± 0.7 | 62.9 ± 0.0 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_model_d0.01 | 115.9 ± 0.2 | 62.8 ± 0.1 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_fused_d0.05 | 126.5 ± 0.9 | 65.4 ± 0.1 | 4.1 ± 0.0 | 7.96 ± 0.00 |
| sparse_dw_layer_d0.05 | 121.4 ± 0.1 | 64.2 ± 0.1 | 4.2 ± 0.0 | 7.97 ± 0.00 |
| sparse_dw_model_d0.05 | 120.2 ± 0.0 | 64.1 ± 0.1 | 4.2 ± 0.0 | 7.96 ± 0.00 |
| sparse_dw_fused_d0.1 | 125.9 ± 0.7 | 66.7 ± 0.0 | 6.3 ± 0.0 | 8.29 ± 0.00 |
| sparse_dw_layer_d0.1 | 124.9 ± 0.1 | 65.6 ± 0.1 | 6.3 ± 0.0 | 8.28 ± 0.00 |
| sparse_dw_model_d0.1 | 123.6 ± 0.3 | 65.1 ± 0.1 | 6.3 ± 0.0 | 8.27 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.172 ± 0.005 | 1.95 ± 0.03 | n/a |
| 0.05 | n/a | n/a | 1.192 ± 0.012 | 3.09 ± 0.11 | n/a |
| 0.1 | n/a | n/a | 1.186 ± 0.011 | 4.35 ± 0.04 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / masked | gap recovered | sparse_dw_layer / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.122 ± 0.010 | 0.55 ± 0.05 | n/a |
| 0.05 | n/a | n/a | 1.144 ± 0.004 | 1.88 ± 0.12 | n/a |
| 0.1 | n/a | n/a | 1.177 ± 0.005 | 3.29 ± 0.17 | n/a |

sparse_dw_layer / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_layer) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.093 ± 0.005 | 0.51 ± 0.10 | n/a |
| 0.05 | n/a | n/a | 1.133 ± 0.004 | 1.83 ± 0.14 | n/a |
| 0.1 | n/a | n/a | 1.165 ± 0.006 | 2.78 ± 0.09 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / sparse_dw_fused | sparse_dw_model / sparse_dw_fused | sparse_dw_model / sparse_dw_layer |
|---:|---:|---:|---:|
| 0.01 | 0.957 ± 0.008 | 0.932 ± 0.003 | 0.974 ± 0.005 |
| 0.05 | 0.960 ± 0.006 | 0.950 ± 0.006 | 0.990 ± 0.001 |
| 0.1 | 0.992 ± 0.006 | 0.982 ± 0.005 | 0.990 ± 0.001 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_layer / lora | sparse_dw_fused / lora |
|---:|---:|---:|---:|
| 0.01 | 0.608 ± 0.006 | 0.624 ± 0.008 | 0.652 ± 0.006 |
| 0.05 | 0.630 ± 0.005 | 0.637 ± 0.005 | 0.664 ± 0.009 |
| 0.1 | 0.649 ± 0.006 | 0.655 ± 0.006 | 0.660 ± 0.009 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## grouped_qwen_b2

Qwen-1.5B batch 2, 4 repeats (no sparse_dw_model: does not fit) | exit 0 | 13.6 min | `results\night\rtx-4080-super\20261204-203527\grouped_qwen_b2`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_layer) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 4 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count. One launch per weight.
- `sparse_dw_layer`: the W pass deferred: dX at once, then one grouped Triton launch per decoder layer for all of its weights' tiles.
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### Qwen/Qwen2.5-1.5B

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 201.1 ± 0.3 | 124.3 ± 0.2 | n/a | 10.96 ± 0.00 |
| lora | 250.9 ± 0.2 | 142.8 ± 0.2 | 2.7 ± 0.0 | 12.37 ± 0.00 |
| sparse_dw_fused_d0.01 | 207.0 ± 0.3 | 126.0 ± 0.2 | 1.5 ± 0.0 | 12.32 ± 0.00 |
| sparse_dw_layer_d0.01 | 206.5 ± 0.2 | 125.8 ± 0.2 | 1.5 ± 0.0 | 12.32 ± 0.00 |
| sparse_dw_fused_d0.05 | 212.1 ± 0.2 | 128.8 ± 0.2 | 4.1 ± 0.0 | 12.65 ± 0.00 |
| sparse_dw_layer_d0.05 | 212.4 ± 0.5 | 128.3 ± 0.2 | 4.2 ± 0.0 | 12.67 ± 0.00 |
| sparse_dw_fused_d0.1 | 216.9 ± 0.2 | 131.9 ± 0.2 | 6.4 ± 0.0 | 12.97 ± 0.00 |
| sparse_dw_layer_d0.1 | 217.1 ± 0.4 | 130.8 ± 0.3 | 6.4 ± 0.0 | 12.98 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.029 ± 0.003 | 1.71 ± 0.29 | n/a |
| 0.05 | n/a | n/a | 1.055 ± 0.002 | 4.52 ± 0.12 | n/a |
| 0.1 | n/a | n/a | 1.079 ± 0.002 | 7.61 ± 0.29 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / masked | gap recovered | sparse_dw_layer / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.027 ± 0.002 | 1.49 ± 0.31 | n/a |
| 0.05 | n/a | n/a | 1.056 ± 0.002 | 4.02 ± 0.12 | n/a |
| 0.1 | n/a | n/a | 1.079 ± 0.003 | 6.48 ± 0.28 | n/a |

sparse_dw_layer / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_layer) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / sparse_dw_fused |
|---:|---:|
| 0.01 | 0.997 ± 0.001 |
| 0.05 | 1.001 ± 0.002 |
| 0.1 | 1.001 ± 0.001 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_layer / lora | sparse_dw_fused / lora |
|---:|---:|---:|
| 0.01 | 0.823 ± 0.001 | 0.825 ± 0.001 |
| 0.05 | 0.847 ± 0.002 | 0.845 ± 0.001 |
| 0.1 | 0.865 ± 0.002 | 0.865 ± 0.000 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## grouped_qwen3b

Qwen-3B batch 1, 4 repeats (no sparse_dw_model: does not fit) | exit 0 | 16.7 min | `results\night\rtx-4080-super\20261204-203527\grouped_qwen3b`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_layer) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 4 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count. One launch per weight.
- `sparse_dw_layer`: the W pass deferred: dX at once, then one grouped Triton launch per decoder layer for all of its weights' tiles.
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### Qwen/Qwen2.5-3B

batch 1 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 187.9 ± 0.2 | 131.1 ± 0.0 | n/a | 11.11 ± 0.00 |
| lora | 235.6 ± 1.0 | 146.8 ± 0.0 | 3.4 ± 0.0 | 12.33 ± 0.00 |
| sparse_dw_fused_d0.01 | 194.7 ± 0.1 | 133.9 ± 0.2 | 2.7 ± 0.0 | 12.31 ± 0.00 |
| sparse_dw_layer_d0.01 | 194.4 ± 0.2 | 132.4 ± 0.2 | 2.7 ± 0.0 | 12.31 ± 0.00 |
| sparse_dw_fused_d0.05 | 201.8 ± 0.2 | 135.9 ± 0.3 | 7.1 ± 0.0 | 12.94 ± 0.00 |
| sparse_dw_layer_d0.05 | 202.4 ± 0.1 | 135.4 ± 0.3 | 7.1 ± 0.0 | 12.94 ± 0.00 |
| sparse_dw_fused_d0.1 | 212.3 ± 0.1 | 138.6 ± 0.0 | 13.4 ± 0.0 | 13.71 ± 0.00 |
| sparse_dw_layer_d0.1 | 211.9 ± 0.1 | 137.4 ± 0.2 | 13.4 ± 0.0 | 13.73 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.036 ± 0.001 | 2.75 ± 0.20 | n/a |
| 0.05 | n/a | n/a | 1.074 ± 0.001 | 4.80 ± 0.23 | n/a |
| 0.1 | n/a | n/a | 1.130 ± 0.001 | 7.51 ± 0.04 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / masked | gap recovered | sparse_dw_layer / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.035 ± 0.000 | 1.30 ± 0.20 | n/a |
| 0.05 | n/a | n/a | 1.077 ± 0.001 | 4.34 ± 0.27 | n/a |
| 0.1 | n/a | n/a | 1.128 ± 0.002 | 6.30 ± 0.24 | n/a |

sparse_dw_layer / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_layer) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / sparse_dw_fused |
|---:|---:|
| 0.01 | 0.999 ± 0.001 |
| 0.05 | 1.003 ± 0.001 |
| 0.1 | 0.998 ± 0.001 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_layer / lora | sparse_dw_fused / lora |
|---:|---:|---:|
| 0.01 | 0.825 ± 0.004 | 0.826 ± 0.004 |
| 0.05 | 0.859 ± 0.004 | 0.857 ± 0.004 |
| 0.1 | 0.900 ± 0.004 | 0.901 ± 0.004 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## grouped_llama_block64

Llama, 64x64 tiles (4x the tiles: more per-tile work to group) | exit 0 | 10.4 min | `results\night\rtx-4080-super\20261204-203527\grouped_llama_block64`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_layer, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 64 | 20 timed steps | 3 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count. One launch per weight.
- `sparse_dw_layer`: the W pass deferred: dX at once, then one grouped Triton launch per decoder layer for all of its weights' tiles.
- `sparse_dw_model`: the whole W pass deferred to the end of backward: one grouped launch for every tile of the model (every linear's X and dY stay alive until then).
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### meta-llama/Llama-3.2-1B

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 156.8 ± 0.2 | 100.7 ± 0.1 | n/a | 8.09 ± 0.00 |
| dense_linears | 240.6 ± 0.0 | 139.8 ± 0.2 | 45.4 ± 0.1 | 12.44 ± 0.00 |
| sparse_dw_fused_d0.01 | 159.9 ± 0.3 | 102.1 ± 0.2 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_layer_d0.01 | 160.0 ± 0.1 | 102.0 ± 0.1 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_model_d0.01 | 159.2 ± 0.2 | 101.8 ± 0.2 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_fused_d0.05 | 163.1 ± 0.3 | 103.7 ± 0.2 | 2.6 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_layer_d0.05 | 164.4 ± 0.2 | 104.0 ± 0.0 | 2.6 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_model_d0.05 | 163.2 ± 0.1 | 103.9 ± 0.2 | 2.6 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_fused_d0.1 | 168.4 ± 0.1 | 106.1 ± 0.1 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| sparse_dw_layer_d0.1 | 168.2 ± 0.2 | 105.2 ± 0.2 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| sparse_dw_model_d0.1 | 166.6 ± 0.2 | 104.8 ± 0.2 | 4.9 ± 0.0 | 9.36 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.020 ± 0.004 | 1.40 ± 0.26 | 0.39 ± 0.00 |
| 0.05 | n/a | n/a | 1.040 ± 0.001 | 3.03 ± 0.10 | 1.95 ± 0.01 |
| 0.1 | n/a | n/a | 1.074 ± 0.002 | 5.37 ± 0.20 | 3.91 ± 0.02 |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / masked | gap recovered | sparse_dw_layer / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.021 ± 0.002 | 1.32 ± 0.06 | 0.39 ± 0.00 |
| 0.05 | n/a | n/a | 1.048 ± 0.001 | 3.33 ± 0.11 | 1.95 ± 0.01 |
| 0.1 | n/a | n/a | 1.073 ± 0.003 | 4.52 ± 0.15 | 3.91 ± 0.02 |

sparse_dw_layer / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_layer) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.016 ± 0.002 | 1.06 ± 0.14 | 0.39 ± 0.00 |
| 0.05 | n/a | n/a | 1.041 ± 0.002 | 3.16 ± 0.16 | 1.95 ± 0.01 |
| 0.1 | n/a | n/a | 1.062 ± 0.003 | 4.08 ± 0.24 | 3.91 ± 0.02 |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / sparse_dw_fused | sparse_dw_model / sparse_dw_fused | sparse_dw_model / sparse_dw_layer |
|---:|---:|---:|---:|
| 0.01 | 1.001 ± 0.002 | 0.995 ± 0.002 | 0.995 ± 0.001 |
| 0.05 | 1.008 ± 0.001 | 1.001 ± 0.002 | 0.993 ± 0.001 |
| 0.1 | 0.999 ± 0.000 | 0.989 ± 0.001 | 0.990 ± 0.000 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

## tb2_llama_M2048_B128

tilebench Llama-3.2-1B M=2048 B=128 | exit 0 | 0.3 min | `results\night\rtx-4080-super\20261204-203527\tb2_llama_M2048_B128`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 2048 | tile 128 | dense dW 39.27 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.20 | 5.34 (4%) | 0.64 (31%) | 0.52 (39%) | 6.19 | 12.06 |
| 0.01 | 608 | 0.40 | 1.80 (22%) | 1.04 (39%) | 0.99 (41%) | 2.47 | 3.93 |
| 0.02 | 1152 | 0.76 | 4.86 (16%) | 1.97 (39%) | 1.88 (41%) | 6.82 | 12.13 |
| 0.05 | 2960 | 1.96 | 5.47 (36%) | 4.92 (40%) | 4.76 (41%) | 6.82 | 11.74 |
| 0.1 | 5920 | 3.91 | 10.38 (38%) | 9.58 (41%) | 9.50 (41%) | 13.28 | 23.11 |
| 0.2 | 11888 | 7.86 | skipped: gathered tiles do not fit | | | | |

Triton kernels (tiles read in place). fused: one launch per weight, layer: one per decoder layer, all: one for the model, +split: split-K load balancing.

| density | tiles | ideal ms | fused | fused+split | layer | layer+split | all | all+split |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.20 | 5.57 (4%) | 11.89 (2%) | 2.60 (8%) | 2.60 (8%) | 0.80 (25%) | 0.80 (25%) |
| 0.01 | 608 | 0.40 | 5.59 (7%) | 11.85 (3%) | 2.60 (15%) | 2.59 (16%) | 1.18 (34%) | 1.18 (34%) |
| 0.02 | 1152 | 0.76 | 5.59 (14%) | 9.22 (8%) | 2.60 (29%) | 2.60 (29%) | 1.76 (43%) | 1.75 (43%) |
| 0.05 | 2960 | 1.96 | 5.37 (36%) | 7.21 (27%) | 3.82 (51%) | 3.81 (51%) | 3.00 (65%) | 3.00 (65%) |
| 0.1 | 5920 | 3.91 | 6.21 (63%) | 9.04 (43%) | 5.27 (74%) | 5.27 (74%) | 4.38 (89%) | 4.38 (89%) |
| 0.2 | 11888 | 7.86 | 10.00 (79%) | 9.99 (79%) | 9.47 (83%) | 9.61 (82%) | 8.20 (96%) | 8.20 (96%) |


## tb2_llama_M2048_B64

tilebench Llama-3.2-1B M=2048 B=64 | exit 0 | 0.3 min | `results\night\rtx-4080-super\20261204-203527\tb2_llama_M2048_B64`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 2048 | tile 64 | dense dW 39.34 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 1152 | 0.19 | 5.10 (4%) | 0.97 (20%) | 0.93 (20%) | 7.34 | 12.89 |
| 0.01 | 2384 | 0.39 | 4.57 (9%) | 1.97 (20%) | 1.90 (21%) | 6.79 | 11.94 |
| 0.02 | 4736 | 0.78 | 4.73 (17%) | 3.81 (21%) | 3.74 (21%) | 7.39 | 12.28 |
| 0.05 | 11888 | 1.97 | 9.89 (20%) | 9.38 (21%) | 9.34 (21%) | 13.68 | 22.59 |
| 0.1 | 23776 | 3.94 | skipped: gathered tiles do not fit | | | | |
| 0.2 | 47504 | 7.87 | skipped: gathered tiles do not fit | | | | |

Triton kernels (tiles read in place). fused: one launch per weight, layer: one per decoder layer, all: one for the model, +split: split-K load balancing.

| density | tiles | ideal ms | fused | fused+split | layer | layer+split | all | all+split |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 1152 | 0.19 | 5.55 (3%) | 11.82 (2%) | 2.60 (7%) | 2.59 (7%) | 1.13 (17%) | 1.12 (17%) |
| 0.01 | 2384 | 0.39 | 5.45 (7%) | 9.27 (4%) | 2.57 (15%) | 2.56 (15%) | 1.74 (23%) | 1.75 (23%) |
| 0.02 | 4736 | 0.78 | 5.38 (15%) | 8.94 (9%) | 3.01 (26%) | 3.01 (26%) | 2.61 (30%) | 2.60 (30%) |
| 0.05 | 11888 | 1.97 | 5.31 (37%) | 7.27 (27%) | 4.41 (45%) | 4.41 (45%) | 3.90 (50%) | 3.90 (50%) |
| 0.1 | 23776 | 3.94 | 6.39 (62%) | 7.03 (56%) | 5.75 (68%) | 5.79 (68%) | 5.02 (79%) | 5.02 (79%) |
| 0.2 | 47504 | 7.87 | 10.24 (77%) | 10.24 (77%) | 9.70 (81%) | 9.70 (81%) | 9.03 (87%) | 9.10 (86%) |


## tb2_qwen_M1024_B128

tilebench Qwen2.5-1.5B M=1024 B=128 | exit 0 | 0.4 min | `results\night\rtx-4080-super\20261204-203527\tb2_qwen_M1024_B128`

NVIDIA GeForce RTX 4080 SUPER | Qwen/Qwen2.5-1.5B | tokens 1024 | tile 128 | dense dW 26.92 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 448 | 0.15 | 9.25 (2%) | 1.22 (12%) | 0.40 (37%) | 11.38 | 21.12 |
| 0.01 | 784 | 0.26 | 9.15 (3%) | 1.10 (24%) | 0.68 (39%) | 10.56 | 20.63 |
| 0.02 | 1652 | 0.56 | 8.83 (6%) | 1.50 (37%) | 1.40 (40%) | 12.67 | 22.21 |
| 0.05 | 3976 | 1.34 | 8.38 (16%) | 3.49 (38%) | 3.31 (40%) | 11.89 | 20.97 |
| 0.1 | 7952 | 2.68 | 7.70 (35%) | 6.71 (40%) | 6.58 (41%) | 11.47 | 20.06 |
| 0.2 | 16016 | 5.39 | 14.49 (37%) | 13.38 (40%) | 13.24 (41%) | 17.33 | 29.33 |

Triton kernels (tiles read in place). fused: one launch per weight, layer: one per decoder layer, all: one for the model, +split: split-K load balancing.

| density | tiles | ideal ms | fused | fused+split | layer | layer+split | all | all+split |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 448 | 0.15 | 3.57 (4%) | 9.77 (2%) | 4.50 (3%) | 4.54 (3%) | 1.22 (12%) | 1.22 (12%) |
| 0.01 | 784 | 0.26 | 9.76 (3%) | 9.83 (3%) | 4.53 (6%) | 4.52 (6%) | 1.22 (22%) | 1.22 (22%) |
| 0.02 | 1652 | 0.56 | 9.78 (6%) | 9.81 (6%) | 4.54 (12%) | 4.54 (12%) | 1.58 (35%) | 1.58 (35%) |
| 0.05 | 3976 | 1.34 | 9.82 (14%) | 9.77 (14%) | 4.57 (29%) | 4.53 (30%) | 2.42 (55%) | 2.41 (55%) |
| 0.1 | 7952 | 2.68 | 9.55 (28%) | 9.51 (28%) | 4.42 (61%) | 4.40 (61%) | 3.45 (78%) | 3.44 (78%) |
| 0.2 | 16016 | 5.39 | 9.45 (57%) | 9.49 (57%) | 7.32 (74%) | 7.33 (74%) | 5.93 (91%) | 5.93 (91%) |


