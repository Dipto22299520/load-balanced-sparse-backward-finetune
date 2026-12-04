# Night run

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | started 2026-12-04T13:02:31 | ran 3.0 h of a 3.0 h budget | **time budget used up**
- jobs: 88 run, 0 with a non-zero exit

| job | what | exit | minutes |
|---|---|---:|---:|
| selftest | self-test (first Triton compiles) | 0 | 0.2 |
| tb1_llama_M2048_B128 | tilebench Llama-3.2-1B M=2048 B=128 | 0 | 0.2 |
| tb1_llama_M2048_B64 | tilebench Llama-3.2-1B M=2048 B=64 | 0 | 0.2 |
| tb1_qwen_M1024_B128 | tilebench Qwen2.5-1.5B M=1024 B=128 | 0 | 0.2 |
| tb1_llama_M1024_B128 | tilebench Llama-3.2-1B M=1024 B=128 | 0 | 0.2 |
| tb1_llama_M4096_B128 | tilebench Llama-3.2-1B M=4096 B=128 | 0 | 0.3 |
| fused_llama | Llama, 6 densities 0.5-20%: fused vs cuBLAS sparse_dw vs LoRA, 5 repeats | 0 | 26.2 |
| fused_qwen_b2 | Qwen-1.5B batch 2 (GPU-bound, unlike batch 1), 4 repeats | 0 | 9.8 |
| fused_qwen_b1 | Qwen-1.5B batch 1 (CPU-bound: fewer launches with the fused kernel?), 3 repeats | 0 | 6.1 |
| fused_qwen3b | Qwen-3B batch 1, 4 repeats | 0 | 11.7 |
| fused_llama_block64 | Llama, 64x64 tiles: does reading in place rescue small tiles? | 0 | 8.2 |
| tb2_llama_M2048_B128 | tilebench Llama-3.2-1B M=2048 B=128 | 0 | 0.2 |
| tb2_llama_M2048_B64 | tilebench Llama-3.2-1B M=2048 B=64 | 0 | 0.2 |
| tb2_qwen_M1024_B128 | tilebench Qwen2.5-1.5B M=1024 B=128 | 0 | 0.3 |
| core rounds | 74 jobs | 0 failed | 119 |

## Core rounds (Llama-3.2-1B, density 0.05): drift and noise over the night

| round | start | dx_only ms | sparse_dw / masked | sparse_dw / dx_only | sparse_dw / lora | per-weight eff | pooled/all eff | sparse_dw_fused / dx_only | sparse_dw_fused / lora | fused+split eff |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14:06 | 157.2 | 0.694 | 1.092 | 0.936 | 0.364 | 0.413 | 1.049 | 0.899 | 0.477 |
| 2 | 14:09 | 156.3 | 0.693 | 1.097 | 0.934 | 0.365 | 0.414 | 1.054 | 0.897 | 0.478 |
| 3 | 14:12 | 156.2 | 0.692 | 1.097 | 0.935 | 0.364 | 0.412 | 1.053 | 0.898 | 0.416 |
| 4 | 14:15 | 156.1 | 0.692 | 1.098 | 0.935 | 0.365 | 0.412 | 1.056 | 0.899 | 0.500 |
| 5 | 14:19 | 156.7 | 0.694 | 1.095 | 0.937 | 0.365 | 0.413 | 1.050 | 0.898 | 0.479 |
| 6 | 14:22 | 156.6 | 0.691 | 1.093 | 0.932 | 0.364 | 0.413 | 1.052 | 0.897 | 0.440 |
| 7 | 14:25 | 156.4 | 0.692 | 1.096 | 0.933 | 0.364 | 0.412 | 1.055 | 0.898 | 0.477 |
| 8 | 14:28 | 156.6 | 0.691 | 1.094 | 0.935 | 0.364 | 0.413 | 1.054 | 0.901 | 0.515 |
| 9 | 14:32 | 156.3 | 0.693 | 1.099 | 0.936 | 0.365 | 0.413 | 1.046 | 0.891 | 0.420 |
| 10 | 14:35 | 156.7 | 0.693 | 1.097 | 0.936 | 0.364 | 0.412 | 1.052 | 0.897 | 0.472 |
| 11 | 14:38 | 156.8 | 0.691 | 1.093 | 0.936 | 0.365 | 0.413 | 1.049 | 0.899 | 0.478 |
| 12 | 14:41 | 156.8 | 0.692 | 1.092 | 0.933 | 0.365 | 0.414 | 1.050 | 0.898 | 0.442 |
| 13 | 14:44 | 156.5 | 0.692 | 1.096 | 0.935 | 0.364 | 0.413 | 1.053 | 0.899 | 0.478 |
| 14 | 14:47 | 156.7 | 0.691 | 1.093 | 0.934 | 0.362 | 0.413 | 1.052 | 0.899 | 0.505 |
| 15 | 14:51 | 157.0 | 0.696 | 1.096 | 0.937 | 0.364 | 0.413 | 1.050 | 0.898 | 0.516 |
| 16 | 14:54 | 156.6 | 0.693 | 1.094 | 0.932 | 0.365 | 0.413 | 1.050 | 0.893 | 0.510 |
| 17 | 14:57 | 156.7 | 0.692 | 1.093 | 0.933 | 0.365 | 0.413 | 1.050 | 0.896 | 0.512 |
| 18 | 15:00 | 156.3 | 0.693 | 1.098 | 0.934 | 0.364 | 0.412 | 1.047 | 0.891 | 0.473 |
| 19 | 15:03 | 156.6 | 0.692 | 1.094 | 0.933 | 0.365 | 0.413 | 1.055 | 0.899 | 0.521 |
| 20 | 15:06 | 156.8 | 0.694 | 1.093 | 0.934 | 0.365 | 0.412 | 1.053 | 0.900 | 0.478 |
| 21 | 15:10 | 156.2 | 0.694 | 1.099 | 0.937 | 0.365 | 0.413 | 1.072 | 0.914 | 0.478 |
| 22 | 15:13 | 156.6 | 0.692 | 1.094 | 0.935 | 0.365 | 0.413 | 1.052 | 0.899 | 0.516 |
| 23 | 15:16 | 156.3 | 0.692 | 1.095 | 0.932 | 0.364 | 0.412 | 1.055 | 0.898 | 0.523 |
| 24 | 15:19 | 156.5 | 0.691 | 1.093 | 0.933 | 0.365 | 0.414 | 1.071 | 0.914 | 0.516 |
| 25 | 15:22 | 156.3 | 0.693 | 1.098 | 0.935 | 0.361 | 0.412 | 1.048 | 0.892 | 0.515 |
| 26 | 15:26 | 156.1 | 0.693 | 1.098 | 0.935 | 0.365 | 0.413 | 1.055 | 0.898 | 0.474 |
| 27 | 15:29 | 156.7 | 0.693 | 1.095 | 0.936 | 0.364 | 0.413 | 1.051 | 0.898 | 0.478 |
| 28 | 15:32 | 156.8 | 0.693 | 1.094 | 0.936 | 0.365 | 0.413 | 1.052 | 0.900 | 0.392 |
| 29 | 15:35 | 156.7 | 0.691 | 1.093 | 0.935 | 0.365 | 0.413 | 1.059 | 0.906 | 0.537 |
| 30 | 15:38 | 156.5 | 0.694 | 1.096 | 0.934 | 0.364 | 0.413 | 1.056 | 0.899 | 0.499 |
| 31 | 15:41 | 156.1 | 0.693 | 1.098 | 0.934 | 0.365 | 0.413 | 1.056 | 0.898 | 0.442 |
| 32 | 15:45 | 156.8 | 0.693 | 1.094 | 0.934 | 0.364 | 0.412 | 1.052 | 0.898 | 0.516 |
| 33 | 15:48 | 156.6 | 0.693 | 1.095 | 0.936 | 0.364 | 0.413 | 1.052 | 0.899 | 0.418 |
| 34 | 15:51 | 156.7 | 0.692 | 1.094 | 0.936 | 0.365 | 0.413 | 1.051 | 0.899 | 0.512 |
| 35 | 15:54 | 156.4 | 0.692 | 1.095 | 0.931 | 0.364 | 0.411 | 1.055 | 0.897 | 0.473 |
| 36 | 15:57 | 156.4 | 0.693 | 1.096 | 0.935 | 0.363 | 0.412 | 1.055 | 0.900 | 0.510 |
| 37 | 16:00 | 156.4 | 0.692 | 1.096 | 0.936 | 0.364 | 0.413 | 1.056 | 0.901 | 0.476 |
| **mean ± std** | | 156.541 ± 0.255 | 0.693 ± 0.001 | 1.095 ± 0.002 | 0.935 ± 0.002 | 0.364 ± 0.001 | 0.413 ± 0.001 | 1.053 ± 0.005 | 0.899 ± 0.004 | 0.483 ± 0.035 |

eff = ideal / measured tile dW time (tilebench). Ratios are means of each round's 2 repeats.

## GPU over the night

363 samples, every 30 s

| field | min | median | max |
|---|---:|---:|---:|
| clocks.current.sm [MHz] | 210 | 2760 | 2790 |
| clocks.current.memory [MHz] | 405 | 11251 | 11251 |
| temperature.gpu | 38 | 43 | 61 |
| power.draw [W] | 10.74 | 63.57 | 300.73 |
| utilization.gpu [%] | 0 | 2 | 100 |
| memory.used [MiB] | 717 | 10216 | 15586 |

clock event reasons (bitmask, count of samples): 0x0000000000000000 x287, 0x0000000000000001 x75, 0x0000000000000004 x1

compute processes seen on the GPU (samples): ApplicationFrameHost.exe x182, Code.exe x182, CrossDeviceResume.exe x182, LockApp.exe x182, Notepad.exe x182, SearchHost.exe x182, ShellHost.exe x182, StartMenuExperienceHost.exe x182, WidgetBoard.exe x182, [Insufficient Permissions] x531, explorer.exe x182, msedge.exe x182, msedgewebview2.exe x182, python.exe x343

## selftest

self-test (first Triton compiles) | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261204-130231\selftest`

14 passed, 0 skipped, 0 failed

## tb1_llama_M2048_B128

tilebench Llama-3.2-1B M=2048 B=128 | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261204-130231\tb1_llama_M2048_B128`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 2048 | tile 128 | dense dW 39.25 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms | fused | fused+split |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.20 | 1.60 (13%) | 0.54 (37%) | 0.50 (40%) | 2.13 | 4.59 | 2.26 (9%) | 3.96 (5%) |
| 0.01 | 608 | 0.40 | 1.73 (23%) | 1.03 (39%) | 0.98 (41%) | 2.38 | 3.97 | 2.43 (17%) | 2.63 (15%) |
| 0.02 | 1152 | 0.76 | 2.49 (31%) | 1.95 (39%) | 1.86 (41%) | 3.03 | 4.84 | 2.61 (29%) | 3.82 (20%) |
| 0.05 | 2960 | 1.96 | 5.39 (36%) | 4.90 (40%) | 4.76 (41%) | 6.74 | 12.61 | 4.17 (47%) | 4.11 (48%) |
| 0.1 | 5920 | 3.91 | 10.33 (38%) | 9.59 (41%) | 9.49 (41%) | 13.17 | 22.87 | 6.44 (61%) | 6.09 (64%) |
| 0.2 | 11888 | 7.86 | n/a | n/a | n/a | n/a | n/a | 10.21 (77%) | 10.79 (73%) |

cuBLAS columns skipped at density 0.2 (gathered tiles do not fit).


## tb1_llama_M2048_B64

tilebench Llama-3.2-1B M=2048 B=64 | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261204-130231\tb1_llama_M2048_B64`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 2048 | tile 64 | dense dW 39.34 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms | fused | fused+split |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 1152 | 0.19 | 1.66 (11%) | 0.95 (20%) | 0.91 (21%) | 2.19 | 4.49 | 3.26 (6%) | 3.28 (6%) |
| 0.01 | 2384 | 0.39 | 2.74 (14%) | 1.95 (20%) | 1.88 (21%) | 3.28 | 5.10 | 3.63 (11%) | 3.40 (12%) |
| 0.02 | 4736 | 0.78 | 4.80 (16%) | 3.79 (21%) | 3.72 (21%) | 5.32 | 8.95 | 4.18 (19%) | 3.80 (21%) |
| 0.05 | 11888 | 1.97 | 9.81 (20%) | 9.36 (21%) | 9.33 (21%) | 13.56 | 22.36 | 4.67 (42%) | 4.72 (42%) |
| 0.1 | 23776 | 3.94 | n/a | n/a | n/a | n/a | n/a | 6.57 (60%) | 6.32 (62%) |
| 0.2 | 47504 | 7.87 | n/a | n/a | n/a | n/a | n/a | 10.17 (77%) | 10.36 (76%) |

cuBLAS columns skipped at density 0.1, 0.2 (gathered tiles do not fit).


## tb1_qwen_M1024_B128

tilebench Qwen2.5-1.5B M=1024 B=128 | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261204-130231\tb1_qwen_M1024_B128`

NVIDIA GeForce RTX 4080 SUPER | Qwen/Qwen2.5-1.5B | tokens 1024 | tile 128 | dense dW 26.82 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms | fused | fused+split |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 448 | 0.15 | 2.86 (5%) | 0.47 (32%) | 0.39 (39%) | 3.36 | 8.31 | 3.36 (4%) | 5.92 (3%) |
| 0.01 | 784 | 0.26 | 3.08 (9%) | 0.78 (34%) | 0.66 (40%) | 3.63 | 7.51 | 3.05 (9%) | 3.34 (8%) |
| 0.02 | 1652 | 0.55 | 2.57 (22%) | 1.44 (39%) | 1.38 (40%) | 4.02 | 7.82 | 3.24 (17%) | 3.60 (15%) |
| 0.05 | 3976 | 1.33 | 4.52 (30%) | 3.47 (38%) | 3.29 (40%) | 5.02 | 8.72 | 3.60 (37%) | 3.83 (35%) |
| 0.1 | 7952 | 2.67 | 7.55 (35%) | 6.70 (40%) | 6.59 (40%) | 8.63 | 14.83 | 4.99 (53%) | 4.98 (54%) |
| 0.2 | 16016 | 5.37 | 14.39 (37%) | 13.34 (40%) | 13.22 (41%) | 17.14 | 28.88 | 7.49 (72%) | 7.54 (71%) |


## tb1_llama_M1024_B128

tilebench Llama-3.2-1B M=1024 B=128 | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261204-130231\tb1_llama_M1024_B128`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 1024 | tile 128 | dense dW 19.70 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms | fused | fused+split |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.10 | 1.84 (5%) | 0.31 (32%) | 0.27 (38%) | 2.20 | 4.46 | 2.01 (5%) | 3.94 (3%) |
| 0.01 | 608 | 0.20 | 1.64 (12%) | 0.58 (35%) | 0.52 (39%) | 2.42 | 4.45 | 1.99 (10%) | 3.90 (5%) |
| 0.02 | 1152 | 0.38 | 1.54 (25%) | 0.99 (39%) | 0.96 (40%) | 2.24 | 4.25 | 1.85 (21%) | 2.87 (13%) |
| 0.05 | 2960 | 0.98 | 2.97 (33%) | 2.57 (38%) | 2.45 (40%) | 3.65 | 5.62 | 2.07 (48%) | 2.91 (34%) |
| 0.1 | 5920 | 1.96 | 5.38 (36%) | 4.97 (39%) | 4.90 (40%) | 6.13 | 10.36 | 3.43 (57%) | 3.68 (53%) |
| 0.2 | 11888 | 3.94 | 10.29 (38%) | 9.90 (40%) | 9.82 (40%) | 12.33 | 21.46 | 5.18 (76%) | 5.21 (76%) |


## tb1_llama_M4096_B128

tilebench Llama-3.2-1B M=4096 B=128 | exit 0 | 0.3 min | `results\night\rtx-4080-super\20261204-130231\tb1_llama_M4096_B128`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 4096 | tile 128 | dense dW 75.57 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms | fused | fused+split |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.39 | 1.99 (19%) | 1.01 (38%) | 0.97 (40%) | 2.24 | 4.55 | 4.20 (9%) | 3.46 (11%) |
| 0.01 | 608 | 0.77 | 2.94 (26%) | 2.01 (39%) | 1.92 (40%) | 3.76 | 6.27 | 4.27 (18%) | 3.87 (20%) |
| 0.02 | 1152 | 1.47 | 4.40 (33%) | 3.69 (40%) | 3.63 (40%) | 5.41 | 9.35 | 4.73 (31%) | 4.33 (34%) |
| 0.05 | 2960 | 3.77 | 10.24 (37%) | 9.50 (40%) | 9.32 (40%) | 15.09 | 25.39 | 6.77 (56%) | 7.70 (49%) |
| 0.1 | 5920 | 7.53 | n/a | n/a | n/a | n/a | n/a | 11.51 (65%) | 12.40 (61%) |
| 0.2 | 11888 | 15.13 | n/a | n/a | n/a | n/a | n/a | 19.87 (76%) | 20.63 (73%) |

cuBLAS columns skipped at density 0.1, 0.2 (gathered tiles do not fit).


## fused_llama

Llama, 6 densities 0.5-20%: fused vs cuBLAS sparse_dw vs LoRA, 5 repeats | exit 0 | 26.2 min | `results\night\rtx-4080-super\20261204-130231\fused_llama`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw, sparse_dw_fused) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 5 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count.
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### meta-llama/Llama-3.2-1B

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 156.8 ± 1.1 | 101.4 ± 0.8 | n/a | 8.09 ± 0.00 |
| dense_linears | 240.2 ± 0.3 | 139.7 ± 0.2 | 45.5 ± 0.0 | 12.44 ± 0.00 |
| lora | 183.2 ± 0.2 | 111.5 ± 0.2 | 1.7 ± 0.0 | 8.88 ± 0.00 |
| masked_d0.005 | 246.9 ± 0.3 | 139.8 ± 0.2 | 45.6 ± 0.0 | 12.44 ± 0.00 |
| sparse_dw_d0.005 | 159.8 ± 0.1 | 101.4 ± 0.2 | 1.0 ± 0.0 | 8.84 ± 0.00 |
| sparse_dw_fused_d0.005 | 160.8 ± 3.0 | 103.1 ± 1.8 | 1.0 ± 0.0 | 8.84 ± 0.00 |
| masked_d0.01 | 246.9 ± 0.3 | 140.8 ± 2.5 | 45.8 ± 0.5 | 12.44 ± 0.00 |
| sparse_dw_d0.01 | 161.9 ± 0.5 | 102.7 ± 1.0 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_fused_d0.01 | 160.0 ± 0.9 | 102.8 ± 0.3 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| masked_d0.02 | 247.4 ± 0.6 | 140.5 ± 1.6 | 45.6 ± 0.0 | 12.44 ± 0.00 |
| sparse_dw_d0.02 | 163.7 ± 0.2 | 102.2 ± 0.7 | 1.7 ± 0.0 | 8.92 ± 0.00 |
| sparse_dw_fused_d0.02 | 160.5 ± 0.2 | 103.0 ± 0.1 | 1.7 ± 0.0 | 8.92 ± 0.00 |
| masked_d0.05 | 247.1 ± 0.3 | 139.9 ± 0.2 | 45.7 ± 0.1 | 12.44 ± 0.00 |
| sparse_dw_d0.05 | 171.5 ± 0.5 | 105.3 ± 3.2 | 2.8 ± 0.2 | 9.09 ± 0.00 |
| sparse_dw_fused_d0.05 | 164.7 ± 0.3 | 104.2 ± 0.2 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| masked_d0.1 | 247.0 ± 0.3 | 141.1 ± 2.7 | 45.9 ± 0.5 | 12.44 ± 0.00 |
| sparse_dw_d0.1 | 184.7 ± 0.3 | 110.8 ± 0.4 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| sparse_dw_fused_d0.1 | 167.4 ± 0.2 | 107.2 ± 2.5 | 5.1 ± 0.4 | 9.36 ± 0.00 |
| masked_d0.2 | 246.9 ± 0.4 | 139.8 ± 0.3 | 45.6 ± 0.1 | 12.44 ± 0.00 |
| sparse_dw_d0.2 | 210.3 ± 0.3 | 120.1 ± 0.2 | 9.3 ± 0.0 | 9.92 ± 0.00 |
| sparse_dw_fused_d0.2 | 176.1 ± 0.3 | 109.7 ± 0.1 | 9.3 ± 0.0 | 9.92 ± 0.00 |

| density | sparse_dw / masked | gap recovered | sparse_dw / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 0.648 ± 0.001 | 96.6% ± 1.3 | 1.019 ± 0.007 | 0.07 ± 0.91 | 0.19 ± 0.00 |
| 0.01 | 0.656 ± 0.002 | 94.4% ± 0.7 | 1.032 ± 0.004 | 1.29 ± 0.50 | 0.38 ± 0.01 |
| 0.02 | 0.662 ± 0.002 | 92.4% ± 1.3 | 1.044 ± 0.008 | 0.82 ± 1.24 | 0.77 ± 0.02 |
| 0.05 | 0.694 ± 0.002 | 83.8% ± 0.5 | 1.093 ± 0.005 | 3.94 ± 2.39 | 1.92 ± 0.04 |
| 0.1 | 0.748 ± 0.001 | 69.1% ± 1.0 | 1.178 ± 0.009 | 9.38 ± 1.02 | 3.84 ± 0.09 |
| 0.2 | 0.852 ± 0.002 | 40.6% ± 0.6 | 1.341 ± 0.010 | 18.77 ± 0.92 | 7.68 ± 0.18 |

sparse_dw / dx_only is what is left after both changes (the tile optimizer and the tile dW, with its gathers). tile dW ms = matmul(sparse_dw) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 0.652 ± 0.012 | 95.5% ± 2.1 | 1.026 ± 0.012 | 1.73 ± 0.99 | 0.19 ± 0.00 |
| 0.01 | 0.648 ± 0.004 | 96.5% ± 0.3 | 1.020 ± 0.002 | 1.47 ± 0.61 | 0.38 ± 0.01 |
| 0.02 | 0.649 ± 0.001 | 96.0% ± 1.2 | 1.023 ± 0.007 | 1.66 ± 0.83 | 0.77 ± 0.02 |
| 0.05 | 0.667 ± 0.001 | 91.2% ± 0.9 | 1.051 ± 0.006 | 2.79 ± 0.79 | 1.92 ± 0.04 |
| 0.1 | 0.678 ± 0.001 | 88.3% ± 1.1 | 1.068 ± 0.007 | 5.86 ± 1.75 | 3.84 ± 0.09 |
| 0.2 | 0.713 ± 0.002 | 78.6% ± 1.1 | 1.123 ± 0.009 | 8.37 ± 0.78 | 7.68 ± 0.18 |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_fused / sparse_dw |
|---:|---:|
| 0.005 | 1.006 ± 0.019 |
| 0.01 | 0.988 ± 0.003 |
| 0.02 | 0.980 ± 0.002 |
| 0.05 | 0.961 ± 0.002 |
| 0.1 | 0.906 ± 0.002 |
| 0.2 | 0.837 ± 0.001 |

The fused kernel against the cuBLAS path, paired within each repeat. Below 1 is faster.

| density | sparse_dw_fused / lora | sparse_dw / lora | masked / lora |
|---:|---:|---:|---:|
| 0.005 | 0.878 ± 0.016 | 0.872 ± 0.001 | 1.347 ± 0.001 |
| 0.01 | 0.873 ± 0.005 | 0.884 ± 0.003 | 1.348 ± 0.002 |
| 0.02 | 0.876 ± 0.001 | 0.894 ± 0.002 | 1.350 ± 0.002 |
| 0.05 | 0.899 ± 0.001 | 0.936 ± 0.003 | 1.349 ± 0.002 |
| 0.1 | 0.914 ± 0.001 | 1.008 ± 0.002 | 1.348 ± 0.002 |
| 0.2 | 0.961 ± 0.002 | 1.148 ± 0.001 | 1.348 ± 0.003 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## fused_qwen_b2

Qwen-1.5B batch 2 (GPU-bound, unlike batch 1), 4 repeats | exit 0 | 9.8 min | `results\night\rtx-4080-super\20261204-130231\fused_qwen_b2`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw, sparse_dw_fused) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 4 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count.
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### Qwen/Qwen2.5-1.5B

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 199.9 ± 0.6 | 124.4 ± 0.2 | n/a | 10.96 ± 0.00 |
| lora | 250.7 ± 0.8 | 144.0 ± 2.5 | 2.7 ± 0.0 | 12.37 ± 0.00 |
| sparse_dw_d0.01 | 209.0 ± 0.5 | 125.8 ± 0.1 | 1.5 ± 0.0 | 12.32 ± 0.00 |
| sparse_dw_fused_d0.01 | 207.4 ± 0.4 | 127.8 ± 0.1 | 1.5 ± 0.0 | 12.32 ± 0.00 |
| sparse_dw_d0.05 | 223.2 ± 0.3 | 128.9 ± 0.2 | 4.2 ± 0.0 | 12.65 ± 0.00 |
| sparse_dw_fused_d0.05 | 215.4 ± 1.2 | 130.8 ± 0.3 | 4.2 ± 0.0 | 12.65 ± 0.00 |
| sparse_dw_d0.1 | 240.6 ± 0.1 | 137.3 ± 0.1 | 6.4 ± 0.0 | 12.97 ± 0.00 |
| sparse_dw_fused_d0.1 | 217.0 ± 0.5 | 132.7 ± 0.2 | 6.4 ± 0.0 | 12.97 ± 0.00 |

| density | sparse_dw / masked | gap recovered | sparse_dw / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.045 ± 0.005 | 1.46 ± 0.23 | n/a |
| 0.05 | n/a | n/a | 1.117 ± 0.004 | 4.53 ± 0.25 | n/a |
| 0.1 | n/a | n/a | 1.204 ± 0.004 | 12.95 ± 0.13 | n/a |

sparse_dw / dx_only is what is left after both changes (the tile optimizer and the tile dW, with its gathers). tile dW ms = matmul(sparse_dw) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.038 ± 0.005 | 3.44 ± 0.25 | n/a |
| 0.05 | n/a | n/a | 1.078 ± 0.005 | 6.43 ± 0.35 | n/a |
| 0.1 | n/a | n/a | 1.085 ± 0.002 | 8.33 ± 0.08 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_fused / sparse_dw |
|---:|---:|
| 0.01 | 0.993 ± 0.003 |
| 0.05 | 0.965 ± 0.006 |
| 0.1 | 0.902 ± 0.002 |

The fused kernel against the cuBLAS path, paired within each repeat. Below 1 is faster.

| density | sparse_dw_fused / lora | sparse_dw / lora |
|---:|---:|---:|
| 0.01 | 0.827 ± 0.004 | 0.834 ± 0.003 |
| 0.05 | 0.859 ± 0.003 | 0.890 ± 0.004 |
| 0.1 | 0.866 ± 0.003 | 0.960 ± 0.003 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## fused_qwen_b1

Qwen-1.5B batch 1 (CPU-bound: fewer launches with the fused kernel?), 3 repeats | exit 0 | 6.1 min | `results\night\rtx-4080-super\20261204-130231\fused_qwen_b1`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw, sparse_dw_fused) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 3 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count.
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### Qwen/Qwen2.5-1.5B

batch 1 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 102.5 ± 0.2 | 62.3 ± 0.0 | n/a | 6.91 ± 0.00 |
| lora | 126.7 ± 0.7 | 73.6 ± 0.1 | 2.7 ± 0.0 | 7.67 ± 0.00 |
| sparse_dw_d0.01 | 109.2 ± 0.2 | 63.3 ± 0.0 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_fused_d0.01 | 107.7 ± 0.4 | 64.4 ± 0.0 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_d0.05 | 117.9 ± 0.1 | 65.0 ± 0.2 | 4.2 ± 0.0 | 7.96 ± 0.00 |
| sparse_dw_fused_d0.05 | 112.4 ± 0.9 | 65.5 ± 0.1 | 4.1 ± 0.0 | 7.96 ± 0.00 |
| sparse_dw_d0.1 | 126.9 ± 0.1 | 66.6 ± 0.0 | 6.3 ± 0.0 | 8.29 ± 0.00 |
| sparse_dw_fused_d0.1 | 115.2 ± 0.0 | 66.7 ± 0.1 | 6.3 ± 0.0 | 8.29 ± 0.00 |

| density | sparse_dw / masked | gap recovered | sparse_dw / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.065 ± 0.001 | 1.05 ± 0.01 | n/a |
| 0.05 | n/a | n/a | 1.150 ± 0.001 | 2.72 ± 0.14 | n/a |
| 0.1 | n/a | n/a | 1.238 ± 0.002 | 4.36 ± 0.08 | n/a |

sparse_dw / dx_only is what is left after both changes (the tile optimizer and the tile dW, with its gathers). tile dW ms = matmul(sparse_dw) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.051 ± 0.004 | 2.07 ± 0.04 | n/a |
| 0.05 | n/a | n/a | 1.097 ± 0.006 | 3.26 ± 0.11 | n/a |
| 0.1 | n/a | n/a | 1.123 ± 0.002 | 4.41 ± 0.06 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_fused / sparse_dw |
|---:|---:|
| 0.01 | 0.986 ± 0.003 |
| 0.05 | 0.953 ± 0.006 |
| 0.1 | 0.907 ± 0.000 |

The fused kernel against the cuBLAS path, paired within each repeat. Below 1 is faster.

| density | sparse_dw_fused / lora | sparse_dw / lora |
|---:|---:|---:|
| 0.01 | 0.850 ± 0.007 | 0.862 ± 0.005 |
| 0.05 | 0.887 ± 0.003 | 0.930 ± 0.005 |
| 0.1 | 0.909 ± 0.005 | 1.001 ± 0.006 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## fused_qwen3b

Qwen-3B batch 1, 4 repeats | exit 0 | 11.7 min | `results\night\rtx-4080-super\20261204-130231\fused_qwen3b`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw, sparse_dw_fused) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 4 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count.
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### Qwen/Qwen2.5-3B

batch 1 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 189.8 ± 4.8 | 132.3 ± 1.6 | n/a | 11.11 ± 0.00 |
| lora | 222.8 ± 0.2 | 147.2 ± 0.2 | 3.4 ± 0.0 | 12.33 ± 0.00 |
| sparse_dw_d0.01 | 199.3 ± 0.5 | 132.9 ± 0.2 | 2.7 ± 0.0 | 12.31 ± 0.00 |
| sparse_dw_fused_d0.01 | 195.1 ± 1.3 | 134.1 ± 0.2 | 2.7 ± 0.0 | 12.31 ± 0.00 |
| sparse_dw_d0.05 | 215.0 ± 0.2 | 138.8 ± 5.6 | 7.1 ± 0.0 | 12.94 ± 0.00 |
| sparse_dw_fused_d0.05 | 202.5 ± 0.7 | 136.5 ± 0.3 | 7.1 ± 0.0 | 12.94 ± 0.00 |
| sparse_dw_d0.1 | 236.7 ± 0.4 | 142.6 ± 0.2 | 13.4 ± 0.0 | 13.70 ± 0.00 |
| sparse_dw_fused_d0.1 | 213.1 ± 1.0 | 139.4 ± 1.2 | 13.4 ± 0.0 | 13.71 ± 0.00 |

| density | sparse_dw / masked | gap recovered | sparse_dw / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.050 ± 0.024 | 0.65 ± 1.65 | n/a |
| 0.05 | n/a | n/a | 1.133 ± 0.028 | 6.50 ± 6.45 | n/a |
| 0.1 | n/a | n/a | 1.248 ± 0.029 | 10.36 ± 1.65 | n/a |

sparse_dw / dx_only is what is left after both changes (the tile optimizer and the tile dW, with its gathers). tile dW ms = matmul(sparse_dw) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.028 ± 0.022 | 1.82 ± 1.51 | n/a |
| 0.05 | n/a | n/a | 1.067 ± 0.023 | 4.19 ± 1.32 | n/a |
| 0.1 | n/a | n/a | 1.123 ± 0.023 | 7.18 ± 0.50 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_fused / sparse_dw |
|---:|---:|
| 0.01 | 0.979 ± 0.005 |
| 0.05 | 0.942 ± 0.004 |
| 0.1 | 0.900 ± 0.003 |

The fused kernel against the cuBLAS path, paired within each repeat. Below 1 is faster.

| density | sparse_dw_fused / lora | sparse_dw / lora |
|---:|---:|---:|
| 0.01 | 0.876 ± 0.006 | 0.894 ± 0.003 |
| 0.05 | 0.909 ± 0.004 | 0.965 ± 0.001 |
| 0.1 | 0.957 ± 0.005 | 1.062 ± 0.002 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## fused_llama_block64

Llama, 64x64 tiles: does reading in place rescue small tiles? | exit 0 | 8.2 min | `results\night\rtx-4080-super\20261204-130231\fused_llama_block64`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw, sparse_dw_fused) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 64 | 20 timed steps | 3 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count.
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### meta-llama/Llama-3.2-1B

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 156.6 ± 0.6 | 101.2 ± 0.2 | n/a | 8.09 ± 0.00 |
| dense_linears | 240.8 ± 0.1 | 140.3 ± 0.2 | 45.5 ± 0.1 | 12.44 ± 0.00 |
| masked_d0.01 | 247.5 ± 0.2 | 140.2 ± 0.5 | 45.6 ± 0.1 | 12.44 ± 0.00 |
| sparse_dw_d0.01 | 163.5 ± 0.3 | 102.4 ± 0.4 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_fused_d0.01 | 160.1 ± 0.1 | 103.3 ± 0.2 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| masked_d0.05 | 247.7 ± 0.3 | 140.3 ± 0.5 | 45.8 ± 0.3 | 12.44 ± 0.00 |
| sparse_dw_d0.05 | 182.4 ± 0.2 | 109.7 ± 0.3 | 2.6 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_fused_d0.05 | 164.6 ± 1.1 | 105.2 ± 0.5 | 2.6 ± 0.0 | 9.09 ± 0.00 |
| masked_d0.1 | 247.4 ± 0.1 | 140.0 ± 0.4 | 45.6 ± 0.0 | 12.44 ± 0.00 |
| sparse_dw_d0.1 | 205.3 ± 0.4 | 119.8 ± 0.4 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| sparse_dw_fused_d0.1 | 168.3 ± 0.0 | 106.6 ± 0.4 | 4.9 ± 0.0 | 9.36 ± 0.00 |

| density | sparse_dw / masked | gap recovered | sparse_dw / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.660 ± 0.001 | 92.5% ± 0.4 | 1.044 ± 0.003 | 1.18 ± 0.38 | 0.39 ± 0.00 |
| 0.05 | 0.736 ± 0.002 | 71.7% ± 0.6 | 1.165 ± 0.005 | 8.49 ± 0.07 | 1.95 ± 0.01 |
| 0.1 | 0.830 ± 0.002 | 46.4% ± 0.6 | 1.311 ± 0.006 | 18.60 ± 0.44 | 3.91 ± 0.02 |

sparse_dw / dx_only is what is left after both changes (the tile optimizer and the tile dW, with its gathers). tile dW ms = matmul(sparse_dw) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.647 ± 0.001 | 96.2% ± 0.6 | 1.022 ± 0.004 | 2.05 ± 0.38 | 0.39 ± 0.00 |
| 0.05 | 0.665 ± 0.004 | 91.2% ± 1.5 | 1.051 ± 0.009 | 3.97 ± 0.71 | 1.95 ± 0.01 |
| 0.1 | 0.680 ± 0.000 | 87.2% ± 0.6 | 1.075 ± 0.004 | 5.42 ± 0.17 | 3.91 ± 0.02 |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_fused / sparse_dw |
|---:|---:|
| 0.01 | 0.979 ± 0.002 |
| 0.05 | 0.903 ± 0.007 |
| 0.1 | 0.820 ± 0.002 |

The fused kernel against the cuBLAS path, paired within each repeat. Below 1 is faster.

## tb2_llama_M2048_B128

tilebench Llama-3.2-1B M=2048 B=128 | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261204-130231\tb2_llama_M2048_B128`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 2048 | tile 128 | dense dW 39.32 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms | fused | fused+split |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.20 | 1.68 (12%) | 0.54 (37%) | 0.50 (40%) | 1.98 | 4.14 | 2.26 (9%) | 2.97 (7%) |
| 0.01 | 608 | 0.40 | 1.74 (23%) | 1.03 (39%) | 0.98 (41%) | 2.37 | 3.91 | 2.33 (17%) | 3.18 (13%) |
| 0.02 | 1152 | 0.76 | 3.49 (22%) | 1.95 (39%) | 1.85 (41%) | 3.01 | 4.73 | 2.61 (29%) | 3.34 (23%) |
| 0.05 | 2960 | 1.96 | 5.41 (36%) | 4.91 (40%) | 4.75 (41%) | 6.71 | 11.51 | 3.80 (52%) | 3.79 (52%) |
| 0.1 | 5920 | 3.92 | 10.32 (38%) | 9.55 (41%) | 9.48 (41%) | 13.23 | 22.91 | 6.43 (61%) | 6.12 (64%) |
| 0.2 | 11888 | 7.87 | n/a | n/a | n/a | n/a | n/a | 9.95 (79%) | 9.96 (79%) |

cuBLAS columns skipped at density 0.2 (gathered tiles do not fit).


## tb2_llama_M2048_B64

tilebench Llama-3.2-1B M=2048 B=64 | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261204-130231\tb2_llama_M2048_B64`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 2048 | tile 64 | dense dW 39.34 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms | fused | fused+split |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 1152 | 0.19 | 1.67 (11%) | 0.95 (20%) | 0.91 (21%) | 2.20 | 4.10 | 3.01 (6%) | 2.69 (7%) |
| 0.01 | 2384 | 0.39 | 2.74 (14%) | 1.95 (20%) | 1.88 (21%) | 3.30 | 5.09 | 3.64 (11%) | 4.03 (10%) |
| 0.02 | 4736 | 0.78 | 4.72 (17%) | 3.78 (21%) | 3.73 (21%) | 5.35 | 8.97 | 3.67 (21%) | 3.34 (23%) |
| 0.05 | 11888 | 1.97 | 9.81 (20%) | 10.54 (19%) | 9.34 (21%) | 13.63 | 22.53 | 4.85 (41%) | 4.66 (42%) |
| 0.1 | 23776 | 3.94 | n/a | n/a | n/a | n/a | n/a | 6.76 (58%) | 6.55 (60%) |
| 0.2 | 47504 | 7.87 | n/a | n/a | n/a | n/a | n/a | 10.42 (75%) | 10.17 (77%) |

cuBLAS columns skipped at density 0.1, 0.2 (gathered tiles do not fit).


## tb2_qwen_M1024_B128

tilebench Qwen2.5-1.5B M=1024 B=128 | exit 0 | 0.3 min | `results\night\rtx-4080-super\20261204-130231\tb2_qwen_M1024_B128`

NVIDIA GeForce RTX 4080 SUPER | Qwen/Qwen2.5-1.5B | tokens 1024 | tile 128 | dense dW 26.87 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms | fused | fused+split |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 448 | 0.15 | 2.85 (5%) | 0.47 (32%) | 0.39 (39%) | 3.32 | 7.50 | 3.03 (5%) | 3.58 (4%) |
| 0.01 | 784 | 0.26 | 2.90 (9%) | 0.78 (34%) | 0.66 (40%) | 3.39 | 6.84 | 3.01 (9%) | 3.01 (9%) |
| 0.02 | 1652 | 0.56 | 2.47 (22%) | 1.44 (39%) | 1.38 (40%) | 3.96 | 7.84 | 3.72 (15%) | 3.12 (18%) |
| 0.05 | 3976 | 1.34 | 4.52 (30%) | 3.48 (38%) | 3.29 (41%) | 5.02 | 8.23 | 4.01 (33%) | 3.61 (37%) |
| 0.1 | 7952 | 2.67 | 7.51 (36%) | 6.68 (40%) | 6.57 (41%) | 8.98 | 14.82 | 4.99 (54%) | 5.04 (53%) |
| 0.2 | 16016 | 5.38 | 14.41 (37%) | 13.34 (40%) | 13.22 (41%) | 17.15 | 28.99 | 7.78 (69%) | 8.48 (63%) |


