# Night run

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | started 2026-12-04T03:24:30 | ran 7.0 h of a 7.0 h budget | **time budget used up**
- jobs: 111 run, 1 with a non-zero exit

| job | what | exit | minutes |
|---|---|---:|---:|
| selftest | self-test (12 checks) | 0 | 0.3 |
| tb1_llama_M2048_B128 | tilebench Llama-3.2-1B M=2048 B=128 | 0 | 0.2 |
| tb1_llama_M2048_B64 | tilebench Llama-3.2-1B M=2048 B=64 | 0 | 0.2 |
| tb1_llama_M1024_B128 | tilebench Llama-3.2-1B M=1024 B=128 | 0 | 0.2 |
| tb1_llama_M4096_B128 | tilebench Llama-3.2-1B M=4096 B=128 | 0 | 0.2 |
| tb1_qwen_M1024_B128 | tilebench Qwen2.5-1.5B M=1024 B=128 | 0 | 0.2 |
| tb1_qwen_M1024_B64 | tilebench Qwen2.5-1.5B M=1024 B=64 | 0 | 0.2 |
| llama_wide | Llama, 6 densities 0.5-20%, with full FT and LoRA, 10 repeats | 0 | 73.2 |
| qwen_clean | Qwen-1.5B batch 1, clean rerun with LoRA, 10 repeats | 0 | 49.2 |
| phase0_llama | Phase 0 Llama, 6 more repeats (check 3 was 49.1%) + ckpt and block64 variants | 0 | 23.2 |
| phase0_qwen | Phase 0 Qwen-1.5B, rerun with the spill margin off | 0 | 16.8 |
| llama_block64 | Llama, 64x64 tiles | 0 | 22.2 |
| llama_b4_seq512 | Llama, batch 4 x seq 512 (same tokens, shorter sequences) | 0 | 12.1 |
| llama_b1_seq2048 | Llama, batch 1 x seq 2048 (same tokens, longer sequences) | 0 | 12.2 |
| qwen3b | Qwen-3B (6 GB download): does sparse_dw fit where the dense dW does not? | 1 | 18.1 |
| tb2_llama_M2048_B128 | tilebench Llama-3.2-1B M=2048 B=128 | 0 | 0.2 |
| tb2_llama_M2048_B64 | tilebench Llama-3.2-1B M=2048 B=64 | 0 | 0.2 |
| tb2_llama_M1024_B128 | tilebench Llama-3.2-1B M=1024 B=128 | 0 | 0.2 |
| tb2_llama_M4096_B128 | tilebench Llama-3.2-1B M=4096 B=128 | 0 | 0.2 |
| tb2_qwen_M1024_B128 | tilebench Qwen2.5-1.5B M=1024 B=128 | 0 | 0.3 |
| tb2_qwen_M1024_B64 | tilebench Qwen2.5-1.5B M=1024 B=64 | 0 | 0.3 |
| core rounds | 90 jobs | 0 failed | 193 |

## Core rounds (Llama-3.2-1B, density 0.05): drift and noise over the night

| round | start | dx_only ms | sparse_dw / masked | sparse_dw / dx_only | sparse_dw / lora | per-weight eff | pooled/all eff |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 07:14 | 157.2 | 0.693 | 1.094 | 0.932 | 0.360 | 0.413 |
| 2 | 07:18 | 157.3 | 0.693 | 1.093 | 0.933 | 0.359 | 0.412 |
| 3 | 07:22 | 157.0 | 0.694 | 1.096 | 0.933 | 0.360 | 0.412 |
| 4 | 07:26 | 156.9 | 0.694 | 1.097 | 0.933 | 0.359 | 0.412 |
| 5 | 07:31 | 157.1 | 0.693 | 1.094 | 0.933 | 0.359 | 0.412 |
| 6 | 07:35 | 157.3 | 0.693 | 1.093 | 0.932 | 0.359 | 0.412 |
| 7 | 07:39 | 157.4 | 0.694 | 1.095 | 0.934 | 0.358 | 0.412 |
| 8 | 07:43 | 157.1 | 0.694 | 1.095 | 0.932 | 0.359 | 0.412 |
| 9 | 07:47 | 157.3 | 0.695 | 1.095 | 0.934 | 0.360 | 0.413 |
| 10 | 07:52 | 157.2 | 0.695 | 1.096 | 0.933 | 0.359 | 0.413 |
| 11 | 07:56 | 157.0 | 0.694 | 1.096 | 0.933 | 0.359 | 0.412 |
| 12 | 08:00 | 157.2 | 0.694 | 1.095 | 0.935 | 0.359 | 0.412 |
| 13 | 08:04 | 157.0 | 0.692 | 1.093 | 0.930 | 0.359 | 0.412 |
| 14 | 08:09 | 157.2 | 0.694 | 1.094 | 0.933 | 0.360 | 0.412 |
| 15 | 08:13 | 157.1 | 0.694 | 1.096 | 0.934 | 0.359 | 0.412 |
| 16 | 08:17 | 157.1 | 0.695 | 1.095 | 0.933 | 0.359 | 0.412 |
| 17 | 08:21 | 157.1 | 0.694 | 1.095 | 0.933 | 0.358 | 0.412 |
| 18 | 08:26 | 157.1 | 0.695 | 1.095 | 0.934 | 0.358 | 0.411 |
| 19 | 08:30 | 156.6 | 0.694 | 1.096 | 0.932 | 0.359 | 0.412 |
| 20 | 08:34 | 156.8 | 0.693 | 1.096 | 0.934 | 0.365 | 0.411 |
| 21 | 08:38 | 156.8 | 0.694 | 1.095 | 0.931 | 0.358 | 0.411 |
| 22 | 08:42 | 156.7 | 0.692 | 1.094 | 0.932 | 0.359 | 0.411 |
| 23 | 08:47 | 156.8 | 0.693 | 1.094 | 0.931 | 0.359 | 0.411 |
| 24 | 08:51 | 157.2 | 0.694 | 1.092 | 0.932 | 0.358 | 0.411 |
| 25 | 08:55 | 157.0 | 0.694 | 1.093 | 0.933 | 0.358 | 0.412 |
| 26 | 08:59 | 156.9 | 0.694 | 1.094 | 0.933 | 0.358 | 0.410 |
| 27 | 09:04 | 156.8 | 0.694 | 1.094 | 0.934 | 0.358 | 0.411 |
| 28 | 09:08 | 156.8 | 0.694 | 1.095 | 0.933 | 0.359 | 0.411 |
| 29 | 09:12 | 156.6 | 0.694 | 1.096 | 0.933 | 0.358 | 0.410 |
| 30 | 09:16 | 156.5 | 0.694 | 1.096 | 0.933 | 0.357 | 0.411 |
| 31 | 09:21 | 156.8 | 0.694 | 1.095 | 0.933 | 0.364 | 0.412 |
| 32 | 09:25 | 156.9 | 0.694 | 1.093 | 0.933 | 0.358 | 0.410 |
| 33 | 09:29 | 156.7 | 0.695 | 1.096 | 0.933 | 0.359 | 0.412 |
| 34 | 09:33 | 156.8 | 0.695 | 1.095 | 0.934 | 0.358 | 0.411 |
| 35 | 09:37 | 156.7 | 0.695 | 1.097 | 0.935 | 0.358 | 0.412 |
| 36 | 09:42 | 156.6 | 0.695 | 1.096 | 0.935 | 0.357 | 0.410 |
| 37 | 09:46 | 156.9 | 0.694 | 1.094 | 0.934 | 0.358 | 0.411 |
| 38 | 09:50 | 156.6 | 0.694 | 1.096 | 0.933 | 0.357 | 0.410 |
| 39 | 09:54 | 156.7 | 0.694 | 1.094 | 0.933 | 0.358 | 0.410 |
| 40 | 09:59 | 156.9 | 0.694 | 1.093 | 0.933 | 0.358 | 0.410 |
| 41 | 10:03 | 157.1 | 0.695 | 1.093 | 0.934 | 0.358 | 0.410 |
| 42 | 10:07 | 156.9 | 0.695 | 1.095 | 0.934 | 0.358 | 0.411 |
| 43 | 10:11 | 156.6 | 0.695 | 1.096 | 0.934 | 0.359 | 0.412 |
| 44 | 10:16 | 156.7 | 0.694 | 1.096 | 0.934 | 0.358 | 0.411 |
| 45 | 10:20 | 156.7 | 0.693 | 1.094 | 0.933 | 0.364 | 0.411 |
| **mean ± std** | | 156.935 ± 0.237 | 0.694 ± 0.001 | 1.095 ± 0.001 | 0.933 ± 0.001 | 0.359 ± 0.002 | 0.411 ± 0.001 |

eff = ideal / measured tile dW time (tilebench). Ratios are means of each round's 2 repeats.

## GPU over the night

841 samples, every 30 s

| field | min | median | max |
|---|---:|---:|---:|
| clocks.current.sm [MHz] | 210 | 2595 | 2790 |
| clocks.current.memory [MHz] | 405 | 11251 | 11501 |
| temperature.gpu | 38 | 46 | 65 |
| power.draw [W] | 8.87 | 49.72 | 307.2 |
| utilization.gpu [%] | 0 | 0 | 100 |
| memory.used [MiB] | 143 | 9707 | 16021 |

clock event reasons (bitmask, count of samples): 0x0000000000000000 x538, 0x0000000000000001 x302, 0x0000000000000004 x1

compute processes seen on the GPU (samples): ApplicationFrameHost.exe x7, CalculatorApp.exe x7, Code.exe x421, CrossDeviceResume.exe x421, LockApp.exe x421, Notepad.exe x421, SearchHost.exe x421, ShellHost.exe x421, StartMenuExperienceHost.exe x421, WidgetBoard.exe x421, [Insufficient Permissions] x6068, explorer.exe x421, msedge.exe x421, msedgewebview2.exe x421, python.exe x397

## selftest

self-test (12 checks) | exit 0 | 0.3 min | `results\night\rtx-4080-super\20261204-032429\selftest`

12 passed, 0 skipped, 0 failed

## tb1_llama_M2048_B128

tilebench Llama-3.2-1B M=2048 B=128 | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261204-032429\tb1_llama_M2048_B128`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 2048 | tile 128 | dense dW 39.36 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.20 | 1.65 (12%) | 0.54 (37%) | 0.50 (40%) | 2.04 | 4.22 |
| 0.01 | 608 | 0.40 | 1.75 (23%) | 1.03 (39%) | 0.99 (41%) | 2.39 | 3.94 |
| 0.02 | 1152 | 0.76 | 2.49 (31%) | 1.95 (39%) | 1.87 (41%) | 3.03 | 4.89 |
| 0.05 | 2960 | 1.96 | 5.46 (36%) | 4.93 (40%) | 4.77 (41%) | 6.75 | 11.78 |
| 0.1 | 5920 | 3.92 | 10.36 (38%) | 9.57 (41%) | 9.50 (41%) | 13.09 | 23.14 |
| 0.2 | 11888 | skipped: needs 12.0 GiB for the gathered tiles, 11.7 GiB free | | | | | |


## tb1_llama_M2048_B64

tilebench Llama-3.2-1B M=2048 B=64 | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261204-032429\tb1_llama_M2048_B64`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 2048 | tile 64 | dense dW 39.44 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 1152 | 0.19 | 1.67 (11%) | 0.95 (20%) | 0.91 (21%) | 2.20 | 4.02 |
| 0.01 | 2384 | 0.40 | 2.74 (14%) | 1.95 (20%) | 1.89 (21%) | 3.30 | 5.13 |
| 0.02 | 4736 | 0.79 | 4.71 (17%) | 3.79 (21%) | 3.71 (21%) | 5.37 | 9.06 |
| 0.05 | 11888 | 1.97 | 10.07 (20%) | 10.48 (19%) | 9.36 (21%) | 14.65 | 22.39 |
| 0.1 | 23776 | skipped: needs 11.8 GiB for the gathered tiles, 11.7 GiB free | | | | | |
| 0.2 | 47504 | skipped: needs 23.6 GiB for the gathered tiles, 11.7 GiB free | | | | | |


## tb1_llama_M1024_B128

tilebench Llama-3.2-1B M=1024 B=128 | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261204-032429\tb1_llama_M1024_B128`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 1024 | tile 128 | dense dW 20.63 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.11 | 1.68 (6%) | 0.31 (34%) | 0.27 (39%) | 2.08 | 4.13 |
| 0.01 | 608 | 0.21 | 1.60 (13%) | 0.58 (36%) | 0.53 (40%) | 2.38 | 4.46 |
| 0.02 | 1152 | 0.40 | 1.55 (26%) | 0.99 (40%) | 0.97 (41%) | 2.41 | 4.68 |
| 0.05 | 2960 | 1.03 | 2.97 (35%) | 2.60 (40%) | 2.48 (42%) | 3.69 | 5.77 |
| 0.1 | 5920 | 2.06 | 5.48 (38%) | 5.03 (41%) | 4.92 (42%) | 6.13 | 10.47 |
| 0.2 | 11888 | 4.13 | 10.31 (40%) | 10.09 (41%) | 9.84 (42%) | 12.40 | 21.65 |


## tb1_llama_M4096_B128

tilebench Llama-3.2-1B M=4096 B=128 | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261204-032429\tb1_llama_M4096_B128`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 4096 | tile 128 | dense dW 77.30 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.40 | 2.01 (20%) | 1.01 (39%) | 0.97 (41%) | 2.28 | 4.48 |
| 0.01 | 608 | 0.79 | 2.94 (27%) | 2.01 (39%) | 1.93 (41%) | 3.77 | 6.43 |
| 0.02 | 1152 | 1.50 | 4.40 (34%) | 3.71 (40%) | 3.64 (41%) | 5.43 | 9.34 |
| 0.05 | 2960 | 3.85 | 10.26 (38%) | 9.50 (41%) | 9.33 (41%) | 15.14 | 25.46 |
| 0.1 | 5920 | skipped: needs 11.7 GiB for the gathered tiles, 9.2 GiB free | | | | | |
| 0.2 | 11888 | skipped: needs 23.6 GiB for the gathered tiles, 9.2 GiB free | | | | | |


## tb1_qwen_M1024_B128

tilebench Qwen2.5-1.5B M=1024 B=128 | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261204-032429\tb1_qwen_M1024_B128`

NVIDIA GeForce RTX 4080 SUPER | Qwen/Qwen2.5-1.5B | tokens 1024 | tile 128 | dense dW 27.06 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 448 | 0.15 | 3.05 (5%) | 0.47 (32%) | 0.39 (39%) | 3.52 | 7.28 |
| 0.01 | 784 | 0.27 | 3.00 (9%) | 0.78 (34%) | 0.66 (40%) | 3.80 | 8.43 |
| 0.02 | 1652 | 0.56 | 2.72 (21%) | 1.44 (39%) | 1.38 (41%) | 4.19 | 8.02 |
| 0.05 | 3976 | 1.35 | 4.51 (30%) | 3.47 (39%) | 3.29 (41%) | 5.03 | 8.56 |
| 0.1 | 7952 | 2.69 | 7.51 (36%) | 6.70 (40%) | 6.57 (41%) | 8.64 | 14.75 |
| 0.2 | 16016 | 5.42 | 14.39 (38%) | 13.34 (41%) | 13.22 (41%) | 17.18 | 29.15 |


## tb1_qwen_M1024_B64

tilebench Qwen2.5-1.5B M=1024 B=64 | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261204-032429\tb1_qwen_M1024_B64`

NVIDIA GeForce RTX 4080 SUPER | Qwen/Qwen2.5-1.5B | tokens 1024 | tile 64 | dense dW 26.97 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 1652 | 0.14 | 2.91 (5%) | 0.76 (18%) | 0.67 (21%) | 4.35 | 8.21 |
| 0.01 | 3248 | 0.27 | 2.73 (10%) | 1.38 (20%) | 1.31 (21%) | 4.37 | 8.43 |
| 0.02 | 6412 | 0.54 | 3.53 (15%) | 2.62 (21%) | 2.57 (21%) | 4.62 | 6.86 |
| 0.05 | 16016 | 1.35 | 7.27 (19%) | 6.54 (21%) | 6.41 (21%) | 8.46 | 13.36 |
| 0.1 | 32032 | 2.70 | 13.81 (20%) | 12.88 (21%) | 12.82 (21%) | 17.60 | 28.32 |
| 0.2 | 63952 | skipped: needs 16.1 GiB for the gathered tiles, 12.3 GiB free | | | | | |


## llama_wide

Llama, 6 densities 0.5-20%, with full FT and LoRA, 10 repeats | exit 0 | 73.2 min | `results\night\rtx-4080-super\20261204-032429\llama_wide`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 10 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### meta-llama/Llama-3.2-1B

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 157.2 ± 0.1 | 101.2 ± 0.2 | n/a | 8.09 ± 0.00 |
| dense_linears | 241.3 ± 0.2 | 140.2 ± 0.1 | 45.6 ± 0.1 | 12.44 ± 0.00 |
| full | 268.8 ± 0.2 | 150.4 ± 0.2 | 57.9 ± 0.1 | 13.70 ± 0.00 |
| lora | 184.2 ± 0.3 | 111.8 ± 0.1 | 1.7 ± 0.0 | 8.88 ± 0.00 |
| masked_d0.005 | 247.9 ± 0.2 | 140.2 ± 0.3 | 45.7 ± 0.1 | 12.44 ± 0.00 |
| sparse_opt_d0.005 | 198.3 ± 0.1 | 140.2 ± 0.1 | 1.0 ± 0.0 | 8.84 ± 0.00 |
| sparse_dw_d0.005 | 160.9 ± 0.2 | 102.5 ± 2.3 | 1.0 ± 0.0 | 8.84 ± 0.00 |
| masked_d0.01 | 248.4 ± 1.6 | 140.8 ± 2.2 | 46.1 ± 1.1 | 12.44 ± 0.00 |
| sparse_opt_d0.01 | 198.5 ± 0.2 | 140.1 ± 0.2 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_d0.01 | 162.4 ± 0.2 | 102.1 ± 0.1 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| masked_d0.02 | 248.3 ± 1.0 | 140.5 ± 1.3 | 45.8 ± 0.4 | 12.44 ± 0.00 |
| sparse_opt_d0.02 | 199.1 ± 0.3 | 140.1 ± 0.1 | 1.7 ± 0.0 | 8.92 ± 0.00 |
| sparse_dw_d0.02 | 164.2 ± 0.4 | 102.1 ± 0.1 | 1.7 ± 0.0 | 8.92 ± 0.00 |
| masked_d0.05 | 247.9 ± 0.3 | 140.1 ± 0.2 | 45.7 ± 0.1 | 12.44 ± 0.00 |
| sparse_opt_d0.05 | 200.1 ± 0.2 | 140.1 ± 0.1 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_d0.05 | 172.1 ± 0.3 | 104.1 ± 0.1 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| masked_d0.1 | 248.1 ± 0.2 | 140.2 ± 0.2 | 45.8 ± 0.0 | 12.44 ± 0.00 |
| sparse_opt_d0.1 | 203.0 ± 0.3 | 140.1 ± 0.1 | 4.9 ± 0.0 | 9.37 ± 0.00 |
| sparse_dw_d0.1 | 185.9 ± 0.2 | 110.9 ± 0.1 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| masked_d0.2 | 248.0 ± 0.2 | 140.4 ± 0.9 | 45.8 ± 0.1 | 12.44 ± 0.00 |
| sparse_opt_d0.2 | 208.8 ± 0.1 | 140.1 ± 0.1 | 9.3 ± 0.0 | 9.92 ± 0.00 |
| sparse_dw_d0.2 | 211.5 ± 0.1 | 120.4 ± 0.1 | 9.3 ± 0.0 | 9.92 ± 0.00 |

| density | sparse_opt / masked | gap recovered | sparse_opt / dx_only | masked / dx_only | sparse_opt / dense_linears |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 0.800 ± 0.001 | 54.7% ± 0.1 | 1.261 ± 0.001 | 1.577 ± 0.002 | 0.822 ± 0.001 |
| 0.01 | 0.799 ± 0.005 | 54.8% ± 0.6 | 1.262 ± 0.002 | 1.580 ± 0.011 | 0.822 ± 0.001 |
| 0.02 | 0.802 ± 0.004 | 54.0% ± 0.8 | 1.266 ± 0.002 | 1.579 ± 0.007 | 0.825 ± 0.001 |
| 0.05 | 0.807 ± 0.001 | 52.7% ± 0.2 | 1.273 ± 0.001 | 1.577 ± 0.001 | 0.829 ± 0.001 |
| 0.1 | 0.818 ± 0.001 | 49.6% ± 0.2 | 1.291 ± 0.001 | 1.578 ± 0.001 | 0.841 ± 0.001 |
| 0.2 | 0.842 ± 0.001 | 43.2% ± 0.2 | 1.328 ± 0.001 | 1.578 ± 0.001 | 0.865 ± 0.001 |

gap recovered = (masked - sparse_opt) / (masked - dx_only): the share of everything a sparse backward could save that the optimizer change alone already saves. sparse_opt / dx_only is what is left for a sparse W-pass. Ratios are paired within each repeat.

| density | sparse_dw / masked | gap recovered | sparse_dw / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 0.649 ± 0.001 | 95.9% ± 0.3 | 1.024 ± 0.002 | 1.35 ± 2.03 | 0.19 ± 0.00 |
| 0.01 | 0.654 ± 0.005 | 94.3% ± 0.3 | 1.033 ± 0.001 | 0.94 ± 0.16 | 0.39 ± 0.00 |
| 0.02 | 0.661 ± 0.004 | 92.4% ± 0.4 | 1.044 ± 0.002 | 0.94 ± 0.29 | 0.78 ± 0.00 |
| 0.05 | 0.694 ± 0.001 | 83.6% ± 0.2 | 1.095 ± 0.001 | 2.95 ± 0.26 | 1.95 ± 0.01 |
| 0.1 | 0.749 ± 0.001 | 68.5% ± 0.2 | 1.182 ± 0.002 | 9.72 ± 0.25 | 3.90 ± 0.02 |
| 0.2 | 0.853 ± 0.001 | 40.2% ± 0.2 | 1.345 ± 0.001 | 19.19 ± 0.26 | 7.80 ± 0.04 |

sparse_dw / dx_only is what is left after both changes (gathers, the tile optimizer, the tile dW). tile dW ms = matmul(sparse_dw) - matmul(dx_only), the batched tile matmuls. ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency. Their difference bounds what pooling and load balancing can still save per step.

| density | sparse_dw / lora | sparse_opt / lora | masked / lora |
|---:|---:|---:|---:|
| 0.005 | 0.874 ± 0.002 | 1.077 ± 0.002 | 1.346 ± 0.002 |
| 0.01 | 0.882 ± 0.001 | 1.077 ± 0.002 | 1.349 ± 0.011 |
| 0.02 | 0.891 ± 0.001 | 1.081 ± 0.001 | 1.348 ± 0.008 |
| 0.05 | 0.934 ± 0.001 | 1.086 ± 0.001 | 1.346 ± 0.002 |
| 0.1 | 1.009 ± 0.001 | 1.102 ± 0.001 | 1.347 ± 0.002 |
| 0.2 | 1.148 ± 0.002 | 1.134 ± 0.002 | 1.347 ± 0.002 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## qwen_clean

Qwen-1.5B batch 1, clean rerun with LoRA, 10 repeats | exit 0 | 49.2 min | `results\night\rtx-4080-super\20261204-032429\qwen_clean`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 10 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### Qwen/Qwen2.5-1.5B

batch 1 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 106.9 ± 0.3 | 62.5 ± 0.0 | n/a | 6.91 ± 0.00 |
| dense_linears | 195.4 ± 0.4 | 88.9 ± 0.3 | 61.4 ± 0.5 | 12.43 ± 0.00 |
| lora | 191.4 ± 3.2 | 73.6 ± 0.1 | 2.7 ± 0.0 | 7.67 ± 0.00 |
| masked_d0.01 | 205.6 ± 0.3 | 88.9 ± 0.4 | 62.2 ± 1.0 | 12.43 ± 0.00 |
| sparse_opt_d0.01 | 138.0 ± 0.3 | 88.7 ± 0.1 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_d0.01 | 133.3 ± 1.1 | 63.4 ± 0.1 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| masked_d0.05 | 205.6 ± 0.4 | 88.7 ± 0.1 | 62.4 ± 0.5 | 12.43 ± 0.00 |
| sparse_opt_d0.05 | 142.1 ± 0.3 | 88.8 ± 0.1 | 4.2 ± 0.0 | 7.96 ± 0.00 |
| sparse_dw_d0.05 | 135.2 ± 1.1 | 65.1 ± 0.1 | 4.2 ± 0.0 | 7.96 ± 0.00 |
| masked_d0.1 | 205.5 ± 0.3 | 88.9 ± 0.4 | 61.9 ± 0.8 | 12.43 ± 0.00 |
| sparse_opt_d0.1 | 144.7 ± 0.2 | 88.8 ± 0.1 | 6.4 ± 0.0 | 8.27 ± 0.00 |
| sparse_dw_d0.1 | 137.5 ± 0.3 | 66.8 ± 0.1 | 6.4 ± 0.0 | 8.29 ± 0.00 |

| density | sparse_opt / masked | gap recovered | sparse_opt / dx_only | masked / dx_only | sparse_opt / dense_linears |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.671 ± 0.002 | 68.5% ± 0.3 | 1.291 ± 0.004 | 1.924 ± 0.007 | 0.706 ± 0.002 |
| 0.05 | 0.691 ± 0.002 | 64.3% ± 0.4 | 1.330 ± 0.005 | 1.924 ± 0.007 | 0.727 ± 0.002 |
| 0.1 | 0.704 ± 0.002 | 61.7% ± 0.3 | 1.354 ± 0.004 | 1.923 ± 0.007 | 0.740 ± 0.002 |

gap recovered = (masked - sparse_opt) / (masked - dx_only): the share of everything a sparse backward could save that the optimizer change alone already saves. sparse_opt / dx_only is what is left for a sparse W-pass. Ratios are paired within each repeat.

| density | sparse_dw / masked | gap recovered | sparse_dw / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.648 ± 0.006 | 73.3% ± 1.1 | 1.247 ± 0.010 | 0.94 ± 0.05 | 0.26 ± 0.00 |
| 0.05 | 0.658 ± 0.005 | 71.3% ± 1.1 | 1.265 ± 0.011 | 2.61 ± 0.07 | 1.32 ± 0.01 |
| 0.1 | 0.669 ± 0.002 | 68.9% ± 0.3 | 1.287 ± 0.004 | 4.36 ± 0.10 | 2.64 ± 0.03 |

sparse_dw / dx_only is what is left after both changes (gathers, the tile optimizer, the tile dW). tile dW ms = matmul(sparse_dw) - matmul(dx_only), the batched tile matmuls. ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency. Their difference bounds what pooling and load balancing can still save per step.

| density | sparse_dw / lora | sparse_opt / lora | masked / lora |
|---:|---:|---:|---:|
| 0.01 | 0.696 ± 0.015 | 0.721 ± 0.012 | 1.074 ± 0.018 |
| 0.05 | 0.706 ± 0.011 | 0.743 ± 0.012 | 1.074 ± 0.016 |
| 0.1 | 0.719 ± 0.011 | 0.756 ± 0.012 | 1.074 ± 0.017 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## phase0_llama

Phase 0 Llama, 6 more repeats (check 3 was 49.1%) + ckpt and block64 variants | exit 0 | 23.2 min | `results\night\rtx-4080-super\20261204-032429\phase0_llama`

### Overnight Phase 0 validation

- GPU: **NVIDIA GeForce RTX 4080 SUPER**
- started 2026-12-04T05:28:16, ran 0.4 h
- selftest: **skipped**
- 20 timed steps per run, wave sweep with 50 reps per point
- runs: 8 sweeps, 0 with a failed stage

#### meta-llama/Llama-3.2-1B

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

#### Variants (meta-llama/Llama-3.2-1B, compared with the mean of the main repeats)

| variant | exit | full / dx_only | masked 0.05 / full | masked 0.05 / dense_linears | full / lora | wave mean | verdict |
|---|---|---:|---:|---:|---:|---:|---|
| main (mean) | | 1.709 | 0.924 | 1.028 | 1.459 | 47.5% | |
| ckpt | 0 | 1.569 | 0.933 | 1.023 | 1.256 | 45.5% | GO |
| block64 | 0 | 1.701 | 0.924 | 1.027 | 1.460 | 23.3% | GO |

## phase0_qwen

Phase 0 Qwen-1.5B, rerun with the spill margin off | exit 0 | 16.8 min | `results\night\rtx-4080-super\20261204-032429\phase0_qwen`

### Overnight Phase 0 validation

- GPU: **NVIDIA GeForce RTX 4080 SUPER**
- started 2026-12-04T05:51:29, ran 0.3 h
- selftest: **skipped**
- 20 timed steps per run, wave sweep with 50 reps per point
- runs: 4 sweeps, 0 with a failed stage

#### Qwen/Qwen2.5-1.5B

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

## llama_block64

Llama, 64x64 tiles | exit 0 | 22.2 min | `results\night\rtx-4080-super\20261204-032429\llama_block64`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 64 | 20 timed steps | 6 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### meta-llama/Llama-3.2-1B

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 157.3 ± 0.2 | 101.0 ± 0.0 | n/a | 8.09 ± 0.00 |
| dense_linears | 241.4 ± 0.1 | 140.1 ± 0.1 | 45.6 ± 0.1 | 12.44 ± 0.00 |
| masked_d0.01 | 248.1 ± 0.2 | 140.1 ± 0.1 | 45.8 ± 0.1 | 12.44 ± 0.00 |
| sparse_opt_d0.01 | 198.3 ± 0.1 | 140.1 ± 0.1 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_d0.01 | 164.1 ± 0.1 | 102.4 ± 0.1 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| masked_d0.05 | 248.2 ± 0.2 | 140.1 ± 0.1 | 45.7 ± 0.1 | 12.44 ± 0.00 |
| sparse_opt_d0.05 | 200.4 ± 0.1 | 140.1 ± 0.1 | 2.6 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_d0.05 | 183.2 ± 0.1 | 109.9 ± 0.1 | 2.6 ± 0.0 | 9.09 ± 0.00 |
| masked_d0.1 | 248.2 ± 0.1 | 140.1 ± 0.1 | 45.8 ± 0.1 | 12.44 ± 0.00 |
| sparse_opt_d0.1 | 203.2 ± 0.1 | 140.1 ± 0.1 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| sparse_dw_d0.1 | 205.8 ± 0.0 | 119.7 ± 0.1 | 4.9 ± 0.0 | 9.36 ± 0.00 |

| density | sparse_opt / masked | gap recovered | sparse_opt / dx_only | masked / dx_only | sparse_opt / dense_linears |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.799 ± 0.000 | 54.8% ± 0.1 | 1.261 ± 0.001 | 1.578 ± 0.003 | 0.821 ± 0.001 |
| 0.05 | 0.807 ± 0.001 | 52.6% ± 0.2 | 1.274 ± 0.002 | 1.578 ± 0.002 | 0.830 ± 0.001 |
| 0.1 | 0.819 ± 0.001 | 49.5% ± 0.2 | 1.292 ± 0.002 | 1.578 ± 0.003 | 0.842 ± 0.001 |

gap recovered = (masked - sparse_opt) / (masked - dx_only): the share of everything a sparse backward could save that the optimizer change alone already saves. sparse_opt / dx_only is what is left for a sparse W-pass. Ratios are paired within each repeat.

| density | sparse_dw / masked | gap recovered | sparse_dw / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.661 ± 0.001 | 92.5% ± 0.3 | 1.043 ± 0.002 | 1.34 ± 0.12 | 0.39 ± 0.00 |
| 0.05 | 0.738 ± 0.001 | 71.5% ± 0.3 | 1.165 ± 0.002 | 8.92 ± 0.10 | 1.95 ± 0.01 |
| 0.1 | 0.829 ± 0.001 | 46.6% ± 0.1 | 1.309 ± 0.002 | 18.72 ± 0.08 | 3.91 ± 0.01 |

sparse_dw / dx_only is what is left after both changes (gathers, the tile optimizer, the tile dW). tile dW ms = matmul(sparse_dw) - matmul(dx_only), the batched tile matmuls. ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency. Their difference bounds what pooling and load balancing can still save per step.

## llama_b4_seq512

Llama, batch 4 x seq 512 (same tokens, shorter sequences) | exit 0 | 12.1 min | `results\night\rtx-4080-super\20261204-032429\llama_b4_seq512`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 512 | tile 128 | 20 timed steps | 6 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### meta-llama/Llama-3.2-1B

batch 4 x seq 512

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 154.0 ± 0.1 | 101.0 ± 0.1 | n/a | 8.09 ± 0.00 |
| dense_linears | 238.3 ± 0.1 | 140.1 ± 0.1 | 45.5 ± 0.1 | 12.44 ± 0.00 |
| lora | 181.3 ± 0.2 | 111.7 ± 0.1 | 1.7 ± 0.0 | 8.88 ± 0.00 |
| masked_d0.05 | 244.9 ± 0.2 | 140.1 ± 0.1 | 45.7 ± 0.1 | 12.44 ± 0.00 |
| sparse_opt_d0.05 | 197.5 ± 0.2 | 140.1 ± 0.1 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_d0.05 | 169.0 ± 0.2 | 104.1 ± 0.0 | 2.7 ± 0.0 | 9.09 ± 0.00 |

| density | sparse_opt / masked | gap recovered | sparse_opt / dx_only | masked / dx_only | sparse_opt / dense_linears |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.806 ± 0.001 | 52.1% ± 0.2 | 1.283 ± 0.001 | 1.591 ± 0.002 | 0.829 ± 0.001 |

gap recovered = (masked - sparse_opt) / (masked - dx_only): the share of everything a sparse backward could save that the optimizer change alone already saves. sparse_opt / dx_only is what is left for a sparse W-pass. Ratios are paired within each repeat.

| density | sparse_dw / masked | gap recovered | sparse_dw / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.690 ± 0.000 | 83.5% ± 0.1 | 1.097 ± 0.001 | 3.01 ± 0.07 | 1.95 ± 0.01 |

sparse_dw / dx_only is what is left after both changes (gathers, the tile optimizer, the tile dW). tile dW ms = matmul(sparse_dw) - matmul(dx_only), the batched tile matmuls. ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency. Their difference bounds what pooling and load balancing can still save per step.

| density | sparse_dw / lora | sparse_opt / lora | masked / lora |
|---:|---:|---:|---:|
| 0.05 | 0.932 ± 0.001 | 1.089 ± 0.001 | 1.351 ± 0.002 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## llama_b1_seq2048

Llama, batch 1 x seq 2048 (same tokens, longer sequences) | exit 0 | 12.2 min | `results\night\rtx-4080-super\20261204-032429\llama_b1_seq2048`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 2048 | tile 128 | 20 timed steps | 6 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### meta-llama/Llama-3.2-1B

batch 1 x seq 2048

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 163.1 ± 0.2 | 101.1 ± 0.1 | n/a | 8.09 ± 0.00 |
| dense_linears | 247.2 ± 0.2 | 140.1 ± 0.1 | 45.6 ± 0.1 | 12.44 ± 0.00 |
| lora | 190.2 ± 0.1 | 111.7 ± 0.1 | 1.7 ± 0.0 | 8.88 ± 0.00 |
| masked_d0.05 | 254.0 ± 0.2 | 140.1 ± 0.1 | 45.7 ± 0.1 | 12.44 ± 0.00 |
| sparse_opt_d0.05 | 206.5 ± 0.2 | 140.1 ± 0.1 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_d0.05 | 177.9 ± 0.1 | 104.0 ± 0.0 | 2.7 ± 0.0 | 9.09 ± 0.00 |

| density | sparse_opt / masked | gap recovered | sparse_opt / dx_only | masked / dx_only | sparse_opt / dense_linears |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.813 ± 0.001 | 52.3% ± 0.3 | 1.266 ± 0.002 | 1.558 ± 0.002 | 0.835 ± 0.001 |

gap recovered = (masked - sparse_opt) / (masked - dx_only): the share of everything a sparse backward could save that the optimizer change alone already saves. sparse_opt / dx_only is what is left for a sparse W-pass. Ratios are paired within each repeat.

| density | sparse_dw / masked | gap recovered | sparse_dw / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.700 ± 0.001 | 83.7% ± 0.3 | 1.091 ± 0.002 | 2.95 ± 0.10 | 1.95 ± 0.00 |

sparse_dw / dx_only is what is left after both changes (gathers, the tile optimizer, the tile dW). tile dW ms = matmul(sparse_dw) - matmul(dx_only), the batched tile matmuls. ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency. Their difference bounds what pooling and load balancing can still save per step.

| density | sparse_dw / lora | sparse_opt / lora | masked / lora |
|---:|---:|---:|---:|
| 0.05 | 0.935 ± 0.001 | 1.086 ± 0.001 | 1.336 ± 0.001 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## qwen3b

Qwen-3B (6 GB download): does sparse_dw fit where the dense dW does not? | exit 1 | 18.1 min | `results\night\rtx-4080-super\20261204-032429\qwen3b`

### Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 5 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- mean ± std across repeats; matmul ms is profiled GPU kernel time

#### Qwen/Qwen2.5-3B

batch 1 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 188.7 ± 0.1 | 131.6 ± 0.1 | n/a | 11.11 ± 0.00 |
| lora | 238.0 ± 1.3 | 147.1 ± 0.2 | 3.4 ± 0.0 | 12.33 ± 0.00 |
| sparse_opt_d0.01 | n/a | n/a | n/a | n/a |
| sparse_dw_d0.01 | 200.4 ± 0.2 | 133.3 ± 0.1 | 2.7 ± 0.0 | 12.31 ± 0.00 |
| sparse_opt_d0.05 | n/a | n/a | n/a | n/a |
| sparse_dw_d0.05 | 216.4 ± 0.1 | 136.3 ± 0.0 | 7.1 ± 0.0 | 12.94 ± 0.00 |
| sparse_opt_d0.1 | n/a | n/a | n/a | n/a |
| sparse_dw_d0.1 | 237.9 ± 0.1 | 143.1 ± 0.1 | 13.5 ± 0.0 | 13.70 ± 0.00 |

| density | sparse_opt / masked | gap recovered | sparse_opt / dx_only | masked / dx_only | sparse_opt / dense_linears |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | n/a | n/a | n/a |
| 0.05 | n/a | n/a | n/a | n/a | n/a |
| 0.1 | n/a | n/a | n/a | n/a | n/a |

gap recovered = (masked - sparse_opt) / (masked - dx_only): the share of everything a sparse backward could save that the optimizer change alone already saves. sparse_opt / dx_only is what is left for a sparse W-pass. Ratios are paired within each repeat.

| density | sparse_dw / masked | gap recovered | sparse_dw / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | n/a | n/a | n/a |
| 0.05 | n/a | n/a | n/a | n/a | n/a |
| 0.1 | n/a | n/a | n/a | n/a | n/a |

sparse_dw / dx_only is what is left after both changes (gathers, the tile optimizer, the tile dW). tile dW ms = matmul(sparse_dw) - matmul(dx_only), the batched tile matmuls. ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency. Their difference bounds what pooling and load balancing can still save per step.

| density | sparse_dw / lora | sparse_opt / lora | masked / lora |
|---:|---:|---:|---:|
| 0.01 | 0.842 ± 0.005 | n/a | n/a |
| 0.05 | 0.909 ± 0.005 | n/a | n/a |
| 0.1 | 0.999 ± 0.006 | n/a | n/a |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

#### Failed runs

- rep 1 Qwen/Qwen2.5-3B sparse_opt_d0.01 (exit 3)
- rep 1 Qwen/Qwen2.5-3B sparse_opt_d0.05 (exit 3)
- rep 1 Qwen/Qwen2.5-3B sparse_opt_d0.1 (exit 3)
- rep 2 Qwen/Qwen2.5-3B sparse_opt_d0.01 (exit 3)
- rep 2 Qwen/Qwen2.5-3B sparse_opt_d0.05 (exit 3)
- rep 2 Qwen/Qwen2.5-3B sparse_opt_d0.1 (exit 3)
- rep 3 Qwen/Qwen2.5-3B sparse_opt_d0.01 (exit 3)
- rep 3 Qwen/Qwen2.5-3B sparse_opt_d0.05 (exit 3)
- rep 3 Qwen/Qwen2.5-3B sparse_opt_d0.1 (exit 3)
- rep 4 Qwen/Qwen2.5-3B sparse_opt_d0.05 (exit 3)
- rep 4 Qwen/Qwen2.5-3B sparse_opt_d0.1 (exit 3)
- rep 4 Qwen/Qwen2.5-3B sparse_opt_d0.01 (exit 3)
- rep 5 Qwen/Qwen2.5-3B sparse_opt_d0.05 (exit 3)
- rep 5 Qwen/Qwen2.5-3B sparse_opt_d0.1 (exit 3)
- rep 5 Qwen/Qwen2.5-3B sparse_opt_d0.01 (exit 3)

## tb2_llama_M2048_B128

tilebench Llama-3.2-1B M=2048 B=128 | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261204-032429\tb2_llama_M2048_B128`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 2048 | tile 128 | dense dW 39.35 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.20 | 1.68 (12%) | 0.56 (36%) | 0.52 (39%) | 5.87 | 11.90 |
| 0.01 | 608 | 0.40 | 4.85 (8%) | 1.05 (38%) | 1.00 (40%) | 5.94 | 11.25 |
| 0.02 | 1152 | 0.76 | 3.48 (22%) | 1.97 (39%) | 1.88 (41%) | 6.66 | 12.22 |
| 0.05 | 2960 | 1.96 | 5.47 (36%) | 4.93 (40%) | 4.76 (41%) | 6.81 | 11.83 |
| 0.1 | 5920 | 3.92 | 10.40 (38%) | 9.59 (41%) | 9.50 (41%) | 13.15 | 23.13 |
| 0.2 | 11888 | skipped: needs 12.0 GiB for the gathered tiles, 11.7 GiB free | | | | | |


## tb2_llama_M2048_B64

tilebench Llama-3.2-1B M=2048 B=64 | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261204-032429\tb2_llama_M2048_B64`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 2048 | tile 64 | dense dW 39.40 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 1152 | 0.19 | 4.87 (4%) | 0.97 (20%) | 0.94 (20%) | 6.71 | 12.31 |
| 0.01 | 2384 | 0.40 | 4.53 (9%) | 1.97 (20%) | 1.90 (21%) | 6.61 | 11.63 |
| 0.02 | 4736 | 0.79 | 4.81 (16%) | 3.81 (21%) | 3.74 (21%) | 7.24 | 12.14 |
| 0.05 | 11888 | 1.97 | 9.90 (20%) | 9.38 (21%) | 9.36 (21%) | 13.74 | 22.71 |
| 0.1 | 23776 | skipped: needs 11.8 GiB for the gathered tiles, 11.7 GiB free | | | | | |
| 0.2 | 47504 | skipped: needs 23.6 GiB for the gathered tiles, 11.7 GiB free | | | | | |


## tb2_llama_M1024_B128

tilebench Llama-3.2-1B M=1024 B=128 | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261204-032429\tb2_llama_M1024_B128`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 1024 | tile 128 | dense dW 19.74 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.10 | 2.76 (4%) | 0.62 (16%) | 0.28 (35%) | 6.20 | 11.99 |
| 0.01 | 608 | 0.20 | 1.67 (12%) | 0.63 (32%) | 0.54 (38%) | 6.11 | 11.54 |
| 0.02 | 1152 | 0.38 | 1.50 (26%) | 1.01 (38%) | 0.98 (39%) | 7.23 | 12.50 |
| 0.05 | 2960 | 0.98 | 4.45 (22%) | 2.60 (38%) | 2.47 (40%) | 6.79 | 11.56 |
| 0.1 | 5920 | 1.97 | 5.50 (36%) | 5.00 (39%) | 4.91 (40%) | 7.15 | 12.01 |
| 0.2 | 11888 | 3.95 | 10.35 (38%) | 9.93 (40%) | 9.83 (40%) | 12.45 | 21.66 |


## tb2_llama_M4096_B128

tilebench Llama-3.2-1B M=4096 B=128 | exit 0 | 0.2 min | `results\night\rtx-4080-super\20261204-032429\tb2_llama_M4096_B128`

NVIDIA GeForce RTX 4080 SUPER | meta-llama/Llama-3.2-1B | tokens 4096 | tile 128 | dense dW 75.87 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 304 | 0.39 | 2.01 (19%) | 1.03 (38%) | 0.99 (39%) | 6.04 | 11.76 |
| 0.01 | 608 | 0.78 | 4.68 (17%) | 2.03 (38%) | 1.94 (40%) | 5.97 | 11.17 |
| 0.02 | 1152 | 1.47 | 4.59 (32%) | 3.72 (40%) | 3.65 (40%) | 6.62 | 11.75 |
| 0.05 | 2960 | 3.78 | 10.29 (37%) | 9.52 (40%) | 9.35 (40%) | 15.20 | 25.65 |
| 0.1 | 5920 | skipped: needs 11.7 GiB for the gathered tiles, 9.2 GiB free | | | | | |
| 0.2 | 11888 | skipped: needs 23.6 GiB for the gathered tiles, 9.2 GiB free | | | | | |


## tb2_qwen_M1024_B128

tilebench Qwen2.5-1.5B M=1024 B=128 | exit 0 | 0.3 min | `results\night\rtx-4080-super\20261204-032429\tb2_qwen_M1024_B128`

NVIDIA GeForce RTX 4080 SUPER | Qwen/Qwen2.5-1.5B | tokens 1024 | tile 128 | dense dW 26.92 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 448 | 0.15 | 9.08 (2%) | 1.16 (13%) | 0.40 (37%) | 10.17 | 20.90 |
| 0.01 | 784 | 0.26 | 9.13 (3%) | 1.08 (24%) | 0.68 (39%) | 10.13 | 20.13 |
| 0.02 | 1652 | 0.56 | 2.59 (22%) | 1.50 (37%) | 1.40 (40%) | 12.48 | 22.06 |
| 0.05 | 3976 | 1.34 | 8.24 (16%) | 3.49 (38%) | 3.31 (40%) | 11.65 | 20.90 |
| 0.1 | 7952 | 2.68 | 7.67 (35%) | 6.73 (40%) | 6.59 (41%) | 11.60 | 20.14 |
| 0.2 | 16016 | 5.39 | 14.48 (37%) | 13.37 (40%) | 13.24 (41%) | 17.33 | 29.23 |


## tb2_qwen_M1024_B64

tilebench Qwen2.5-1.5B M=1024 B=64 | exit 0 | 0.3 min | `results\night\rtx-4080-super\20261204-032429\tb2_qwen_M1024_B64`

NVIDIA GeForce RTX 4080 SUPER | Qwen/Qwen2.5-1.5B | tokens 1024 | tile 64 | dense dW 26.93 ms

| density | tiles | ideal ms | per-weight | pooled/layer | pooled/all | gathers ms | sparse_dw ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 1652 | 0.14 | 8.83 (2%) | 1.08 (13%) | 0.69 (20%) | 12.60 | 22.10 |
| 0.01 | 3248 | 0.27 | 7.56 (4%) | 1.42 (19%) | 1.33 (21%) | 11.84 | 21.88 |
| 0.02 | 6412 | 0.54 | 3.54 (15%) | 2.65 (20%) | 2.59 (21%) | 11.65 | 20.93 |
| 0.05 | 16016 | 1.35 | 7.59 (18%) | 6.56 (21%) | 6.42 (21%) | 13.03 | 21.50 |
| 0.1 | 32032 | 2.70 | 13.92 (19%) | 12.92 (21%) | 12.82 (21%) | 17.77 | 28.56 |
| 0.2 | 63952 | skipped: needs 16.1 GiB for the gathered tiles, 12.3 GiB free | | | | | |


