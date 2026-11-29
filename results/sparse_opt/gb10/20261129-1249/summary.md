# Tile-sparse optimizer (sparse_opt) vs masked FT

- GPU: **NVIDIA GB10** | batch 2 x seq 1024 | 20 timed steps | 3 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- mean ± std across repeats

## meta-llama/Llama-3.2-1B

| arm | step ms | optimizer ms | peak GiB |
|---|---:|---:|---:|
| dx_only | 322.2 ± 2.0 | n/a | 8.09 ± 0.00 |
| dense_linears | 445.6 ± 6.3 | 75.2 ± 0.4 | 12.44 ± 0.00 |
| masked_d0.01 | 472.8 ± 13.2 | 75.5 ± 0.4 | 12.44 ± 0.00 |
| sparse_opt_d0.01 | 381.2 ± 10.5 | 1.6 ± 0.0 | 8.87 ± 0.00 |
| masked_d0.05 | 468.7 ± 16.9 | 75.5 ± 0.2 | 12.44 ± 0.00 |
| sparse_opt_d0.05 | 371.5 ± 0.3 | 3.9 ± 0.1 | 9.09 ± 0.00 |
| masked_d0.1 | 461.6 ± 6.0 | 75.2 ± 0.1 | 12.44 ± 0.00 |
| sparse_opt_d0.1 | 385.3 ± 13.6 | 7.9 ± 0.1 | 9.36 ± 0.00 |

| density | sparse_opt / masked | gap recovered | sparse_opt / dx_only | masked / dx_only | sparse_opt / dense_linears |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.807 ± 0.041 | 60.3% ± 9.5 | 1.183 ± 0.032 | 1.467 ± 0.036 | 0.856 ± 0.033 |
| 0.05 | 0.793 ± 0.028 | 66.1% ± 3.8 | 1.153 ± 0.006 | 1.455 ± 0.053 | 0.834 ± 0.012 |
| 0.1 | 0.835 ± 0.035 | 54.6% ± 10.6 | 1.196 ± 0.043 | 1.433 ± 0.027 | 0.864 ± 0.021 |

gap recovered = (masked - sparse_opt) / (masked - dx_only): the share of everything a sparse backward could save that the optimizer change alone already saves. sparse_opt / dx_only is what is left for a sparse W-pass. Ratios are paired within each repeat.

## Qwen/Qwen2.5-1.5B

| arm | step ms | optimizer ms | peak GiB |
|---|---:|---:|---:|
| dx_only | 415.6 ± 4.1 | n/a | 10.96 ± 0.00 |
| dense_linears | 573.5 ± 2.0 | 100.7 ± 0.4 | 17.17 ± 0.00 |
| masked_d0.01 | 594.1 ± 2.2 | 101.0 ± 0.3 | 17.17 ± 0.00 |
| sparse_opt_d0.01 | 476.9 ± 5.9 | 1.9 ± 0.0 | 12.32 ± 0.00 |
| masked_d0.05 | 596.3 ± 6.1 | 101.5 ± 0.5 | 17.17 ± 0.00 |
| sparse_opt_d0.05 | 484.5 ± 6.7 | 5.5 ± 0.0 | 12.65 ± 0.00 |
| masked_d0.1 | 597.1 ± 5.5 | 101.2 ± 0.1 | 17.17 ± 0.00 |
| sparse_opt_d0.1 | 486.8 ± 1.7 | 10.4 ± 0.0 | 12.97 ± 0.00 |

| density | sparse_opt / masked | gap recovered | sparse_opt / dx_only | masked / dx_only | sparse_opt / dense_linears |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.803 ± 0.008 | 65.6% ± 1.6 | 1.148 ± 0.005 | 1.430 ± 0.013 | 0.832 ± 0.008 |
| 0.05 | 0.813 ± 0.012 | 61.9% ± 4.4 | 1.166 ± 0.021 | 1.435 ± 0.007 | 0.845 ± 0.010 |
| 0.1 | 0.815 ± 0.005 | 60.7% ± 1.2 | 1.171 ± 0.009 | 1.437 ± 0.015 | 0.849 ± 0.004 |

gap recovered = (masked - sparse_opt) / (masked - dx_only): the share of everything a sparse backward could save that the optimizer change alone already saves. sparse_opt / dx_only is what is left for a sparse W-pass. Ratios are paired within each repeat.
