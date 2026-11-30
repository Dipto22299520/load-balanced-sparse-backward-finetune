# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | 20 timed steps | 3 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## meta-llama/Llama-3.2-1B

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 166.2 ± 0.6 | 101.6 ± 0.3 | n/a | 8.09 ± 0.00 |
| dense_linears | 241.3 ± 0.3 | 140.1 ± 0.1 | 45.5 ± 0.1 | 12.44 ± 0.00 |
| masked_d0.01 | 248.1 ± 0.0 | 141.2 ± 2.0 | 46.1 ± 0.6 | 12.44 ± 0.00 |
| sparse_opt_d0.01 | 200.9 ± 4.5 | 142.6 ± 3.4 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_d0.01 | 177.1 ± 6.3 | 109.0 ± 11.8 | 1.1 ± 0.2 | 8.87 ± 0.00 |
| masked_d0.05 | 248.0 ± 0.2 | 146.5 ± 11.0 | 47.3 ± 2.7 | 12.44 ± 0.00 |
| sparse_opt_d0.05 | 200.6 ± 0.5 | 140.4 ± 0.0 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_d0.05 | 179.5 ± 5.9 | 108.5 ± 7.3 | 2.8 ± 0.2 | 9.09 ± 0.00 |
| masked_d0.1 | 249.1 ± 1.7 | 140.3 ± 0.5 | 45.7 ± 0.1 | 12.44 ± 0.00 |
| sparse_opt_d0.1 | 202.9 ± 0.2 | 140.6 ± 0.1 | 4.9 ± 0.0 | 9.37 ± 0.00 |
| sparse_dw_d0.1 | 187.4 ± 1.2 | 111.1 ± 0.3 | 4.9 ± 0.0 | 9.36 ± 0.00 |

| density | sparse_opt / masked | gap recovered | sparse_opt / dx_only | masked / dx_only | sparse_opt / dense_linears |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.810 ± 0.018 | 57.7% ± 5.9 | 1.209 ± 0.031 | 1.493 ± 0.005 | 0.832 ± 0.018 |
| 0.05 | 0.809 ± 0.002 | 58.0% ± 0.5 | 1.207 ± 0.003 | 1.492 ± 0.005 | 0.831 ± 0.003 |
| 0.1 | 0.815 ± 0.005 | 55.7% ± 0.3 | 1.221 ± 0.006 | 1.499 ± 0.015 | 0.841 ± 0.000 |

gap recovered = (masked - sparse_opt) / (masked - dx_only): the share of everything a sparse backward could save that the optimizer change alone already saves. sparse_opt / dx_only is what is left for a sparse W-pass. Ratios are paired within each repeat.

| density | sparse_dw / masked | gap recovered | sparse_dw / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.714 ± 0.026 | 86.7% ± 8.3 | 1.066 ± 0.042 | 7.41 ± 12.15 | 0.38 ± 0.00 |
| 0.05 | 0.724 ± 0.024 | 83.8% ± 7.9 | 1.080 ± 0.040 | 6.86 ± 7.66 | 1.92 ± 0.02 |
| 0.1 | 0.752 ± 0.010 | 74.4% ± 1.4 | 1.127 ± 0.003 | 9.51 ± 0.17 | 3.85 ± 0.04 |

sparse_dw / dx_only is what is left after both changes (gathers, the tile optimizer, the tile dW). tile dW ms = matmul(sparse_dw) - matmul(dx_only), the batched tile matmuls. ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency. Their difference bounds what pooling and load balancing can still save per step.

## Qwen/Qwen2.5-1.5B

batch 1 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 132.0 ± 2.0 | 88.2 ± 2.0 | n/a | 6.91 ± 0.00 |
| dense_linears | n/a | n/a | n/a | n/a |
| masked_d0.01 | n/a | n/a | n/a | n/a |
| sparse_opt_d0.01 | 158.2 ± 2.3 | 123.0 ± 1.0 | 2.1 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_d0.01 | 137.7 ± 4.6 | 109.9 ± 2.8 | 2.7 ± 0.1 | 7.62 ± 0.00 |
| masked_d0.05 | n/a | n/a | n/a | n/a |
| sparse_opt_d0.05 | 158.6 ± 0.3 | 115.6 ± 1.9 | 6.1 ± 0.1 | 7.96 ± 0.00 |
| sparse_dw_d0.05 | 149.0 ± 4.5 | 103.0 ± 3.1 | 7.5 ± 0.2 | 7.96 ± 0.00 |
| masked_d0.1 | n/a | n/a | n/a | n/a |
| sparse_opt_d0.1 | 164.5 ± 3.6 | 118.6 ± 1.2 | 8.8 ± 0.3 | 8.27 ± 0.00 |
| sparse_dw_d0.1 | 153.5 ± 3.3 | 103.9 ± 2.8 | 10.9 ± 0.1 | 8.29 ± 0.00 |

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

## Failed runs

- rep 1 Qwen/Qwen2.5-1.5B dense_linears (exit 3)
- rep 1 Qwen/Qwen2.5-1.5B masked_d0.01 (exit 3)
- rep 1 Qwen/Qwen2.5-1.5B masked_d0.05 (exit 3)
- rep 1 Qwen/Qwen2.5-1.5B masked_d0.1 (exit 3)
- rep 2 Qwen/Qwen2.5-1.5B dense_linears (exit 3)
- rep 2 Qwen/Qwen2.5-1.5B masked_d0.01 (exit 3)
- rep 2 Qwen/Qwen2.5-1.5B masked_d0.05 (exit 3)
- rep 2 Qwen/Qwen2.5-1.5B masked_d0.1 (exit 3)
- rep 3 Qwen/Qwen2.5-1.5B masked_d0.01 (exit 3)
- rep 3 Qwen/Qwen2.5-1.5B masked_d0.05 (exit 3)
- rep 3 Qwen/Qwen2.5-1.5B masked_d0.1 (exit 3)
- rep 3 Qwen/Qwen2.5-1.5B dense_linears (exit 3)
