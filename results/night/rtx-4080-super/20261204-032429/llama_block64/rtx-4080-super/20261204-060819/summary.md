# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 64 | 20 timed steps | 6 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## meta-llama/Llama-3.2-1B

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
