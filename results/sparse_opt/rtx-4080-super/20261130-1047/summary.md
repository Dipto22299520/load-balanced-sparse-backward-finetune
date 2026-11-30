# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | 20 timed steps | 3 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## Qwen/Qwen2.5-1.5B

batch 1 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 120.0 ± 15.2 | 78.3 ± 13.9 | n/a | 6.91 ± 0.00 |
| dense_linears | 205.5 ± 16.2 | 103.2 ± 12.9 | 73.6 ± 10.9 | 12.43 ± 0.00 |
| masked_d0.01 | 212.4 ± 6.2 | 112.9 ± 6.5 | 82.5 ± 4.6 | 12.43 ± 0.00 |
| sparse_opt_d0.01 | 158.6 ± 1.2 | 117.8 ± 8.6 | 2.1 ± 0.2 | 7.62 ± 0.00 |
| sparse_dw_d0.01 | 140.0 ± 4.5 | 115.1 ± 0.8 | 2.9 ± 0.0 | 7.62 ± 0.00 |
| masked_d0.05 | 210.6 ± 5.0 | 109.6 ± 0.3 | 80.2 ± 1.2 | 12.43 ± 0.00 |
| sparse_opt_d0.05 | 158.7 ± 4.4 | 119.4 ± 3.1 | 5.8 ± 0.2 | 7.96 ± 0.00 |
| sparse_dw_d0.05 | 143.8 ± 0.7 | 110.9 ± 0.9 | 7.7 ± 0.2 | 7.96 ± 0.00 |
| masked_d0.1 | 208.7 ± 2.2 | 108.9 ± 2.9 | 79.4 ± 0.9 | 12.43 ± 0.00 |
| sparse_opt_d0.1 | 160.6 ± 2.4 | 117.9 ± 4.4 | 8.8 ± 0.3 | 8.27 ± 0.00 |
| sparse_dw_d0.1 | 151.1 ± 1.0 | 105.4 ± 0.3 | 11.1 ± 0.3 | 8.29 ± 0.00 |

| density | sparse_opt / masked | gap recovered | sparse_opt / dx_only | masked / dx_only | sparse_opt / dense_linears |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.747 ± 0.027 | 59.1% ± 12.2 | 1.338 ± 0.190 | 1.788 ± 0.203 | 0.775 ± 0.061 |
| 0.05 | 0.754 ± 0.032 | 58.1% ± 8.0 | 1.337 ± 0.174 | 1.780 ± 0.288 | 0.774 ± 0.044 |
| 0.1 | 0.770 ± 0.011 | 55.0% ± 6.4 | 1.353 ± 0.169 | 1.760 ± 0.247 | 0.785 ± 0.060 |

gap recovered = (masked - sparse_opt) / (masked - dx_only): the share of everything a sparse backward could save that the optimizer change alone already saves. sparse_opt / dx_only is what is left for a sparse W-pass. Ratios are paired within each repeat.

| density | sparse_dw / masked | gap recovered | sparse_dw / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.660 ± 0.036 | 79.1% ± 14.5 | 1.181 ± 0.165 | 36.80 ± 14.74 | 0.25 ± 0.04 |
| 0.05 | 0.683 ± 0.014 | 75.3% ± 10.6 | 1.213 ± 0.170 | 32.58 ± 13.72 | 1.25 ± 0.19 |
| 0.1 | 0.724 ± 0.003 | 66.2% ± 10.2 | 1.274 ± 0.176 | 27.15 ± 14.16 | 2.49 ± 0.37 |

sparse_dw / dx_only is what is left after both changes (gathers, the tile optimizer, the tile dW). tile dW ms = matmul(sparse_dw) - matmul(dx_only), the batched tile matmuls. ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency. Their difference bounds what pooling and load balancing can still save per step.
