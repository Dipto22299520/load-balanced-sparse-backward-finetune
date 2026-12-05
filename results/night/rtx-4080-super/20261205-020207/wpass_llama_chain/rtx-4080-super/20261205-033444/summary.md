# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 3 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_model`: the whole W pass deferred to the end of backward: one grouped launch for every tile of the model (every linear's X and dY stay alive until then).
- tile optimizer write-back: grouped (grouped: one Triton launch for every weight; loop: one indexed copy per weight)
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## meta-llama/Llama-3.2-1B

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
