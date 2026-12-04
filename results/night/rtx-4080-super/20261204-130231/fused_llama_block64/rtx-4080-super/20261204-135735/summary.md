# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw, sparse_dw_fused) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 64 | 20 timed steps | 3 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count.
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## meta-llama/Llama-3.2-1B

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
