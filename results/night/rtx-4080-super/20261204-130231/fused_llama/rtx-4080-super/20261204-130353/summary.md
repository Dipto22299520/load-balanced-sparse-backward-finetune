# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw, sparse_dw_fused) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 5 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count.
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## meta-llama/Llama-3.2-1B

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
