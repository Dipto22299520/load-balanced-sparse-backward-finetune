# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw, sparse_dw_fused) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 4 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count.
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## Qwen/Qwen2.5-3B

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
