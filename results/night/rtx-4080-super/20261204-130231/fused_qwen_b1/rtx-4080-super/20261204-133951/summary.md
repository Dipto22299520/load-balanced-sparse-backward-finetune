# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw, sparse_dw_fused) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 3 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count.
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## Qwen/Qwen2.5-1.5B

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
