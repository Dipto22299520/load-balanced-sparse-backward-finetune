# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw, sparse_dw_fused) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 4 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count.
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## Qwen/Qwen2.5-1.5B

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 199.9 ± 0.6 | 124.4 ± 0.2 | n/a | 10.96 ± 0.00 |
| lora | 250.7 ± 0.8 | 144.0 ± 2.5 | 2.7 ± 0.0 | 12.37 ± 0.00 |
| sparse_dw_d0.01 | 209.0 ± 0.5 | 125.8 ± 0.1 | 1.5 ± 0.0 | 12.32 ± 0.00 |
| sparse_dw_fused_d0.01 | 207.4 ± 0.4 | 127.8 ± 0.1 | 1.5 ± 0.0 | 12.32 ± 0.00 |
| sparse_dw_d0.05 | 223.2 ± 0.3 | 128.9 ± 0.2 | 4.2 ± 0.0 | 12.65 ± 0.00 |
| sparse_dw_fused_d0.05 | 215.4 ± 1.2 | 130.8 ± 0.3 | 4.2 ± 0.0 | 12.65 ± 0.00 |
| sparse_dw_d0.1 | 240.6 ± 0.1 | 137.3 ± 0.1 | 6.4 ± 0.0 | 12.97 ± 0.00 |
| sparse_dw_fused_d0.1 | 217.0 ± 0.5 | 132.7 ± 0.2 | 6.4 ± 0.0 | 12.97 ± 0.00 |

| density | sparse_dw / masked | gap recovered | sparse_dw / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.045 ± 0.005 | 1.46 ± 0.23 | n/a |
| 0.05 | n/a | n/a | 1.117 ± 0.004 | 4.53 ± 0.25 | n/a |
| 0.1 | n/a | n/a | 1.204 ± 0.004 | 12.95 ± 0.13 | n/a |

sparse_dw / dx_only is what is left after both changes (the tile optimizer and the tile dW, with its gathers). tile dW ms = matmul(sparse_dw) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.038 ± 0.005 | 3.44 ± 0.25 | n/a |
| 0.05 | n/a | n/a | 1.078 ± 0.005 | 6.43 ± 0.35 | n/a |
| 0.1 | n/a | n/a | 1.085 ± 0.002 | 8.33 ± 0.08 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_fused / sparse_dw |
|---:|---:|
| 0.01 | 0.993 ± 0.003 |
| 0.05 | 0.965 ± 0.006 |
| 0.1 | 0.902 ± 0.002 |

The fused kernel against the cuBLAS path, paired within each repeat. Below 1 is faster.

| density | sparse_dw_fused / lora | sparse_dw / lora |
|---:|---:|---:|
| 0.01 | 0.827 ± 0.004 | 0.834 ± 0.003 |
| 0.05 | 0.859 ± 0.003 | 0.890 ± 0.004 |
| 0.1 | 0.866 ± 0.003 | 0.960 ± 0.003 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.
