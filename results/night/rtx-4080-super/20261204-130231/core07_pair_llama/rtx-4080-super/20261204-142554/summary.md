# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw, sparse_dw_fused) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 2 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count.
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## meta-llama/Llama-3.2-1B

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 156.4 ± 0.6 | 101.1 ± 0.2 | n/a | 8.09 ± 0.00 |
| dense_linears | 240.9 ± 0.2 | 140.2 ± 0.3 | 45.5 ± 0.0 | 12.44 ± 0.00 |
| lora | 183.7 ± 0.2 | 111.6 ± 0.2 | 1.7 ± 0.0 | 8.88 ± 0.00 |
| masked_d0.05 | 247.6 ± 0.2 | 140.2 ± 0.2 | 45.6 ± 0.0 | 12.44 ± 0.00 |
| sparse_dw_d0.05 | 171.4 ± 0.4 | 104.3 ± 0.2 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_fused_d0.05 | 164.9 ± 0.1 | 104.3 ± 0.2 | 2.7 ± 0.0 | 9.09 ± 0.00 |

| density | sparse_dw / masked | gap recovered | sparse_dw / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.692 ± 0.002 | 83.5% ± 0.1 | 1.096 ± 0.002 | 3.18 ± 0.03 | 1.95 ± 0.02 |

sparse_dw / dx_only is what is left after both changes (the tile optimizer and the tile dW, with its gathers). tile dW ms = matmul(sparse_dw) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.666 ± 0.001 | 90.6% ± 0.5 | 1.055 ± 0.003 | 3.14 ± 0.45 | 1.95 ± 0.02 |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_fused / sparse_dw |
|---:|---:|
| 0.05 | 0.962 ± 0.002 |

The fused kernel against the cuBLAS path, paired within each repeat. Below 1 is faster.

| density | sparse_dw_fused / lora | sparse_dw / lora | masked / lora |
|---:|---:|---:|---:|
| 0.05 | 0.898 ± 0.000 | 0.933 ± 0.001 | 1.348 ± 0.002 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.
