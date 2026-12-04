# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_layer) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 4 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count. One launch per weight.
- `sparse_dw_layer`: the W pass deferred: dX at once, then one grouped Triton launch per decoder layer for all of its weights' tiles.
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## Qwen/Qwen2.5-3B

batch 1 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 187.9 ± 0.2 | 131.1 ± 0.0 | n/a | 11.11 ± 0.00 |
| lora | 235.6 ± 1.0 | 146.8 ± 0.0 | 3.4 ± 0.0 | 12.33 ± 0.00 |
| sparse_dw_fused_d0.01 | 194.7 ± 0.1 | 133.9 ± 0.2 | 2.7 ± 0.0 | 12.31 ± 0.00 |
| sparse_dw_layer_d0.01 | 194.4 ± 0.2 | 132.4 ± 0.2 | 2.7 ± 0.0 | 12.31 ± 0.00 |
| sparse_dw_fused_d0.05 | 201.8 ± 0.2 | 135.9 ± 0.3 | 7.1 ± 0.0 | 12.94 ± 0.00 |
| sparse_dw_layer_d0.05 | 202.4 ± 0.1 | 135.4 ± 0.3 | 7.1 ± 0.0 | 12.94 ± 0.00 |
| sparse_dw_fused_d0.1 | 212.3 ± 0.1 | 138.6 ± 0.0 | 13.4 ± 0.0 | 13.71 ± 0.00 |
| sparse_dw_layer_d0.1 | 211.9 ± 0.1 | 137.4 ± 0.2 | 13.4 ± 0.0 | 13.73 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.036 ± 0.001 | 2.75 ± 0.20 | n/a |
| 0.05 | n/a | n/a | 1.074 ± 0.001 | 4.80 ± 0.23 | n/a |
| 0.1 | n/a | n/a | 1.130 ± 0.001 | 7.51 ± 0.04 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / masked | gap recovered | sparse_dw_layer / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.035 ± 0.000 | 1.30 ± 0.20 | n/a |
| 0.05 | n/a | n/a | 1.077 ± 0.001 | 4.34 ± 0.27 | n/a |
| 0.1 | n/a | n/a | 1.128 ± 0.002 | 6.30 ± 0.24 | n/a |

sparse_dw_layer / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_layer) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / sparse_dw_fused |
|---:|---:|
| 0.01 | 0.999 ± 0.001 |
| 0.05 | 1.003 ± 0.001 |
| 0.1 | 0.998 ± 0.001 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_layer / lora | sparse_dw_fused / lora |
|---:|---:|---:|
| 0.01 | 0.825 ± 0.004 | 0.826 ± 0.004 |
| 0.05 | 0.859 ± 0.004 | 0.857 ± 0.004 |
| 0.1 | 0.900 ± 0.004 | 0.901 ± 0.004 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.
