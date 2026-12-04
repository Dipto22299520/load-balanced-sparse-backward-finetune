# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_layer) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 4 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count. One launch per weight.
- `sparse_dw_layer`: the W pass deferred: dX at once, then one grouped Triton launch per decoder layer for all of its weights' tiles.
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## Qwen/Qwen2.5-1.5B

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 201.1 ± 0.3 | 124.3 ± 0.2 | n/a | 10.96 ± 0.00 |
| lora | 250.9 ± 0.2 | 142.8 ± 0.2 | 2.7 ± 0.0 | 12.37 ± 0.00 |
| sparse_dw_fused_d0.01 | 207.0 ± 0.3 | 126.0 ± 0.2 | 1.5 ± 0.0 | 12.32 ± 0.00 |
| sparse_dw_layer_d0.01 | 206.5 ± 0.2 | 125.8 ± 0.2 | 1.5 ± 0.0 | 12.32 ± 0.00 |
| sparse_dw_fused_d0.05 | 212.1 ± 0.2 | 128.8 ± 0.2 | 4.1 ± 0.0 | 12.65 ± 0.00 |
| sparse_dw_layer_d0.05 | 212.4 ± 0.5 | 128.3 ± 0.2 | 4.2 ± 0.0 | 12.67 ± 0.00 |
| sparse_dw_fused_d0.1 | 216.9 ± 0.2 | 131.9 ± 0.2 | 6.4 ± 0.0 | 12.97 ± 0.00 |
| sparse_dw_layer_d0.1 | 217.1 ± 0.4 | 130.8 ± 0.3 | 6.4 ± 0.0 | 12.98 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.029 ± 0.003 | 1.71 ± 0.29 | n/a |
| 0.05 | n/a | n/a | 1.055 ± 0.002 | 4.52 ± 0.12 | n/a |
| 0.1 | n/a | n/a | 1.079 ± 0.002 | 7.61 ± 0.29 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / masked | gap recovered | sparse_dw_layer / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.027 ± 0.002 | 1.49 ± 0.31 | n/a |
| 0.05 | n/a | n/a | 1.056 ± 0.002 | 4.02 ± 0.12 | n/a |
| 0.1 | n/a | n/a | 1.079 ± 0.003 | 6.48 ± 0.28 | n/a |

sparse_dw_layer / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_layer) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / sparse_dw_fused |
|---:|---:|
| 0.01 | 0.997 ± 0.001 |
| 0.05 | 1.001 ± 0.002 |
| 0.1 | 1.001 ± 0.001 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_layer / lora | sparse_dw_fused / lora |
|---:|---:|---:|
| 0.01 | 0.823 ± 0.001 | 0.825 ± 0.001 |
| 0.05 | 0.847 ± 0.002 | 0.845 ± 0.001 |
| 0.1 | 0.865 ± 0.002 | 0.865 ± 0.000 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.
