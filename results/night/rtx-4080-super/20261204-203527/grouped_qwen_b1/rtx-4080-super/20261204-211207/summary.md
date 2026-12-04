# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_layer, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 3 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count. One launch per weight.
- `sparse_dw_layer`: the W pass deferred: dX at once, then one grouped Triton launch per decoder layer for all of its weights' tiles.
- `sparse_dw_model`: the whole W pass deferred to the end of backward: one grouped launch for every tile of the model (every linear's X and dY stay alive until then).
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## Qwen/Qwen2.5-1.5B

batch 1 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 106.1 ± 0.4 | 62.3 ± 0.0 | n/a | 6.91 ± 0.00 |
| lora | 190.7 ± 1.5 | 73.5 ± 0.0 | 2.7 ± 0.0 | 7.67 ± 0.00 |
| sparse_dw_fused_d0.01 | 124.3 ± 0.4 | 64.2 ± 0.0 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_layer_d0.01 | 119.1 ± 0.7 | 62.9 ± 0.0 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_model_d0.01 | 115.9 ± 0.2 | 62.8 ± 0.1 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_fused_d0.05 | 126.5 ± 0.9 | 65.4 ± 0.1 | 4.1 ± 0.0 | 7.96 ± 0.00 |
| sparse_dw_layer_d0.05 | 121.4 ± 0.1 | 64.2 ± 0.1 | 4.2 ± 0.0 | 7.97 ± 0.00 |
| sparse_dw_model_d0.05 | 120.2 ± 0.0 | 64.1 ± 0.1 | 4.2 ± 0.0 | 7.96 ± 0.00 |
| sparse_dw_fused_d0.1 | 125.9 ± 0.7 | 66.7 ± 0.0 | 6.3 ± 0.0 | 8.29 ± 0.00 |
| sparse_dw_layer_d0.1 | 124.9 ± 0.1 | 65.6 ± 0.1 | 6.3 ± 0.0 | 8.28 ± 0.00 |
| sparse_dw_model_d0.1 | 123.6 ± 0.3 | 65.1 ± 0.1 | 6.3 ± 0.0 | 8.27 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.172 ± 0.005 | 1.95 ± 0.03 | n/a |
| 0.05 | n/a | n/a | 1.192 ± 0.012 | 3.09 ± 0.11 | n/a |
| 0.1 | n/a | n/a | 1.186 ± 0.011 | 4.35 ± 0.04 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / masked | gap recovered | sparse_dw_layer / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.122 ± 0.010 | 0.55 ± 0.05 | n/a |
| 0.05 | n/a | n/a | 1.144 ± 0.004 | 1.88 ± 0.12 | n/a |
| 0.1 | n/a | n/a | 1.177 ± 0.005 | 3.29 ± 0.17 | n/a |

sparse_dw_layer / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_layer) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.093 ± 0.005 | 0.51 ± 0.10 | n/a |
| 0.05 | n/a | n/a | 1.133 ± 0.004 | 1.83 ± 0.14 | n/a |
| 0.1 | n/a | n/a | 1.165 ± 0.006 | 2.78 ± 0.09 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / sparse_dw_fused | sparse_dw_model / sparse_dw_fused | sparse_dw_model / sparse_dw_layer |
|---:|---:|---:|---:|
| 0.01 | 0.957 ± 0.008 | 0.932 ± 0.003 | 0.974 ± 0.005 |
| 0.05 | 0.960 ± 0.006 | 0.950 ± 0.006 | 0.990 ± 0.001 |
| 0.1 | 0.992 ± 0.006 | 0.982 ± 0.005 | 0.990 ± 0.001 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_layer / lora | sparse_dw_fused / lora |
|---:|---:|---:|---:|
| 0.01 | 0.608 ± 0.006 | 0.624 ± 0.008 | 0.652 ± 0.006 |
| 0.05 | 0.630 ± 0.005 | 0.637 ± 0.005 | 0.664 ± 0.009 |
| 0.1 | 0.649 ± 0.006 | 0.655 ± 0.006 | 0.660 ± 0.009 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.
