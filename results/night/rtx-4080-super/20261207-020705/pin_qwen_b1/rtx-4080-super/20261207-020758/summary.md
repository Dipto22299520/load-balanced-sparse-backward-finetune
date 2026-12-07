# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_layer, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 5 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count. One launch per weight.
- `sparse_dw_layer`: the W pass deferred: dX at once, then one grouped Triton launch per decoder layer for all of its weights' tiles.
- `sparse_dw_model`: the whole W pass deferred to the end of backward: one grouped launch for every tile of the model (every linear's X and dY stay alive until then).
- tile optimizer write-back: grouped (grouped: one Triton launch for every weight; loop: one indexed copy per weight)
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## Qwen/Qwen2.5-1.5B

batch 1 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 102.5 ± 0.3 | 62.6 ± 0.2 | n/a | 6.91 ± 0.00 |
| lora | 129.9 ± 3.7 | 73.9 ± 0.1 | 2.7 ± 0.0 | 7.67 ± 0.00 |
| sparse_dw_fused_d0.01 | 107.0 ± 0.8 | 64.7 ± 0.5 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_layer_d0.01 | 106.9 ± 1.3 | 63.4 ± 0.7 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_model_d0.01 | 106.7 ± 3.6 | 63.0 ± 0.0 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_fused_d0.05 | 111.2 ± 0.6 | 65.8 ± 0.5 | 4.3 ± 0.3 | 7.96 ± 0.00 |
| sparse_dw_layer_d0.05 | 110.9 ± 0.3 | 64.4 ± 0.2 | 4.2 ± 0.0 | 7.97 ± 0.00 |
| sparse_dw_model_d0.05 | 109.8 ± 0.3 | 64.3 ± 0.2 | 4.2 ± 0.0 | 7.96 ± 0.00 |
| sparse_dw_fused_d0.1 | 115.0 ± 0.5 | 66.9 ± 0.3 | 6.4 ± 0.0 | 8.29 ± 0.00 |
| sparse_dw_layer_d0.1 | 114.9 ± 0.4 | 65.8 ± 0.2 | 6.4 ± 0.0 | 8.28 ± 0.00 |
| sparse_dw_model_d0.1 | 113.2 ± 0.4 | 65.2 ± 0.0 | 6.4 ± 0.0 | 8.27 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.043 ± 0.007 | 2.14 ± 0.59 | n/a |
| 0.05 | n/a | n/a | 1.084 ± 0.008 | 3.23 ± 0.32 | n/a |
| 0.1 | n/a | n/a | 1.122 ± 0.004 | 4.35 ± 0.11 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / masked | gap recovered | sparse_dw_layer / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.043 ± 0.012 | 0.84 ± 0.79 | n/a |
| 0.05 | n/a | n/a | 1.082 ± 0.005 | 1.84 ± 0.05 | n/a |
| 0.1 | n/a | n/a | 1.120 ± 0.003 | 3.22 ± 0.08 | n/a |

sparse_dw_layer / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_layer) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.041 ± 0.037 | 0.43 ± 0.19 | n/a |
| 0.05 | n/a | n/a | 1.070 ± 0.005 | 1.75 ± 0.06 | n/a |
| 0.1 | n/a | n/a | 1.104 ± 0.004 | 2.68 ± 0.17 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / sparse_dw_fused | sparse_dw_model / sparse_dw_fused | sparse_dw_model / sparse_dw_layer |
|---:|---:|---:|---:|
| 0.01 | 1.000 ± 0.006 | 0.998 ± 0.036 | 0.998 ± 0.039 |
| 0.05 | 0.998 ± 0.006 | 0.987 ± 0.007 | 0.990 ± 0.003 |
| 0.1 | 0.999 ± 0.004 | 0.984 ± 0.004 | 0.985 ± 0.004 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_layer / lora | sparse_dw_fused / lora |
|---:|---:|---:|---:|
| 0.01 | 0.822 ± 0.016 | 0.824 ± 0.030 | 0.824 ± 0.026 |
| 0.05 | 0.846 ± 0.024 | 0.855 ± 0.024 | 0.856 ± 0.022 |
| 0.1 | 0.872 ± 0.026 | 0.885 ± 0.028 | 0.886 ± 0.027 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.
