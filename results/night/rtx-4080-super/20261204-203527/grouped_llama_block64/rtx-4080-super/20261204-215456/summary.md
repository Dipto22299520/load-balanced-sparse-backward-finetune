# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_layer, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 64 | 20 timed steps | 3 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count. One launch per weight.
- `sparse_dw_layer`: the W pass deferred: dX at once, then one grouped Triton launch per decoder layer for all of its weights' tiles.
- `sparse_dw_model`: the whole W pass deferred to the end of backward: one grouped launch for every tile of the model (every linear's X and dY stay alive until then).
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## meta-llama/Llama-3.2-1B

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 156.8 ± 0.2 | 100.7 ± 0.1 | n/a | 8.09 ± 0.00 |
| dense_linears | 240.6 ± 0.0 | 139.8 ± 0.2 | 45.4 ± 0.1 | 12.44 ± 0.00 |
| sparse_dw_fused_d0.01 | 159.9 ± 0.3 | 102.1 ± 0.2 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_layer_d0.01 | 160.0 ± 0.1 | 102.0 ± 0.1 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_model_d0.01 | 159.2 ± 0.2 | 101.8 ± 0.2 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_fused_d0.05 | 163.1 ± 0.3 | 103.7 ± 0.2 | 2.6 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_layer_d0.05 | 164.4 ± 0.2 | 104.0 ± 0.0 | 2.6 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_model_d0.05 | 163.2 ± 0.1 | 103.9 ± 0.2 | 2.6 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_fused_d0.1 | 168.4 ± 0.1 | 106.1 ± 0.1 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| sparse_dw_layer_d0.1 | 168.2 ± 0.2 | 105.2 ± 0.2 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| sparse_dw_model_d0.1 | 166.6 ± 0.2 | 104.8 ± 0.2 | 4.9 ± 0.0 | 9.36 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.020 ± 0.004 | 1.40 ± 0.26 | 0.39 ± 0.00 |
| 0.05 | n/a | n/a | 1.040 ± 0.001 | 3.03 ± 0.10 | 1.95 ± 0.01 |
| 0.1 | n/a | n/a | 1.074 ± 0.002 | 5.37 ± 0.20 | 3.91 ± 0.02 |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / masked | gap recovered | sparse_dw_layer / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.021 ± 0.002 | 1.32 ± 0.06 | 0.39 ± 0.00 |
| 0.05 | n/a | n/a | 1.048 ± 0.001 | 3.33 ± 0.11 | 1.95 ± 0.01 |
| 0.1 | n/a | n/a | 1.073 ± 0.003 | 4.52 ± 0.15 | 3.91 ± 0.02 |

sparse_dw_layer / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_layer) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.016 ± 0.002 | 1.06 ± 0.14 | 0.39 ± 0.00 |
| 0.05 | n/a | n/a | 1.041 ± 0.002 | 3.16 ± 0.16 | 1.95 ± 0.01 |
| 0.1 | n/a | n/a | 1.062 ± 0.003 | 4.08 ± 0.24 | 3.91 ± 0.02 |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / sparse_dw_fused | sparse_dw_model / sparse_dw_fused | sparse_dw_model / sparse_dw_layer |
|---:|---:|---:|---:|
| 0.01 | 1.001 ± 0.002 | 0.995 ± 0.002 | 0.995 ± 0.001 |
| 0.05 | 1.008 ± 0.001 | 1.001 ± 0.002 | 0.993 ± 0.001 |
| 0.1 | 0.999 ± 0.000 | 0.989 ± 0.001 | 0.990 ± 0.000 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.
