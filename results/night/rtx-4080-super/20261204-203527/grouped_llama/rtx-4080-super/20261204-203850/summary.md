# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_layer, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 5 repeats, arm order rotated each repeat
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
| dx_only | 156.6 ± 0.2 | 100.6 ± 0.0 | n/a | 8.09 ± 0.00 |
| dense_linears | 240.5 ± 0.1 | 139.6 ± 0.2 | 45.5 ± 0.1 | 12.44 ± 0.00 |
| lora | 183.8 ± 0.1 | 111.3 ± 0.1 | 1.7 ± 0.0 | 8.88 ± 0.00 |
| sparse_dw_fused_d0.005 | 159.3 ± 0.1 | 101.2 ± 0.1 | 1.0 ± 0.0 | 8.84 ± 0.00 |
| sparse_dw_layer_d0.005 | 158.9 ± 0.2 | 100.8 ± 0.1 | 1.0 ± 0.0 | 8.84 ± 0.00 |
| sparse_dw_model_d0.005 | 158.3 ± 0.2 | 100.7 ± 0.0 | 1.0 ± 0.0 | 8.84 ± 0.00 |
| sparse_dw_fused_d0.01 | 159.6 ± 0.2 | 101.4 ± 0.2 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_layer_d0.01 | 159.3 ± 0.2 | 101.2 ± 0.0 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_model_d0.01 | 158.6 ± 0.2 | 101.1 ± 0.1 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_fused_d0.02 | 160.4 ± 0.1 | 101.8 ± 0.0 | 1.7 ± 0.0 | 8.92 ± 0.00 |
| sparse_dw_layer_d0.02 | 160.8 ± 0.1 | 101.9 ± 0.0 | 1.7 ± 0.0 | 8.92 ± 0.00 |
| sparse_dw_model_d0.02 | 159.7 ± 0.1 | 101.7 ± 0.1 | 1.7 ± 0.0 | 8.92 ± 0.00 |
| sparse_dw_fused_d0.05 | 163.0 ± 0.2 | 103.4 ± 0.1 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_layer_d0.05 | 163.7 ± 0.1 | 103.4 ± 0.1 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_model_d0.05 | 162.1 ± 0.1 | 102.8 ± 0.1 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_fused_d0.1 | 167.8 ± 0.1 | 105.3 ± 0.1 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| sparse_dw_layer_d0.1 | 167.8 ± 0.3 | 105.1 ± 0.6 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| sparse_dw_model_d0.1 | 166.1 ± 0.2 | 104.2 ± 0.1 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| sparse_dw_fused_d0.2 | 176.4 ± 0.1 | 109.3 ± 0.0 | 9.3 ± 0.0 | 9.92 ± 0.00 |
| sparse_dw_layer_d0.2 | 176.5 ± 0.1 | 108.4 ± 0.0 | 9.3 ± 0.0 | 9.92 ± 0.00 |
| sparse_dw_model_d0.2 | 174.8 ± 0.1 | 108.0 ± 0.0 | 9.3 ± 0.0 | 9.91 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.005 | n/a | n/a | 1.017 ± 0.001 | 0.59 ± 0.08 | 0.19 ± 0.00 |
| 0.01 | n/a | n/a | 1.019 ± 0.002 | 0.80 ± 0.18 | 0.39 ± 0.00 |
| 0.02 | n/a | n/a | 1.024 ± 0.001 | 1.20 ± 0.04 | 0.78 ± 0.00 |
| 0.05 | n/a | n/a | 1.041 ± 0.002 | 2.75 ± 0.08 | 1.95 ± 0.01 |
| 0.1 | n/a | n/a | 1.071 ± 0.002 | 4.74 ± 0.05 | 3.90 ± 0.02 |
| 0.2 | n/a | n/a | 1.126 ± 0.002 | 8.72 ± 0.06 | 7.80 ± 0.05 |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / masked | gap recovered | sparse_dw_layer / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.005 | n/a | n/a | 1.015 ± 0.002 | 0.18 ± 0.05 | 0.19 ± 0.00 |
| 0.01 | n/a | n/a | 1.017 ± 0.003 | 0.60 ± 0.05 | 0.39 ± 0.00 |
| 0.02 | n/a | n/a | 1.026 ± 0.002 | 1.27 ± 0.05 | 0.78 ± 0.00 |
| 0.05 | n/a | n/a | 1.045 ± 0.002 | 2.76 ± 0.06 | 1.95 ± 0.01 |
| 0.1 | n/a | n/a | 1.071 ± 0.003 | 4.53 ± 0.60 | 3.90 ± 0.02 |
| 0.2 | n/a | n/a | 1.127 ± 0.002 | 7.82 ± 0.03 | 7.80 ± 0.05 |

sparse_dw_layer / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_layer) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.005 | n/a | n/a | 1.011 ± 0.002 | 0.13 ± 0.05 | 0.19 ± 0.00 |
| 0.01 | n/a | n/a | 1.013 ± 0.002 | 0.53 ± 0.07 | 0.39 ± 0.00 |
| 0.02 | n/a | n/a | 1.020 ± 0.002 | 1.06 ± 0.04 | 0.78 ± 0.00 |
| 0.05 | n/a | n/a | 1.035 ± 0.002 | 2.21 ± 0.12 | 1.95 ± 0.01 |
| 0.1 | n/a | n/a | 1.061 ± 0.003 | 3.60 ± 0.06 | 3.90 ± 0.02 |
| 0.2 | n/a | n/a | 1.116 ± 0.002 | 7.36 ± 0.07 | 7.80 ± 0.05 |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / sparse_dw_fused | sparse_dw_model / sparse_dw_fused | sparse_dw_model / sparse_dw_layer |
|---:|---:|---:|---:|
| 0.005 | 0.998 ± 0.001 | 0.994 ± 0.001 | 0.996 ± 0.002 |
| 0.01 | 0.998 ± 0.002 | 0.994 ± 0.001 | 0.996 ± 0.002 |
| 0.02 | 1.002 ± 0.001 | 0.996 ± 0.001 | 0.994 ± 0.001 |
| 0.05 | 1.004 ± 0.002 | 0.994 ± 0.001 | 0.990 ± 0.002 |
| 0.1 | 1.000 ± 0.002 | 0.990 ± 0.002 | 0.990 ± 0.001 |
| 0.2 | 1.001 ± 0.000 | 0.991 ± 0.001 | 0.991 ± 0.001 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_layer / lora | sparse_dw_fused / lora |
|---:|---:|---:|---:|
| 0.005 | 0.861 ± 0.001 | 0.864 ± 0.001 | 0.866 ± 0.000 |
| 0.01 | 0.863 ± 0.001 | 0.867 ± 0.001 | 0.868 ± 0.001 |
| 0.02 | 0.869 ± 0.001 | 0.874 ± 0.001 | 0.872 ± 0.001 |
| 0.05 | 0.882 ± 0.001 | 0.890 ± 0.001 | 0.887 ± 0.001 |
| 0.1 | 0.903 ± 0.001 | 0.913 ± 0.002 | 0.913 ± 0.001 |
| 0.2 | 0.951 ± 0.001 | 0.960 ± 0.001 | 0.959 ± 0.001 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.
