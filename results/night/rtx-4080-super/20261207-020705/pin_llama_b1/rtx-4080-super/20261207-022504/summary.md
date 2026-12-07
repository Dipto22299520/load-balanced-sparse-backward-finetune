# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_layer, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 4 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count. One launch per weight.
- `sparse_dw_layer`: the W pass deferred: dX at once, then one grouped Triton launch per decoder layer for all of its weights' tiles.
- `sparse_dw_model`: the whole W pass deferred to the end of backward: one grouped launch for every tile of the model (every linear's X and dY stay alive until then).
- tile optimizer write-back: grouped (grouped: one Triton launch for every weight; loop: one indexed copy per weight)
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## meta-llama/Llama-3.2-1B

batch 1 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 80.1 ± 0.1 | 51.0 ± 0.1 | n/a | 5.20 ± 0.00 |
| lora | 93.4 ± 0.2 | 57.1 ± 0.1 | 1.7 ± 0.0 | 5.63 ± 0.00 |
| sparse_dw_fused_d0.01 | 81.9 ± 0.3 | 52.0 ± 0.0 | 1.0 ± 0.0 | 5.62 ± 0.00 |
| sparse_dw_layer_d0.01 | 81.5 ± 0.1 | 51.2 ± 0.1 | 1.0 ± 0.0 | 5.62 ± 0.00 |
| sparse_dw_model_d0.01 | 80.7 ± 0.0 | 51.3 ± 0.1 | 1.0 ± 0.0 | 5.62 ± 0.00 |
| sparse_dw_fused_d0.05 | 84.1 ± 0.0 | 52.7 ± 0.1 | 2.7 ± 0.0 | 5.85 ± 0.00 |
| sparse_dw_layer_d0.05 | 84.4 ± 0.1 | 52.3 ± 0.1 | 2.7 ± 0.0 | 5.85 ± 0.00 |
| sparse_dw_model_d0.05 | 83.5 ± 0.0 | 52.1 ± 0.0 | 2.7 ± 0.0 | 5.84 ± 0.00 |
| sparse_dw_fused_d0.1 | 87.7 ± 0.1 | 53.8 ± 0.1 | 4.9 ± 0.0 | 6.12 ± 0.00 |
| sparse_dw_layer_d0.1 | 88.0 ± 0.1 | 53.1 ± 0.0 | 4.9 ± 0.0 | 6.12 ± 0.00 |
| sparse_dw_model_d0.1 | 87.3 ± 0.3 | 52.9 ± 0.0 | 4.9 ± 0.0 | 6.12 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.023 ± 0.005 | 1.04 ± 0.08 | n/a |
| 0.05 | n/a | n/a | 1.050 ± 0.002 | 1.70 ± 0.12 | n/a |
| 0.1 | n/a | n/a | 1.095 ± 0.002 | 2.80 ± 0.14 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / masked | gap recovered | sparse_dw_layer / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.018 ± 0.002 | 0.26 ± 0.14 | n/a |
| 0.05 | n/a | n/a | 1.055 ± 0.002 | 1.34 ± 0.11 | n/a |
| 0.1 | n/a | n/a | 1.099 ± 0.001 | 2.13 ± 0.09 | n/a |

sparse_dw_layer / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_layer) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.008 ± 0.001 | 0.29 ± 0.11 | n/a |
| 0.05 | n/a | n/a | 1.043 ± 0.001 | 1.15 ± 0.09 | n/a |
| 0.1 | n/a | n/a | 1.090 ± 0.004 | 1.91 ± 0.08 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / sparse_dw_fused | sparse_dw_model / sparse_dw_fused | sparse_dw_model / sparse_dw_layer |
|---:|---:|---:|---:|
| 0.01 | 0.995 ± 0.003 | 0.984 ± 0.004 | 0.989 ± 0.001 |
| 0.05 | 1.004 ± 0.000 | 0.993 ± 0.001 | 0.989 ± 0.001 |
| 0.1 | 1.003 ± 0.002 | 0.995 ± 0.004 | 0.992 ± 0.004 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_layer / lora | sparse_dw_fused / lora |
|---:|---:|---:|---:|
| 0.01 | 0.863 ± 0.002 | 0.873 ± 0.002 | 0.877 ± 0.004 |
| 0.05 | 0.893 ± 0.002 | 0.904 ± 0.002 | 0.900 ± 0.002 |
| 0.1 | 0.934 ± 0.005 | 0.942 ± 0.002 | 0.939 ± 0.002 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.
