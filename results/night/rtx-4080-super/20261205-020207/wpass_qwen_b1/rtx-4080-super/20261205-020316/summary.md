# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_layer, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 6 repeats, arm order rotated each repeat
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
| dx_only | 102.5 ± 0.6 | 62.4 ± 0.1 | n/a | 6.91 ± 0.00 |
| lora | 126.5 ± 0.1 | 73.7 ± 0.1 | 2.7 ± 0.0 | 7.67 ± 0.00 |
| sparse_dw_fused_d0.01 | 106.5 ± 0.5 | 64.4 ± 0.1 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_layer_d0.01 | 105.9 ± 0.5 | 63.0 ± 0.1 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_model_d0.01 | 105.2 ± 0.5 | 63.0 ± 0.0 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_fused_d0.05 | 110.5 ± 0.4 | 65.6 ± 0.0 | 4.2 ± 0.0 | 7.96 ± 0.00 |
| sparse_dw_layer_d0.05 | 110.2 ± 0.2 | 64.3 ± 0.0 | 4.2 ± 0.0 | 7.97 ± 0.00 |
| sparse_dw_model_d0.05 | 110.3 ± 2.5 | 64.5 ± 0.9 | 4.2 ± 0.0 | 7.96 ± 0.00 |
| sparse_dw_fused_d0.1 | 114.6 ± 0.3 | 66.8 ± 0.1 | 6.4 ± 0.0 | 8.29 ± 0.00 |
| sparse_dw_layer_d0.1 | 114.3 ± 0.6 | 65.7 ± 0.0 | 6.4 ± 0.0 | 8.28 ± 0.00 |
| sparse_dw_model_d0.1 | 112.9 ± 0.5 | 65.2 ± 0.0 | 6.4 ± 0.0 | 8.27 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.039 ± 0.005 | 1.91 ± 0.09 | n/a |
| 0.05 | n/a | n/a | 1.078 ± 0.010 | 3.11 ± 0.08 | n/a |
| 0.1 | n/a | n/a | 1.117 ± 0.009 | 4.38 ± 0.12 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / masked | gap recovered | sparse_dw_layer / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.033 ± 0.008 | 0.52 ± 0.06 | n/a |
| 0.05 | n/a | n/a | 1.075 ± 0.008 | 1.83 ± 0.08 | n/a |
| 0.1 | n/a | n/a | 1.115 ± 0.007 | 3.22 ± 0.08 | n/a |

sparse_dw_layer / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_layer) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.026 ± 0.007 | 0.52 ± 0.08 | n/a |
| 0.05 | n/a | n/a | 1.076 ± 0.020 | 2.07 ± 0.87 | n/a |
| 0.1 | n/a | n/a | 1.101 ± 0.006 | 2.79 ± 0.08 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / sparse_dw_fused | sparse_dw_model / sparse_dw_fused | sparse_dw_model / sparse_dw_layer |
|---:|---:|---:|---:|
| 0.01 | 0.994 ± 0.006 | 0.987 ± 0.006 | 0.993 ± 0.006 |
| 0.05 | 0.997 ± 0.004 | 0.998 ± 0.023 | 1.001 ± 0.023 |
| 0.1 | 0.998 ± 0.004 | 0.986 ± 0.004 | 0.988 ± 0.002 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_layer / lora | sparse_dw_fused / lora |
|---:|---:|---:|---:|
| 0.01 | 0.831 ± 0.003 | 0.837 ± 0.004 | 0.842 ± 0.004 |
| 0.05 | 0.872 ± 0.019 | 0.871 ± 0.002 | 0.874 ± 0.003 |
| 0.1 | 0.893 ± 0.004 | 0.904 ± 0.005 | 0.906 ± 0.003 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.
