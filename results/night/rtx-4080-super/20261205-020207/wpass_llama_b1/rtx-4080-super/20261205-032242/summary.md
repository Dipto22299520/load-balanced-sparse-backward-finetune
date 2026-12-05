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
| dx_only | 99.2 ± 5.0 | 59.9 ± 2.6 | n/a | 5.20 ± 0.00 |
| lora | 119.9 ± 3.2 | 90.3 ± 9.4 | 2.9 ± 0.4 | 5.63 ± 0.00 |
| sparse_dw_fused_d0.01 | 104.0 ± 1.7 | 62.6 ± 1.3 | 1.2 ± 0.0 | 5.62 ± 0.00 |
| sparse_dw_layer_d0.01 | 108.0 ± 2.0 | 66.2 ± 1.7 | 1.3 ± 0.0 | 5.62 ± 0.00 |
| sparse_dw_model_d0.01 | 100.1 ± 8.3 | 60.3 ± 5.0 | 1.2 ± 0.1 | 5.62 ± 0.00 |
| sparse_dw_fused_d0.05 | 101.0 ± 10.6 | 60.9 ± 2.8 | 3.1 ± 0.1 | 5.85 ± 0.00 |
| sparse_dw_layer_d0.05 | 108.7 ± 2.5 | 66.3 ± 2.9 | 3.5 ± 0.2 | 5.85 ± 0.00 |
| sparse_dw_model_d0.05 | 110.2 ± 6.8 | 65.9 ± 3.8 | 3.5 ± 0.3 | 5.84 ± 0.00 |
| sparse_dw_fused_d0.1 | 104.3 ± 10.3 | 60.6 ± 4.3 | 5.7 ± 0.4 | 6.12 ± 0.00 |
| sparse_dw_layer_d0.1 | 113.3 ± 1.6 | 65.1 ± 0.6 | 6.0 ± 0.0 | 6.12 ± 0.00 |
| sparse_dw_model_d0.1 | 105.1 ± 7.3 | 59.4 ± 3.8 | 5.6 ± 0.4 | 6.12 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.051 ± 0.067 | 2.63 ± 3.00 | n/a |
| 0.05 | n/a | n/a | 1.021 ± 0.126 | 0.98 ± 4.16 | n/a |
| 0.1 | n/a | n/a | 1.055 ± 0.133 | 0.71 ± 5.46 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / masked | gap recovered | sparse_dw_layer / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.091 ± 0.061 | 6.27 ± 3.33 | n/a |
| 0.05 | n/a | n/a | 1.098 ± 0.071 | 6.38 ± 2.35 | n/a |
| 0.1 | n/a | n/a | 1.145 ± 0.071 | 5.20 ± 3.04 | n/a |

sparse_dw_layer / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_layer) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.012 ± 0.117 | 0.39 ± 6.73 | n/a |
| 0.05 | n/a | n/a | 1.112 ± 0.059 | 5.92 ± 3.30 | n/a |
| 0.1 | n/a | n/a | 1.062 ± 0.099 | -0.52 ± 4.53 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / sparse_dw_fused | sparse_dw_model / sparse_dw_fused | sparse_dw_model / sparse_dw_layer |
|---:|---:|---:|---:|
| 0.01 | 1.038 ± 0.013 | 0.961 ± 0.066 | 0.926 ± 0.063 |
| 0.05 | 1.087 ± 0.146 | 1.100 ± 0.120 | 1.015 ± 0.068 |
| 0.1 | 1.094 ± 0.103 | 1.019 ± 0.158 | 0.928 ± 0.069 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_layer / lora | sparse_dw_fused / lora |
|---:|---:|---:|---:|
| 0.01 | 0.835 ± 0.074 | 0.901 ± 0.024 | 0.868 ± 0.026 |
| 0.05 | 0.919 ± 0.032 | 0.907 ± 0.034 | 0.843 ± 0.086 |
| 0.1 | 0.877 ± 0.057 | 0.946 ± 0.038 | 0.872 ± 0.105 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.
