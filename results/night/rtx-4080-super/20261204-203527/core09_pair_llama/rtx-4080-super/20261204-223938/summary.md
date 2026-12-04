# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_layer, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 2 repeats, arm order rotated each repeat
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
| dx_only | 157.0 ± 0.3 | 100.9 ± 0.0 | n/a | 8.09 ± 0.00 |
| dense_linears | 240.8 ± 0.5 | 140.1 ± 0.0 | 45.5 ± 0.0 | 12.44 ± 0.00 |
| lora | 183.5 ± 0.1 | 111.5 ± 0.3 | 1.7 ± 0.0 | 8.88 ± 0.00 |
| sparse_dw_fused_d0.05 | 162.9 ± 0.3 | 103.7 ± 0.1 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_layer_d0.05 | 163.9 ± 0.3 | 103.7 ± 0.0 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_model_d0.05 | 162.2 ± 0.4 | 103.0 ± 0.2 | 2.7 ± 0.0 | 9.09 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.05 | n/a | n/a | 1.037 ± 0.000 | 2.80 ± 0.15 | 1.96 ± 0.00 |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / masked | gap recovered | sparse_dw_layer / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.05 | n/a | n/a | 1.044 ± 0.004 | 2.79 ± 0.02 | 1.96 ± 0.00 |

sparse_dw_layer / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_layer) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.05 | n/a | n/a | 1.033 ± 0.000 | 2.12 ± 0.18 | 1.96 ± 0.00 |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_layer / sparse_dw_fused | sparse_dw_model / sparse_dw_fused | sparse_dw_model / sparse_dw_layer |
|---:|---:|---:|---:|
| 0.05 | 1.006 ± 0.004 | 0.996 ± 0.000 | 0.990 ± 0.004 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_layer / lora | sparse_dw_fused / lora |
|---:|---:|---:|---:|
| 0.05 | 0.884 ± 0.001 | 0.893 ± 0.002 | 0.888 ± 0.001 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.
