# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 64 | 20 timed steps | 3 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count. One launch per weight.
- `sparse_dw_model`: the whole W pass deferred to the end of backward: one grouped launch for every tile of the model (every linear's X and dY stay alive until then).
- tile optimizer write-back: grouped (grouped: one Triton launch for every weight; loop: one indexed copy per weight)
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## meta-llama/Llama-3.2-1B

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 156.0 ± 0.2 | 101.3 ± 0.5 | n/a | 8.09 ± 0.00 |
| sparse_dw_fused_d0.01 | 163.0 ± 3.6 | 102.1 ± 0.1 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_model_d0.01 | 165.2 ± 2.2 | 102.0 ± 0.1 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_fused_d0.05 | 166.0 ± 1.8 | 103.8 ± 0.1 | 2.6 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_model_d0.05 | 168.4 ± 2.1 | 104.2 ± 0.2 | 2.6 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_fused_d0.1 | 169.3 ± 0.4 | 106.6 ± 0.1 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| sparse_dw_model_d0.1 | 169.3 ± 1.4 | 105.0 ± 0.3 | 4.9 ± 0.0 | 9.36 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.045 ± 0.023 | 0.86 ± 0.55 | n/a |
| 0.05 | n/a | n/a | 1.064 ± 0.011 | 2.55 ± 0.47 | n/a |
| 0.1 | n/a | n/a | 1.085 ± 0.002 | 5.33 ± 0.60 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.059 ± 0.015 | 0.68 ± 0.61 | n/a |
| 0.05 | n/a | n/a | 1.080 ± 0.015 | 2.91 ± 0.65 | n/a |
| 0.1 | n/a | n/a | 1.086 ± 0.009 | 3.72 ± 0.56 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / sparse_dw_fused |
|---:|---:|
| 0.01 | 1.014 ± 0.030 |
| 0.05 | 1.015 ± 0.024 |
| 0.1 | 1.000 ± 0.007 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.
