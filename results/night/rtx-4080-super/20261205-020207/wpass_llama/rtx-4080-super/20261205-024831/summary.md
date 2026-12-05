# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 5 repeats, arm order rotated each repeat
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
| dx_only | 158.8 ± 3.1 | 100.9 ± 0.2 | n/a | 8.09 ± 0.00 |
| dense_linears | 240.4 ± 0.2 | 139.8 ± 0.3 | 45.5 ± 0.1 | 12.44 ± 0.00 |
| lora | 184.2 ± 1.2 | 115.7 ± 9.0 | 1.8 ± 0.1 | 8.88 ± 0.00 |
| sparse_dw_fused_d0.005 | 164.4 ± 2.0 | 101.6 ± 0.3 | 1.0 ± 0.0 | 8.84 ± 0.00 |
| sparse_dw_model_d0.005 | 165.8 ± 1.6 | 101.2 ± 0.1 | 1.0 ± 0.0 | 8.84 ± 0.00 |
| sparse_dw_fused_d0.01 | 164.7 ± 1.9 | 101.9 ± 0.3 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_model_d0.01 | 167.1 ± 2.7 | 101.6 ± 0.1 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_fused_d0.02 | 164.0 ± 1.8 | 102.1 ± 0.2 | 1.7 ± 0.0 | 8.92 ± 0.00 |
| sparse_dw_model_d0.02 | 166.7 ± 2.5 | 102.0 ± 0.2 | 1.7 ± 0.0 | 8.92 ± 0.00 |
| sparse_dw_fused_d0.05 | 165.9 ± 1.5 | 104.1 ± 0.2 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_model_d0.05 | 166.5 ± 3.6 | 103.3 ± 0.3 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_fused_d0.1 | 169.6 ± 1.7 | 105.9 ± 0.2 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| sparse_dw_model_d0.1 | 167.5 ± 1.7 | 104.5 ± 0.3 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| sparse_dw_fused_d0.2 | 176.6 ± 0.3 | 109.7 ± 0.2 | 9.3 ± 0.0 | 9.92 ± 0.00 |
| sparse_dw_model_d0.2 | 175.2 ± 0.7 | 108.3 ± 0.2 | 9.3 ± 0.0 | 9.91 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.005 | n/a | n/a | 1.035 ± 0.016 | 0.73 ± 0.22 | 0.19 ± 0.00 |
| 0.01 | n/a | n/a | 1.037 ± 0.019 | 0.95 ± 0.42 | 0.39 ± 0.00 |
| 0.02 | n/a | n/a | 1.033 ± 0.026 | 1.21 ± 0.16 | 0.78 ± 0.00 |
| 0.05 | n/a | n/a | 1.045 ± 0.024 | 3.19 ± 0.24 | 1.95 ± 0.01 |
| 0.1 | n/a | n/a | 1.068 ± 0.016 | 4.95 ± 0.24 | 3.89 ± 0.02 |
| 0.2 | n/a | n/a | 1.112 ± 0.023 | 8.82 ± 0.19 | 7.78 ± 0.04 |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.005 | n/a | n/a | 1.044 ± 0.023 | 0.27 ± 0.30 | 0.19 ± 0.00 |
| 0.01 | n/a | n/a | 1.052 ± 0.018 | 0.64 ± 0.22 | 0.39 ± 0.00 |
| 0.02 | n/a | n/a | 1.050 ± 0.019 | 1.07 ± 0.23 | 0.78 ± 0.00 |
| 0.05 | n/a | n/a | 1.048 ± 0.038 | 2.42 ± 0.32 | 1.95 ± 0.01 |
| 0.1 | n/a | n/a | 1.055 ± 0.021 | 3.56 ± 0.33 | 3.89 ± 0.02 |
| 0.2 | n/a | n/a | 1.104 ± 0.022 | 7.42 ± 0.18 | 7.78 ± 0.04 |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / sparse_dw_fused |
|---:|---:|
| 0.005 | 1.009 ± 0.018 |
| 0.01 | 1.015 ± 0.024 |
| 0.02 | 1.016 ± 0.014 |
| 0.05 | 1.003 ± 0.023 |
| 0.1 | 0.988 ± 0.017 |
| 0.2 | 0.992 ± 0.003 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_fused / lora |
|---:|---:|---:|
| 0.005 | 0.900 ± 0.011 | 0.893 ± 0.012 |
| 0.01 | 0.907 ± 0.016 | 0.894 ± 0.008 |
| 0.02 | 0.905 ± 0.014 | 0.891 ± 0.013 |
| 0.05 | 0.904 ± 0.021 | 0.901 ± 0.010 |
| 0.1 | 0.909 ± 0.008 | 0.921 ± 0.010 |
| 0.2 | 0.951 ± 0.008 | 0.959 ± 0.008 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.
