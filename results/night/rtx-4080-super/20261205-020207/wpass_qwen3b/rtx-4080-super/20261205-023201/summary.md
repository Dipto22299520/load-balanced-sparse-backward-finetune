# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 4 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count. One launch per weight.
- `sparse_dw_model`: the whole W pass deferred to the end of backward: one grouped launch for every tile of the model (every linear's X and dY stay alive until then).
- tile optimizer write-back: grouped (grouped: one Triton launch for every weight; loop: one indexed copy per weight)
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## Qwen/Qwen2.5-3B

batch 1 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 192.6 ± 2.0 | 131.6 ± 0.3 | n/a | 11.11 ± 0.00 |
| lora | 235.8 ± 1.6 | 241.6 ± 4.6 | 5.8 ± 0.4 | 12.33 ± 0.00 |
| sparse_dw_fused_d0.01 | 194.6 ± 0.6 | 145.7 ± 3.8 | 3.1 ± 0.1 | 12.31 ± 0.00 |
| sparse_dw_model_d0.01 | 196.9 ± 2.1 | 137.5 ± 1.4 | 2.8 ± 0.0 | 12.31 ± 0.00 |
| sparse_dw_fused_d0.05 | 201.9 ± 0.5 | 145.9 ± 6.3 | 7.6 ± 0.3 | 12.94 ± 0.00 |
| sparse_dw_model_d0.05 | 200.3 ± 0.9 | 136.5 ± 1.3 | 7.2 ± 0.1 | 12.94 ± 0.00 |
| sparse_dw_fused_d0.1 | 212.6 ± 2.2 | 150.0 ± 7.5 | 15.1 ± 0.7 | 13.71 ± 0.00 |
| sparse_dw_model_d0.1 | 209.7 ± 0.7 | 140.3 ± 2.2 | 13.8 ± 0.3 | 13.69 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.010 ± 0.011 | 14.10 ± 3.96 | n/a |
| 0.05 | n/a | n/a | 1.048 ± 0.012 | 14.28 ± 6.08 | n/a |
| 0.1 | n/a | n/a | 1.104 ± 0.018 | 18.33 ± 7.37 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.023 ± 0.014 | 5.84 ± 1.52 | n/a |
| 0.05 | n/a | n/a | 1.040 ± 0.009 | 4.86 ± 1.22 | n/a |
| 0.1 | n/a | n/a | 1.089 ± 0.013 | 8.68 ± 2.35 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / sparse_dw_fused |
|---:|---:|
| 0.01 | 1.012 ± 0.013 |
| 0.05 | 0.992 ± 0.006 |
| 0.1 | 0.987 ± 0.008 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_fused / lora |
|---:|---:|---:|
| 0.01 | 0.835 ± 0.013 | 0.825 ± 0.006 |
| 0.05 | 0.850 ± 0.005 | 0.856 ± 0.005 |
| 0.1 | 0.889 ± 0.004 | 0.902 ± 0.009 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.
