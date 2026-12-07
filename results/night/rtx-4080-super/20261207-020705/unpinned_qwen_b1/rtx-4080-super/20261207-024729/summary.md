# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw_fused, sparse_dw_model) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 4 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- `sparse_dw_fused`: sparse_dw with the fused Triton kernel: tiles read in place (no gathered copies), split-K load balancing for weights with few tiles, configs tuned per tile count. One launch per weight.
- `sparse_dw_model`: the whole W pass deferred to the end of backward: one grouped launch for every tile of the model (every linear's X and dY stay alive until then).
- tile optimizer write-back: grouped (grouped: one Triton launch for every weight; loop: one indexed copy per weight)
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## Qwen/Qwen2.5-1.5B

batch 1 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 106.6 ± 0.4 | 62.5 ± 0.0 | n/a | 6.91 ± 0.00 |
| lora | 190.4 ± 1.2 | 73.5 ± 0.0 | 2.7 ± 0.0 | 7.67 ± 0.00 |
| sparse_dw_fused_d0.05 | 122.2 ± 1.3 | 65.5 ± 0.1 | 4.2 ± 0.0 | 7.96 ± 0.00 |
| sparse_dw_model_d0.05 | 118.9 ± 0.2 | 64.1 ± 0.1 | 4.2 ± 0.0 | 7.96 ± 0.00 |
| sparse_dw_fused_d0.1 | 124.5 ± 0.1 | 66.8 ± 0.1 | 6.4 ± 0.0 | 8.29 ± 0.00 |
| sparse_dw_model_d0.1 | 122.9 ± 0.4 | 65.2 ± 0.1 | 6.4 ± 0.0 | 8.27 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.05 | n/a | n/a | 1.147 ± 0.010 | 3.04 ± 0.09 | n/a |
| 0.1 | n/a | n/a | 1.168 ± 0.004 | 4.32 ± 0.07 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.05 | n/a | n/a | 1.116 ± 0.005 | 1.64 ± 0.11 | n/a |
| 0.1 | n/a | n/a | 1.153 ± 0.005 | 2.73 ± 0.09 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / sparse_dw_fused |
|---:|---:|
| 0.05 | 0.973 ± 0.010 |
| 0.1 | 0.987 ± 0.003 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_fused / lora |
|---:|---:|---:|
| 0.05 | 0.624 ± 0.004 | 0.642 ± 0.010 |
| 0.1 | 0.646 ± 0.005 | 0.654 ± 0.004 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.
