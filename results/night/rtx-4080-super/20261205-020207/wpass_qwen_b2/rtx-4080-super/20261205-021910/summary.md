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

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 200.1 ± 0.6 | 124.5 ± 0.2 | n/a | 10.96 ± 0.00 |
| lora | 250.4 ± 0.9 | 156.8 ± 9.2 | 3.0 ± 0.2 | 12.37 ± 0.00 |
| sparse_dw_fused_d0.01 | 205.4 ± 0.9 | 126.5 ± 0.5 | 1.5 ± 0.0 | 12.32 ± 0.00 |
| sparse_dw_model_d0.01 | 204.9 ± 2.6 | 126.9 ± 2.6 | 1.5 ± 0.0 | 12.32 ± 0.00 |
| sparse_dw_fused_d0.05 | 210.7 ± 0.5 | 129.2 ± 0.0 | 4.2 ± 0.0 | 12.65 ± 0.00 |
| sparse_dw_model_d0.05 | 208.6 ± 0.3 | 128.0 ± 0.1 | 4.2 ± 0.0 | 12.66 ± 0.00 |
| sparse_dw_fused_d0.1 | 215.5 ± 0.4 | 132.1 ± 0.1 | 6.4 ± 0.0 | 12.97 ± 0.00 |
| sparse_dw_model_d0.1 | 212.7 ± 0.4 | 130.0 ± 0.2 | 6.4 ± 0.0 | 12.97 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.026 ± 0.002 | 2.02 ± 0.49 | n/a |
| 0.05 | n/a | n/a | 1.053 ± 0.005 | 4.69 ± 0.14 | n/a |
| 0.1 | n/a | n/a | 1.077 ± 0.002 | 7.60 ± 0.13 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.024 ± 0.016 | 2.46 ± 2.59 | n/a |
| 0.05 | n/a | n/a | 1.042 ± 0.003 | 3.52 ± 0.21 | n/a |
| 0.1 | n/a | n/a | 1.063 ± 0.005 | 5.50 ± 0.11 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / sparse_dw_fused |
|---:|---:|
| 0.01 | 0.998 ± 0.017 |
| 0.05 | 0.990 ± 0.003 |
| 0.1 | 0.987 ± 0.003 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_fused / lora |
|---:|---:|---:|
| 0.01 | 0.818 ± 0.013 | 0.820 ± 0.002 |
| 0.05 | 0.833 ± 0.003 | 0.841 ± 0.004 |
| 0.1 | 0.849 ± 0.004 | 0.860 ± 0.002 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.
