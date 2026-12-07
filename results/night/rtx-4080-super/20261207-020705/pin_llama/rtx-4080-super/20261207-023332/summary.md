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
| dx_only | 155.8 ± 0.2 | 101.0 ± 0.1 | n/a | 8.09 ± 0.00 |
| lora | 182.4 ± 0.2 | 111.6 ± 0.0 | 1.7 ± 0.0 | 8.88 ± 0.00 |
| sparse_dw_fused_d0.01 | 157.9 ± 0.2 | 101.7 ± 0.1 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_model_d0.01 | 156.8 ± 0.1 | 101.5 ± 0.1 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_fused_d0.05 | 161.9 ± 0.3 | 103.7 ± 0.1 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_model_d0.05 | 160.6 ± 0.2 | 103.2 ± 0.1 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_fused_d0.1 | 166.6 ± 0.2 | 105.8 ± 0.1 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| sparse_dw_model_d0.1 | 164.5 ± 0.2 | 104.6 ± 0.0 | 4.9 ± 0.0 | 9.36 ± 0.00 |

| density | sparse_dw_fused / masked | gap recovered | sparse_dw_fused / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.013 ± 0.002 | 0.68 ± 0.06 | n/a |
| 0.05 | n/a | n/a | 1.039 ± 0.003 | 2.65 ± 0.11 | n/a |
| 0.1 | n/a | n/a | 1.069 ± 0.002 | 4.72 ± 0.06 | n/a |

sparse_dw_fused / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_fused) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / masked | gap recovered | sparse_dw_model / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | 1.007 ± 0.002 | 0.45 ± 0.07 | n/a |
| 0.05 | n/a | n/a | 1.031 ± 0.002 | 2.16 ± 0.10 | n/a |
| 0.1 | n/a | n/a | 1.056 ± 0.002 | 3.53 ± 0.09 | n/a |

sparse_dw_model / dx_only is what is left after both changes (the tile optimizer and the tile dW). tile dW ms = matmul(sparse_dw_model) - matmul(dx_only). ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency.

| density | sparse_dw_model / sparse_dw_fused |
|---:|---:|
| 0.01 | 0.993 ± 0.002 |
| 0.05 | 0.992 ± 0.001 |
| 0.1 | 0.987 ± 0.000 |

The sparse dW variants against each other, paired within each repeat. Below 1 is faster.

| density | sparse_dw_model / lora | sparse_dw_fused / lora |
|---:|---:|---:|
| 0.01 | 0.860 ± 0.001 | 0.866 ± 0.000 |
| 0.05 | 0.880 ± 0.002 | 0.888 ± 0.002 |
| 0.1 | 0.902 ± 0.002 | 0.914 ± 0.002 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.
