# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 10 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## Qwen/Qwen2.5-1.5B

batch 1 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 106.9 ± 0.3 | 62.5 ± 0.0 | n/a | 6.91 ± 0.00 |
| dense_linears | 195.4 ± 0.4 | 88.9 ± 0.3 | 61.4 ± 0.5 | 12.43 ± 0.00 |
| lora | 191.4 ± 3.2 | 73.6 ± 0.1 | 2.7 ± 0.0 | 7.67 ± 0.00 |
| masked_d0.01 | 205.6 ± 0.3 | 88.9 ± 0.4 | 62.2 ± 1.0 | 12.43 ± 0.00 |
| sparse_opt_d0.01 | 138.0 ± 0.3 | 88.7 ± 0.1 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| sparse_dw_d0.01 | 133.3 ± 1.1 | 63.4 ± 0.1 | 1.5 ± 0.0 | 7.62 ± 0.00 |
| masked_d0.05 | 205.6 ± 0.4 | 88.7 ± 0.1 | 62.4 ± 0.5 | 12.43 ± 0.00 |
| sparse_opt_d0.05 | 142.1 ± 0.3 | 88.8 ± 0.1 | 4.2 ± 0.0 | 7.96 ± 0.00 |
| sparse_dw_d0.05 | 135.2 ± 1.1 | 65.1 ± 0.1 | 4.2 ± 0.0 | 7.96 ± 0.00 |
| masked_d0.1 | 205.5 ± 0.3 | 88.9 ± 0.4 | 61.9 ± 0.8 | 12.43 ± 0.00 |
| sparse_opt_d0.1 | 144.7 ± 0.2 | 88.8 ± 0.1 | 6.4 ± 0.0 | 8.27 ± 0.00 |
| sparse_dw_d0.1 | 137.5 ± 0.3 | 66.8 ± 0.1 | 6.4 ± 0.0 | 8.29 ± 0.00 |

| density | sparse_opt / masked | gap recovered | sparse_opt / dx_only | masked / dx_only | sparse_opt / dense_linears |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.671 ± 0.002 | 68.5% ± 0.3 | 1.291 ± 0.004 | 1.924 ± 0.007 | 0.706 ± 0.002 |
| 0.05 | 0.691 ± 0.002 | 64.3% ± 0.4 | 1.330 ± 0.005 | 1.924 ± 0.007 | 0.727 ± 0.002 |
| 0.1 | 0.704 ± 0.002 | 61.7% ± 0.3 | 1.354 ± 0.004 | 1.923 ± 0.007 | 0.740 ± 0.002 |

gap recovered = (masked - sparse_opt) / (masked - dx_only): the share of everything a sparse backward could save that the optimizer change alone already saves. sparse_opt / dx_only is what is left for a sparse W-pass. Ratios are paired within each repeat.

| density | sparse_dw / masked | gap recovered | sparse_dw / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.648 ± 0.006 | 73.3% ± 1.1 | 1.247 ± 0.010 | 0.94 ± 0.05 | 0.26 ± 0.00 |
| 0.05 | 0.658 ± 0.005 | 71.3% ± 1.1 | 1.265 ± 0.011 | 2.61 ± 0.07 | 1.32 ± 0.01 |
| 0.1 | 0.669 ± 0.002 | 68.9% ± 0.3 | 1.287 ± 0.004 | 4.36 ± 0.10 | 2.64 ± 0.03 |

sparse_dw / dx_only is what is left after both changes (gathers, the tile optimizer, the tile dW). tile dW ms = matmul(sparse_dw) - matmul(dx_only), the batched tile matmuls. ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency. Their difference bounds what pooling and load balancing can still save per step.

| density | sparse_dw / lora | sparse_opt / lora | masked / lora |
|---:|---:|---:|---:|
| 0.01 | 0.696 ± 0.015 | 0.721 ± 0.012 | 1.074 ± 0.018 |
| 0.05 | 0.706 ± 0.011 | 0.743 ± 0.012 | 1.074 ± 0.016 |
| 0.1 | 0.719 ± 0.011 | 0.756 ± 0.012 | 1.074 ± 0.017 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.
