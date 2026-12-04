# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 5 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## Qwen/Qwen2.5-3B

batch 1 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 188.7 ± 0.1 | 131.6 ± 0.1 | n/a | 11.11 ± 0.00 |
| lora | 238.0 ± 1.3 | 147.1 ± 0.2 | 3.4 ± 0.0 | 12.33 ± 0.00 |
| sparse_opt_d0.01 | n/a | n/a | n/a | n/a |
| sparse_dw_d0.01 | 200.4 ± 0.2 | 133.3 ± 0.1 | 2.7 ± 0.0 | 12.31 ± 0.00 |
| sparse_opt_d0.05 | n/a | n/a | n/a | n/a |
| sparse_dw_d0.05 | 216.4 ± 0.1 | 136.3 ± 0.0 | 7.1 ± 0.0 | 12.94 ± 0.00 |
| sparse_opt_d0.1 | n/a | n/a | n/a | n/a |
| sparse_dw_d0.1 | 237.9 ± 0.1 | 143.1 ± 0.1 | 13.5 ± 0.0 | 13.70 ± 0.00 |

| density | sparse_opt / masked | gap recovered | sparse_opt / dx_only | masked / dx_only | sparse_opt / dense_linears |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | n/a | n/a | n/a |
| 0.05 | n/a | n/a | n/a | n/a | n/a |
| 0.1 | n/a | n/a | n/a | n/a | n/a |

gap recovered = (masked - sparse_opt) / (masked - dx_only): the share of everything a sparse backward could save that the optimizer change alone already saves. sparse_opt / dx_only is what is left for a sparse W-pass. Ratios are paired within each repeat.

| density | sparse_dw / masked | gap recovered | sparse_dw / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.01 | n/a | n/a | n/a | n/a | n/a |
| 0.05 | n/a | n/a | n/a | n/a | n/a |
| 0.1 | n/a | n/a | n/a | n/a | n/a |

sparse_dw / dx_only is what is left after both changes (gathers, the tile optimizer, the tile dW). tile dW ms = matmul(sparse_dw) - matmul(dx_only), the batched tile matmuls. ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency. Their difference bounds what pooling and load balancing can still save per step.

| density | sparse_dw / lora | sparse_opt / lora | masked / lora |
|---:|---:|---:|---:|
| 0.01 | 0.842 ± 0.005 | n/a | n/a |
| 0.05 | 0.909 ± 0.005 | n/a | n/a |
| 0.1 | 0.999 ± 0.006 | n/a | n/a |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.

## Failed runs

- rep 1 Qwen/Qwen2.5-3B sparse_opt_d0.01 (exit 3)
- rep 1 Qwen/Qwen2.5-3B sparse_opt_d0.05 (exit 3)
- rep 1 Qwen/Qwen2.5-3B sparse_opt_d0.1 (exit 3)
- rep 2 Qwen/Qwen2.5-3B sparse_opt_d0.01 (exit 3)
- rep 2 Qwen/Qwen2.5-3B sparse_opt_d0.05 (exit 3)
- rep 2 Qwen/Qwen2.5-3B sparse_opt_d0.1 (exit 3)
- rep 3 Qwen/Qwen2.5-3B sparse_opt_d0.01 (exit 3)
- rep 3 Qwen/Qwen2.5-3B sparse_opt_d0.05 (exit 3)
- rep 3 Qwen/Qwen2.5-3B sparse_opt_d0.1 (exit 3)
- rep 4 Qwen/Qwen2.5-3B sparse_opt_d0.05 (exit 3)
- rep 4 Qwen/Qwen2.5-3B sparse_opt_d0.1 (exit 3)
- rep 4 Qwen/Qwen2.5-3B sparse_opt_d0.01 (exit 3)
- rep 5 Qwen/Qwen2.5-3B sparse_opt_d0.05 (exit 3)
- rep 5 Qwen/Qwen2.5-3B sparse_opt_d0.1 (exit 3)
- rep 5 Qwen/Qwen2.5-3B sparse_opt_d0.01 (exit 3)
