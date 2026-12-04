# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 2 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## meta-llama/Llama-3.2-1B

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 157.2 ± 0.0 | 101.1 ± 0.0 | n/a | 8.09 ± 0.00 |
| dense_linears | 241.5 ± 0.0 | 140.1 ± 0.2 | 45.6 ± 0.1 | 12.44 ± 0.00 |
| lora | 184.2 ± 0.1 | 111.7 ± 0.0 | 1.7 ± 0.0 | 8.88 ± 0.00 |
| masked_d0.05 | 248.2 ± 0.2 | 140.1 ± 0.1 | 45.7 ± 0.1 | 12.44 ± 0.00 |
| sparse_opt_d0.05 | 200.5 ± 0.1 | 140.0 ± 0.0 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_d0.05 | 172.2 ± 0.3 | 104.1 ± 0.1 | 2.7 ± 0.0 | 9.09 ± 0.00 |

| density | sparse_opt / masked | gap recovered | sparse_opt / dx_only | masked / dx_only | sparse_opt / dense_linears |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.808 ± 0.000 | 52.4% ± 0.0 | 1.275 ± 0.001 | 1.579 ± 0.002 | 0.830 ± 0.000 |

gap recovered = (masked - sparse_opt) / (masked - dx_only): the share of everything a sparse backward could save that the optimizer change alone already saves. sparse_opt / dx_only is what is left for a sparse W-pass. Ratios are paired within each repeat.

| density | sparse_dw / masked | gap recovered | sparse_dw / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.694 ± 0.002 | 83.5% ± 0.3 | 1.095 ± 0.002 | 2.98 ± 0.08 | 1.95 ± 0.01 |

sparse_dw / dx_only is what is left after both changes (gathers, the tile optimizer, the tile dW). tile dW ms = matmul(sparse_dw) - matmul(dx_only), the batched tile matmuls. ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency. Their difference bounds what pooling and load balancing can still save per step.

| density | sparse_dw / lora | sparse_opt / lora | masked / lora |
|---:|---:|---:|---:|
| 0.05 | 0.935 ± 0.002 | 1.088 ± 0.000 | 1.347 ± 0.000 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.
