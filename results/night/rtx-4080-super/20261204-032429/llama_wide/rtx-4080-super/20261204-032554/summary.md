# Tile-sparse optimizer (sparse_opt) and sparse dW (sparse_dw) vs masked FT

- GPU: **NVIDIA GeForce RTX 4080 SUPER** | seq 1024 | tile 128 | 20 timed steps | 10 repeats, arm order rotated each repeat
- `masked`: dense dW, mask hook, dense AdamW over every decoder linear weight (today's sparse FT)
- `sparse_opt`: same tiles, bit-identical update, but AdamW state and update only for the active tiles and no mask hook. The dense dW is still computed.
- `sparse_dw`: sparse_opt without the dense dW. Backward computes dX plus only the active dW tiles, one batched cuBLAS matmul per weight (no pooling across weights, no load balancing).
- mean ± std across repeats; matmul ms is profiled GPU kernel time

## meta-llama/Llama-3.2-1B

batch 2 x seq 1024

| arm | step ms | matmul ms | optimizer ms | peak GiB |
|---|---:|---:|---:|---:|
| dx_only | 157.2 ± 0.1 | 101.2 ± 0.2 | n/a | 8.09 ± 0.00 |
| dense_linears | 241.3 ± 0.2 | 140.2 ± 0.1 | 45.6 ± 0.1 | 12.44 ± 0.00 |
| full | 268.8 ± 0.2 | 150.4 ± 0.2 | 57.9 ± 0.1 | 13.70 ± 0.00 |
| lora | 184.2 ± 0.3 | 111.8 ± 0.1 | 1.7 ± 0.0 | 8.88 ± 0.00 |
| masked_d0.005 | 247.9 ± 0.2 | 140.2 ± 0.3 | 45.7 ± 0.1 | 12.44 ± 0.00 |
| sparse_opt_d0.005 | 198.3 ± 0.1 | 140.2 ± 0.1 | 1.0 ± 0.0 | 8.84 ± 0.00 |
| sparse_dw_d0.005 | 160.9 ± 0.2 | 102.5 ± 2.3 | 1.0 ± 0.0 | 8.84 ± 0.00 |
| masked_d0.01 | 248.4 ± 1.6 | 140.8 ± 2.2 | 46.1 ± 1.1 | 12.44 ± 0.00 |
| sparse_opt_d0.01 | 198.5 ± 0.2 | 140.1 ± 0.2 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| sparse_dw_d0.01 | 162.4 ± 0.2 | 102.1 ± 0.1 | 1.0 ± 0.0 | 8.87 ± 0.00 |
| masked_d0.02 | 248.3 ± 1.0 | 140.5 ± 1.3 | 45.8 ± 0.4 | 12.44 ± 0.00 |
| sparse_opt_d0.02 | 199.1 ± 0.3 | 140.1 ± 0.1 | 1.7 ± 0.0 | 8.92 ± 0.00 |
| sparse_dw_d0.02 | 164.2 ± 0.4 | 102.1 ± 0.1 | 1.7 ± 0.0 | 8.92 ± 0.00 |
| masked_d0.05 | 247.9 ± 0.3 | 140.1 ± 0.2 | 45.7 ± 0.1 | 12.44 ± 0.00 |
| sparse_opt_d0.05 | 200.1 ± 0.2 | 140.1 ± 0.1 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| sparse_dw_d0.05 | 172.1 ± 0.3 | 104.1 ± 0.1 | 2.7 ± 0.0 | 9.09 ± 0.00 |
| masked_d0.1 | 248.1 ± 0.2 | 140.2 ± 0.2 | 45.8 ± 0.0 | 12.44 ± 0.00 |
| sparse_opt_d0.1 | 203.0 ± 0.3 | 140.1 ± 0.1 | 4.9 ± 0.0 | 9.37 ± 0.00 |
| sparse_dw_d0.1 | 185.9 ± 0.2 | 110.9 ± 0.1 | 4.9 ± 0.0 | 9.36 ± 0.00 |
| masked_d0.2 | 248.0 ± 0.2 | 140.4 ± 0.9 | 45.8 ± 0.1 | 12.44 ± 0.00 |
| sparse_opt_d0.2 | 208.8 ± 0.1 | 140.1 ± 0.1 | 9.3 ± 0.0 | 9.92 ± 0.00 |
| sparse_dw_d0.2 | 211.5 ± 0.1 | 120.4 ± 0.1 | 9.3 ± 0.0 | 9.92 ± 0.00 |

| density | sparse_opt / masked | gap recovered | sparse_opt / dx_only | masked / dx_only | sparse_opt / dense_linears |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 0.800 ± 0.001 | 54.7% ± 0.1 | 1.261 ± 0.001 | 1.577 ± 0.002 | 0.822 ± 0.001 |
| 0.01 | 0.799 ± 0.005 | 54.8% ± 0.6 | 1.262 ± 0.002 | 1.580 ± 0.011 | 0.822 ± 0.001 |
| 0.02 | 0.802 ± 0.004 | 54.0% ± 0.8 | 1.266 ± 0.002 | 1.579 ± 0.007 | 0.825 ± 0.001 |
| 0.05 | 0.807 ± 0.001 | 52.7% ± 0.2 | 1.273 ± 0.001 | 1.577 ± 0.001 | 0.829 ± 0.001 |
| 0.1 | 0.818 ± 0.001 | 49.6% ± 0.2 | 1.291 ± 0.001 | 1.578 ± 0.001 | 0.841 ± 0.001 |
| 0.2 | 0.842 ± 0.001 | 43.2% ± 0.2 | 1.328 ± 0.001 | 1.578 ± 0.001 | 0.865 ± 0.001 |

gap recovered = (masked - sparse_opt) / (masked - dx_only): the share of everything a sparse backward could save that the optimizer change alone already saves. sparse_opt / dx_only is what is left for a sparse W-pass. Ratios are paired within each repeat.

| density | sparse_dw / masked | gap recovered | sparse_dw / dx_only | tile dW ms | ideal tile dW ms |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 0.649 ± 0.001 | 95.9% ± 0.3 | 1.024 ± 0.002 | 1.35 ± 2.03 | 0.19 ± 0.00 |
| 0.01 | 0.654 ± 0.005 | 94.3% ± 0.3 | 1.033 ± 0.001 | 0.94 ± 0.16 | 0.39 ± 0.00 |
| 0.02 | 0.661 ± 0.004 | 92.4% ± 0.4 | 1.044 ± 0.002 | 0.94 ± 0.29 | 0.78 ± 0.00 |
| 0.05 | 0.694 ± 0.001 | 83.6% ± 0.2 | 1.095 ± 0.001 | 2.95 ± 0.26 | 1.95 ± 0.01 |
| 0.1 | 0.749 ± 0.001 | 68.5% ± 0.2 | 1.182 ± 0.002 | 9.72 ± 0.25 | 3.90 ± 0.02 |
| 0.2 | 0.853 ± 0.001 | 40.2% ± 0.2 | 1.345 ± 0.001 | 19.19 ± 0.26 | 7.80 ± 0.04 |

sparse_dw / dx_only is what is left after both changes (gathers, the tile optimizer, the tile dW). tile dW ms = matmul(sparse_dw) - matmul(dx_only), the batched tile matmuls. ideal tile dW ms = density x (matmul(dense_linears) - matmul(dx_only)), the same work at dense matmul efficiency. Their difference bounds what pooling and load balancing can still save per step.

| density | sparse_dw / lora | sparse_opt / lora | masked / lora |
|---:|---:|---:|---:|
| 0.005 | 0.874 ± 0.002 | 1.077 ± 0.002 | 1.346 ± 0.002 |
| 0.01 | 0.882 ± 0.001 | 1.077 ± 0.002 | 1.349 ± 0.011 |
| 0.02 | 0.891 ± 0.001 | 1.081 ± 0.001 | 1.348 ± 0.008 |
| 0.05 | 0.934 ± 0.001 | 1.086 ± 0.001 | 1.346 ± 0.002 |
| 0.1 | 1.009 ± 0.001 | 1.102 ± 0.001 | 1.347 ± 0.002 |
| 0.2 | 1.148 ± 0.002 | 1.134 ± 0.002 | 1.347 ± 0.002 |

LoRA r=16 on every linear (the speed target), paired within each repeat. Below 1 is faster.
