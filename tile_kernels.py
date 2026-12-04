"""
tile_kernels.py - fused tile weight-gradient kernel (Triton) for sparse_dw_fused.

    dW[r, c] = dY[:, rB:(r+1)B]^T . X[:, cB:(c+1)B]      for the active tiles (r, c) of one weight

sparse_dw's reference path (profile_step.tile_dw) first copies each active tile's X and dY slices
into new tensors (index_select), then runs one batched cuBLAS matmul on the copies. The night run on
the RTX 4080 Super showed that the copies cost more than the matmul (5.7 vs 3.3 ms per step at 5%),
and that the matmul on private copies is memory-bound: each tile reads its own T x B slice of X and
of dY, B/2 FLOP per byte, which caps it at ~41% of dense speed for B = 128.

This kernel reads the slices in place, straight from X and dY, so there are no copies. Tiles that
share a slice (same tile row or column) read the same addresses, so the GPU's L2 cache can serve
the repeat reads. Tiles are visited in row-major order so neighbours share dY slices.

Load balancing (split-K): a weight with few active tiles cannot fill the GPU (k_proj at 5% has 3
tiles of 128 x 128 on 80 SMs). The token dimension is then split into S chunks, each its own
program, and the S partial results are summed afterwards. S is picked to minimise the number of
waves per unit of work (choose_split). split=1 turns this off, to measure what it is worth.

Kernel configs (block shape, K step, warps, pipeline stages) are tuned on first use for each
(tile size, tokens, tile count) on the real inputs, with CUDA events, and cached for the process.
The tuner allocates nothing beyond the kernel's own output, so the Windows spill check is unaffected.

CPU: with TRITON_INTERPRET=1 (set before this module is imported) the kernel runs in Triton's
interpreter on CPU tensors, slowly. selftest.py uses that to check correctness without a GPU.
"""

import math
import os

import torch

try:
    import triton
    import triton.language as tl
except ImportError:                    # Windows: pip install "triton-windows<3.7" (for torch 2.10)
    triton = None
    tl = None

INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"


def _windows_bundled_cuda():
    """triton-windows ships ptxas and the CUDA headers in triton/backends/nvidia, but looks for them
    only under the interpreter's main site-packages. After `pip install --user` it misses them and
    every kernel fails to compile. Point CUDA_PATH at them, unless CUDA_PATH / CUDA_HOME is set."""
    if os.name != "nt" or triton is None or os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME"):
        return
    nv = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia")
    if os.path.exists(os.path.join(nv, "bin", "ptxas.exe")):
        os.environ["CUDA_PATH"] = nv
        try:
            from triton import windows_utils
            windows_utils.find_cuda.cache_clear()         # in case it already looked and failed
        except (ImportError, AttributeError):
            pass


_windows_bundled_cuda()
_PROBE = None


def available(device=None):
    """(ok, reason). The fused kernel needs Triton and a CUDA GPU (or the interpreter). On a GPU this
    compiles and runs one small kernel once per process, so a broken install fails here, clearly."""
    global _PROBE
    if triton is None:
        return False, ("Triton is not installed. Linux: it comes with PyTorch (pip install triton). "
                       "Windows: pip install \"triton-windows<3.7\" (matches torch 2.10).")
    if INTERPRET:
        return True, "Triton interpreter (CPU)"
    if not torch.cuda.is_available():
        return False, "no CUDA GPU (set TRITON_INTERPRET=1 to run the kernel on CPU, slowly)"
    if _PROBE is None:
        try:
            g = torch.Generator(device="cuda").manual_seed(0)
            x = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16, generator=g)
            gy = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16, generator=g)
            rows = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
            cols = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
            got = _launch(x, gy, rows, cols, torch.arange(2, device="cuda", dtype=torch.int32), 64, (64, 32, 4, 2), 1)
            ref = reference(x, gy, rows, cols, 64)
            err = ((got.float() - ref).abs().max() / ref.abs().max()).item()
            _PROBE = ((True, f"Triton {triton.__version__}") if err < 1e-2 else
                      (False, f"the test kernel gave wrong results (relative error {err:.1e})"))
        except Exception as ex:                                     # noqa: BLE001
            msg = f"compiling or running the test kernel failed: {type(ex).__name__}: {str(ex)[:400]}"
            if os.name == "nt":
                msg += (" | Windows: reinstall with pip install -U \"triton-windows<3.7\", or set CUDA_PATH to a "
                        "CUDA 12 toolkit")
            _PROBE = (False, msg)
    return _PROBE


if triton is not None:
    @triton.jit
    def _tile_dw_kernel(x_ptr, gy_ptr, out_ptr, rows_ptr, cols_ptr, order_ptr,
                        T, ld_x, ld_gy, t_chunk, n_tiles,
                        B: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                        EVEN_K: tl.constexpr, PARTIAL: tl.constexpr, FP32: tl.constexpr):
        """One program = one BM x BM block of one active tile, over one chunk of the tokens.
        grid = (active tiles x (B / BM)^2, splits)."""
        SUB: tl.constexpr = B // BM
        pid = tl.program_id(0)
        s = tl.program_id(1)
        tile = tl.load(order_ptr + pid // (SUB * SUB)).to(tl.int64)
        sub = pid % (SUB * SUB)
        r = tl.load(rows_ptr + tile).to(tl.int64)
        c = tl.load(cols_ptr + tile).to(tl.int64)
        om = (sub // SUB) * BM + tl.arange(0, BM)          # row inside the tile (output feature)
        on = (sub % SUB) * BM + tl.arange(0, BM)           # column inside the tile (input feature)
        ok = tl.arange(0, BK)
        k_lo = s * t_chunk
        k_hi = tl.minimum(k_lo + t_chunk, T)
        a_ptrs = gy_ptr + (k_lo + ok)[:, None].to(tl.int64) * ld_gy + (r * B + om)[None, :]   # (BK, BM) of dY
        b_ptrs = x_ptr + (k_lo + ok)[:, None].to(tl.int64) * ld_x + (c * B + on)[None, :]     # (BK, BM) of X
        acc = tl.zeros((BM, BM), dtype=tl.float32)
        for k in range(k_lo, k_hi, BK):
            if EVEN_K:
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs)
            else:
                live = (k + ok) < k_hi
                a = tl.load(a_ptrs, mask=live[:, None], other=0.0)
                b = tl.load(b_ptrs, mask=live[:, None], other=0.0)
            if FP32:
                acc += tl.dot(tl.trans(a), b, input_precision="ieee")
            else:
                acc += tl.dot(tl.trans(a), b)
            a_ptrs += BK * ld_gy
            b_ptrs += BK * ld_x
        o_ptrs = out_ptr + (s * n_tiles + tile) * (B * B) + om[:, None] * B + on[None, :]
        if PARTIAL:
            tl.store(o_ptrs, acc)
        else:
            tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty))


# (BM, BK, num_warps, num_stages). BM x BM is one program's output block; B must be a multiple of BM.
CONFIGS = [(128, 32, 8, 4), (128, 32, 4, 4), (128, 64, 8, 3), (128, 32, 8, 3), (128, 64, 4, 3),
           (64, 32, 4, 4), (64, 64, 4, 3), (64, 32, 2, 4), (64, 64, 4, 4),
           (32, 32, 2, 4), (32, 64, 2, 3)]
_TUNED = {}          # key -> {"cfg": (BM, BK, warps, stages), "split": S, "ms": best, "tried": n}
_SMS = {}


def _sms(device):
    if device.type != "cuda":
        return 80
    i = device.index if device.index is not None else torch.cuda.current_device()
    if i not in _SMS:
        _SMS[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _SMS[i]


def choose_split(n_prog, T, slots, min_chunk=128, max_split=16):
    """Number of token chunks S. Cost model: a program over all T tokens takes one unit, a wave holds
    `slots` programs, so S chunks take ceil(n_prog * S / slots) waves of 1/S units each, plus 0.1 for
    the extra reduction. Each chunk keeps >= min_chunk tokens. Ties go to the smaller S."""
    smax = max(1, min(max_split, T // min_chunk))
    best, best_cost = 1, math.ceil(n_prog / slots)
    for S in range(2, smax + 1):
        cost = math.ceil(n_prog * S / slots) / S + 0.1
        if cost < best_cost - 1e-9:
            best, best_cost = S, cost
    return best


def _slots(sms, BM):
    return sms * {128: 1, 64: 2, 32: 4}.get(BM, 1)        # rough resident programs per SM


def _launch(x2, gy2, rows, cols, order, B, cfg, S):
    BM, BK, warps, stages = cfg
    T, n = x2.shape[0], rows.numel()
    t_chunk = -(-T // S)
    t_chunk = -(-t_chunk // BK) * BK                        # whole K steps per chunk
    S = -(-T // t_chunk)
    even = T % BK == 0
    fp32 = x2.dtype == torch.float32
    if S == 1:
        out = torch.empty(n, B, B, device=x2.device, dtype=x2.dtype)
    else:
        out = torch.empty(S, n, B, B, device=x2.device, dtype=torch.float32)
    grid = (n * (B // BM) ** 2, S)
    _tile_dw_kernel[grid](x2, gy2, out, rows, cols, order, T, x2.stride(0), gy2.stride(0), t_chunk, n,
                          B=B, BM=BM, BK=BK, EVEN_K=even, PARTIAL=S > 1, FP32=fp32,
                          num_warps=warps, num_stages=stages)
    if S > 1:
        out = out.sum(0).to(x2.dtype)
    return out


def _candidates(B, T, n, sms, split):
    """(config, splits) pairs to time. Blocks of B or B/2 (at most 4 programs per tile). With
    split="auto": no split, the cost model's split and half of it, so the tuner can also refuse to split."""
    out = []
    for cfg in CONFIGS:
        BM = cfg[0]
        if B % BM or BM > B or 2 * BM < B or (cfg[1] > T and T >= 16):
            continue
        n_prog = n * (B // BM) ** 2
        if split == "auto":
            s = choose_split(n_prog, T, _slots(sms, BM))
            out += [(cfg, S) for S in sorted({1, s, max(1, s // 2)})]
        else:
            out.append((cfg, int(split)))
    return out


def _time(fn, reps=5):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = float("inf")
    for _ in range(reps):
        s.record()
        fn()
        e.record()
        e.synchronize()
        best = min(best, s.elapsed_time(e))
    return best


def _tune(key, x2, gy2, rows, cols, order, B, split):
    T, n = x2.shape[0], rows.numel()
    cands = _candidates(B, T, n, _sms(x2.device), split)
    if not cands:
        raise ValueError(f"no kernel config fits tile size {B}")
    if not x2.is_cuda:                       # interpreter: no timing, first config that fits
        _TUNED[key] = {"cfg": cands[0][0], "split": cands[0][1], "ms": None, "tried": 0}
        return _TUNED[key]
    best = None
    for cfg, S in cands:
        try:
            _launch(x2, gy2, rows, cols, order, B, cfg, S)          # compile + warm up
            ms = _time(lambda: _launch(x2, gy2, rows, cols, order, B, cfg, S))
        except Exception as ex:                                    # e.g. out of shared memory
            if "out of resource" in str(ex).lower() or "OutOfResources" in type(ex).__name__:
                continue
            raise
        if best is None or ms < best["ms"]:
            best = {"cfg": cfg, "split": S, "ms": ms}
    if best is None:
        raise RuntimeError(f"no kernel config ran for tile size {B} on this GPU")
    best["tried"] = len(cands)
    _TUNED[key] = best
    return best


def row_major_order(rows, cols, n_col_blocks):
    """Visit tiles row by row, so consecutive programs share dY slices (and stay close in X)."""
    return torch.argsort(rows * n_col_blocks + cols).to(torch.int32)


def tile_dw_fused(x2, gy2, rows, cols, B, order=None, split="auto"):
    """Same result as profile_step.tile_dw: a (k, B, B) tensor of the active dW tiles, in the order of
    rows / cols. x2: (tokens, in), gy2: (tokens, out), both with unit stride in the feature dimension.
    order: visiting order (int32 indices into rows / cols); default row-major. split: "auto" (tuned,
    may split the tokens) or a fixed number of token chunks (1 = no load balancing)."""
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    if gy2.stride(-1) != 1:
        gy2 = gy2.contiguous()
    T = x2.shape[0]
    if T * max(x2.stride(0), gy2.stride(0)) >= 2**31:
        raise ValueError("tensor too large for the kernel's 32-bit row offsets")
    if rows.dtype != torch.int32:
        rows, cols = rows.to(torch.int32), cols.to(torch.int32)
    if order is None:
        order = row_major_order(rows, cols, x2.shape[1] // B)
    key = (x2.device, x2.dtype, B, T, rows.numel(), split)
    t = _TUNED.get(key) or _tune(key, x2, gy2, rows, cols, order, B, split)
    return _launch(x2, gy2, rows, cols, order, B, t["cfg"], t["split"])


def reference(x2, gy2, rows, cols, B):
    """fp32 tile dW by plain indexing, for checks."""
    T = x2.shape[0]
    xg = x2.float().reshape(T, -1, B)[:, cols.long()]          # (T, k, B)
    gg = gy2.float().reshape(T, -1, B)[:, rows.long()]
    return torch.einsum("tkm,tkn->kmn", gg, xg)


def self_check(device="cuda", dtypes=(torch.bfloat16,)):
    """Compare tile_dw_fused with `reference` on cases that cover the kernel's branches: token counts
    that are not a multiple of the K step (masked loads), split-K (partial sums), tile sizes 32-256
    (one or several programs per tile) and a shuffled visiting order. Raises AssertionError."""
    big = device != "cpu"
    cases = [  # tokens, in, out, B, active tiles, splits to try
        (2048 if big else 256, 2048 if big else 256, 512 if big else 256, 128, 3, (1, "auto", 4)),
        (1000 if big else 200, 256, 512, 64, 20, (1, "auto", 3)),
        (512 if big else 128, 1024, 1024, 128, 40, (1, "auto")),
        (256 if big else 64, 512, 512, 256, 2, (1, 2)),
        (96, 128, 64, 32, 6, (1, 2)),
    ]
    g = torch.Generator().manual_seed(0)
    worst, n = 0.0, 0
    for dtype in dtypes:
        tol = 1e-5 if dtype == torch.float32 else 1e-2
        for T, I, O, B, k, splits in cases:
            x = torch.randn(T, I, generator=g).to(device=device, dtype=dtype)
            gy = torch.randn(T, O, generator=g).to(device=device, dtype=dtype)
            ti = I // B
            idx = torch.randperm((O // B) * ti, generator=g)[:k].to(device)
            rows, cols = idx // ti, idx % ti
            ref = reference(x, gy, rows, cols, B)
            for split in splits:
                for order in (None, torch.randperm(k, generator=g).to(device=device, dtype=torch.int32)):
                    got = tile_dw_fused(x, gy, rows, cols, B, order=order, split=split)
                    assert got.shape == (k, B, B) and got.dtype == dtype, f"shape {tuple(got.shape)} {got.dtype}"
                    err = ((got.float() - ref).abs().max() / ref.abs().max()).item()
                    assert err < tol, (f"{dtype} T={T} in={I} out={O} B={B} k={k} split={split}: "
                                       f"relative error {err:.2e} (limit {tol})")
                    worst, n = max(worst, err), n + 1
    return {"device": device, "dtypes": [str(d).split(".")[-1] for d in dtypes], "checks": n,
            "max_rel_err": float(f"{worst:.2e}")}


def tuned_summary():
    """What the tuner picked, for the result files: one entry per (tile size, tokens, tile count)."""
    return [{"block": k[2], "tokens": k[3], "tiles": k[4], "split_mode": str(k[5]), "BM": v["cfg"][0],
             "BK": v["cfg"][1], "warps": v["cfg"][2], "stages": v["cfg"][3], "split": v["split"],
             "ms": None if v["ms"] is None else round(v["ms"], 4), "candidates": v["tried"]}
            for k, v in sorted(_TUNED.items(), key=lambda kv: (kv[0][2], kv[0][3], kv[0][4]))]
