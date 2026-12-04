"""
tile_kernels.py - tile weight-gradient kernels (Triton) for sparse_dw_fused, sparse_dw_layer and
sparse_dw_model.

    dW[r, c] = dY[:, rB:(r+1)B]^T . X[:, cB:(c+1)B]      for the active tiles (r, c) of a weight

sparse_dw's reference path (profile_step.tile_dw) first copies each active tile's X and dY slices
into new tensors (index_select), then runs one batched cuBLAS matmul on the copies. The night run on
the RTX 4080 Super showed that the copies cost more than the matmul (5.7 vs 3.3 ms per step at 5%),
and that the matmul on private copies is memory-bound: each tile reads its own T x B slice of X and
of dY, B/2 FLOP per byte, which caps it at ~41% of dense speed for B = 128.

These kernels read the slices in place, straight from X and dY, so there are no copies. Tiles that
share a slice (same tile row or column) read the same addresses, so the GPU's L2 cache can serve
the repeat reads. Tiles are visited in row-major order so neighbours share dY slices.

Two entry points:
  tile_dw_fused   one weight per launch (sparse_dw_fused). The fused kernel run showed that at low
                  density this is launch-bound: ~112 launches per backward on Llama-3.2-1B.
  TileGroup       many weights per launch (sparse_dw_layer: one decoder layer; sparse_dw_model: the
                  whole backward). The kernel reads each weight's X / dY address and row stride from
                  a small table, so the weights' tensors stay where they are. The result is one flat
                  (tiles, B, B) tensor. TileGroup.scatter does the optimizer's write-back (each
                  weight's updated tiles into the weight) for every weight in one launch.

The grouped call is built to cost little CPU time: with check=False (the training path) it skips
the input checks, the row strides are fixed at construction, and the address table goes through a
ring of pinned buffers (one numpy fill and one non-blocking copy: no allocation, no synchronisation
in steady state).

Load balancing (split-K): when there are too few tiles to fill the GPU (k_proj at 5% has 3 tiles of
128 x 128 on 80 SMs), the token dimension is split into S chunks, each its own program, and the S
partial results are summed afterwards. S is picked to minimise the number of waves per unit of work
(choose_split). split=1 turns this off, to measure what it is worth.

Kernel configs (block shape, K step, warps, pipeline stages, split) are tuned on first use for each
(kernel, tile size, tokens, tile count, weight count) on the real inputs. The tuner ranks them by GPU
time: 10 launches queued back to back behind a short GPU sleep, so CPU launch gaps do not count
(most training steps here are GPU-bound). Results are kept for the process and saved to
~/.cache/tile_kernels/tuned.json (TILE_KERNELS_CACHE=<file> to move it, =off to disable), so later
runs use the same configs instead of re-tuning from scratch.
The tuner allocates nothing beyond the kernel's own output, so the Windows spill check is unaffected.

CPU: with TRITON_INTERPRET=1 (set before this module is imported) the kernels run in Triton's
interpreter on CPU tensors, slowly. selftest.py uses that to check correctness without a GPU.
"""

import json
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
CACHE_VERSION = 2                      # bump when a kernel changes, so saved configs are tuned again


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
_PROBE = {}


def available(group=False):
    """(ok, reason). The kernels need Triton and a CUDA GPU (or the interpreter). On a GPU this
    compiles and runs the per-weight kernel (and with group=True also the grouped kernel) once per
    process on small inputs, so a broken install fails here, clearly."""
    if triton is None:
        return False, ("Triton is not installed. Linux: it comes with PyTorch (pip install triton). "
                       "Windows: pip install \"triton-windows<3.7\" (matches torch 2.10).")
    if INTERPRET:
        return True, "Triton interpreter (CPU)"
    if not torch.cuda.is_available():
        return False, "no CUDA GPU (set TRITON_INTERPRET=1 to run the kernel on CPU, slowly)"
    for kind in ("weight", "group") if group else ("weight",):
        if kind not in _PROBE:
            _PROBE[kind] = _probe(kind)
        if not _PROBE[kind][0]:
            return _PROBE[kind]
    return True, f"Triton {triton.__version__}"


def _probe(kind):
    try:
        g = torch.Generator(device="cuda").manual_seed(0)
        x = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16, generator=g)
        gy = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16, generator=g)
        rows = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
        cols = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
        ref = reference(x, gy, rows, cols, 64)
        if kind == "weight":
            got = _launch(x, gy, rows, cols, torch.arange(2, device="cuda", dtype=torch.int32), 64, (64, 32, 4, 2), 1)
        else:
            grp = TileGroup([(rows, cols, 128, 128), (rows[:1], cols[:1], 128, 128)], 64)
            got = grp._run(x, 64, x.dtype, (64, 32, 4, 2), 1, grp._meta([x, x], [gy, gy], True))[:2]
            W = torch.zeros(128, 128, device="cuda", dtype=torch.bfloat16)     # and the write-back kernel
            src = torch.randn(2, 64, 64, device="cuda", dtype=torch.bfloat16, generator=g)
            TileGroup([(rows, cols, 128, 128)], 64, weights=[W], sources=[src]).scatter()
            if not torch.equal(W.view(2, 64, 2, 64)[rows.long(), :, cols.long(), :], src):
                return False, "the write-back (scatter) test kernel gave wrong results"
        err = ((got.float() - ref).abs().max() / ref.abs().max()).item()
        if err < 1e-2:
            return True, f"Triton {triton.__version__}"
        return False, f"the {kind} test kernel gave wrong results (relative error {err:.1e})"
    except Exception as ex:                                     # noqa: BLE001
        msg = f"compiling or running the {kind} test kernel failed: {type(ex).__name__}: {str(ex)[:400]}"
        if os.name == "nt":
            msg += (" | Windows: reinstall with pip install -U \"triton-windows<3.7\", or set CUDA_PATH to a "
                    "CUDA 12 toolkit")
        return False, msg


if triton is not None:
    @triton.jit
    def _tile_acc(x_ptr, gy_ptr, ld_x, ld_gy, r, c, sub, k_lo, k_hi,
                  B: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, EVEN_K: tl.constexpr, FP32: tl.constexpr):
        """fp32 BM x BM block `sub` of tile (r, c), over tokens k_lo..k_hi."""
        SUB: tl.constexpr = B // BM
        om = (sub // SUB) * BM + tl.arange(0, BM)          # row inside the tile (output feature)
        on = (sub % SUB) * BM + tl.arange(0, BM)           # column inside the tile (input feature)
        ok = tl.arange(0, BK)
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
        return acc

    @triton.jit
    def _tile_store(out_ptr, acc, s, n_tiles, tile, sub, B: tl.constexpr, BM: tl.constexpr, PARTIAL: tl.constexpr):
        SUB: tl.constexpr = B // BM
        om = (sub // SUB) * BM + tl.arange(0, BM)
        on = (sub % SUB) * BM + tl.arange(0, BM)
        o_ptrs = out_ptr + (s * n_tiles + tile) * (B * B) + om[:, None] * B + on[None, :]
        if PARTIAL:
            tl.store(o_ptrs, acc)
        else:
            tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty))

    @triton.jit
    def _tile_dw_kernel(x_ptr, gy_ptr, out_ptr, rows_ptr, cols_ptr, order_ptr,
                        T, ld_x, ld_gy, t_chunk, n_tiles,
                        B: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                        EVEN_K: tl.constexpr, PARTIAL: tl.constexpr, FP32: tl.constexpr):
        """One weight. One program = one BM x BM block of one active tile, over one chunk of the tokens.
        grid = (active tiles x (B / BM)^2, splits)."""
        SUB: tl.constexpr = B // BM
        pid = tl.program_id(0)
        s = tl.program_id(1)
        tile = tl.load(order_ptr + pid // (SUB * SUB)).to(tl.int64)
        sub = pid % (SUB * SUB)
        r = tl.load(rows_ptr + tile).to(tl.int64)
        c = tl.load(cols_ptr + tile).to(tl.int64)
        k_lo = s * t_chunk
        k_hi = tl.minimum(k_lo + t_chunk, T)
        acc = _tile_acc(x_ptr, gy_ptr, ld_x, ld_gy, r, c, sub, k_lo, k_hi, B, BM, BK, EVEN_K, FP32)
        _tile_store(out_ptr, acc, s, n_tiles, tile, sub, B, BM, PARTIAL)

    @triton.jit
    def _tile_dw_grouped_kernel(ref_ptr, meta_ptr, n_w, wid_ptr, rows_ptr, cols_ptr, order_ptr, out_ptr,
                                T, t_chunk, n_tiles,
                                B: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, EVEN_K: tl.constexpr,
                                PARTIAL: tl.constexpr, FP32: tl.constexpr, ALIGNED: tl.constexpr):
        """Many weights in one launch. Tile i belongs to weight wid[i]; meta (int64, 4 x n_w) holds the
        weights' X addresses, dY addresses, X row strides and dY row strides. ref_ptr (any of the X
        tensors) only gives the element type. ALIGNED: every address is a multiple of 16 bytes and
        every row stride a multiple of 16 elements, so loads can be vectorised (the per-weight kernel
        gets this from Triton's argument specialisation)."""
        SUB: tl.constexpr = B // BM
        pid = tl.program_id(0)
        s = tl.program_id(1)
        tile = tl.load(order_ptr + pid // (SUB * SUB)).to(tl.int64)
        sub = pid % (SUB * SUB)
        w = tl.load(wid_ptr + tile).to(tl.int64)
        r = tl.load(rows_ptr + tile).to(tl.int64)
        c = tl.load(cols_ptr + tile).to(tl.int64)
        x_ptr = tl.load(meta_ptr + w).to(tl.pointer_type(ref_ptr.dtype.element_ty))
        gy_ptr = tl.load(meta_ptr + n_w + w).to(tl.pointer_type(ref_ptr.dtype.element_ty))
        ld_x = tl.load(meta_ptr + 2 * n_w + w)
        ld_gy = tl.load(meta_ptr + 3 * n_w + w)
        if ALIGNED:
            x_ptr = tl.multiple_of(x_ptr, 16)
            gy_ptr = tl.multiple_of(gy_ptr, 16)
            ld_x = tl.multiple_of(ld_x, 16)
            ld_gy = tl.multiple_of(ld_gy, 16)
        k_lo = s * t_chunk
        k_hi = tl.minimum(k_lo + t_chunk, T)
        acc = _tile_acc(x_ptr, gy_ptr, ld_x, ld_gy, r, c, sub, k_lo, k_hi, B, BM, BK, EVEN_K, FP32)
        _tile_store(out_ptr, acc, s, n_tiles, tile, sub, B, BM, PARTIAL)

    @triton.jit
    def _tile_scatter_kernel(ref_ptr, wmeta_ptr, n_w, wid_ptr, local_ptr, rows_ptr, cols_ptr,
                             B: tl.constexpr, BM: tl.constexpr):
        """weight_w[r B:(r+1) B, c B:(c+1) B] = source_w[j] for every tile (w, j, r, c). wmeta (int64,
        3 x n_w): the weights' addresses, their row strides, the sources' addresses (each source a
        contiguous (k_w, B, B) tensor). ref_ptr (any weight) only gives the element type.
        grid = (tiles x (B / BM)^2,)."""
        SUB: tl.constexpr = B // BM
        pid = tl.program_id(0)
        tile = pid // (SUB * SUB)
        sub = pid % (SUB * SUB)
        w = tl.load(wid_ptr + tile).to(tl.int64)
        j = tl.load(local_ptr + tile).to(tl.int64)
        r = tl.load(rows_ptr + tile).to(tl.int64)
        c = tl.load(cols_ptr + tile).to(tl.int64)
        ty = tl.pointer_type(ref_ptr.dtype.element_ty)
        w_ptr = tl.load(wmeta_ptr + w).to(ty)
        ld = tl.load(wmeta_ptr + n_w + w)
        s_ptr = tl.load(wmeta_ptr + 2 * n_w + w).to(ty)
        om = (sub // SUB) * BM + tl.arange(0, BM)
        on = (sub % SUB) * BM + tl.arange(0, BM)
        v = tl.load(s_ptr + j * (B * B) + om[:, None] * B + on[None, :])
        tl.store(w_ptr + (r * B + om)[:, None] * ld + (c * B + on)[None, :], v)


# (BM, BK, num_warps, num_stages). BM x BM is one program's output block; B must be a multiple of BM.
CONFIGS = [(128, 32, 8, 4), (128, 32, 4, 4), (128, 64, 8, 3), (128, 32, 8, 3), (128, 64, 4, 3),
           (64, 32, 4, 4), (64, 64, 4, 3), (64, 32, 2, 4), (64, 64, 4, 4),
           (32, 32, 2, 4), (32, 64, 2, 3)]
PARTIAL_BYTES = 256 * 2**20      # cap on split-K's fp32 partial results (S x tiles x B x B x 4 bytes)
_TUNED = {}          # key -> {"cfg": (BM, BK, warps, stages), "split": S, "ms": best, "tried": n, "source": ...}
_SMS = {}
_DISK = None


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


def _chunks(T, BK, S):
    """(tokens per chunk, number of chunks): whole K steps per chunk."""
    t_chunk = -(-T // S)
    t_chunk = -(-t_chunk // BK) * BK
    return t_chunk, -(-T // t_chunk)


def _out(n, B, S, device, dtype):
    if S == 1:
        return torch.empty(n, B, B, device=device, dtype=dtype)
    return torch.empty(S, n, B, B, device=device, dtype=torch.float32)


def _launch(x2, gy2, rows, cols, order, B, cfg, S):
    BM, BK, warps, stages = cfg
    T, n = x2.shape[0], rows.numel()
    t_chunk, S = _chunks(T, BK, S)
    out = _out(n, B, S, x2.device, x2.dtype)
    grid = (n * (B // BM) ** 2, S)
    _tile_dw_kernel[grid](x2, gy2, out, rows, cols, order, T, x2.stride(0), gy2.stride(0), t_chunk, n,
                          B=B, BM=BM, BK=BK, EVEN_K=T % BK == 0, PARTIAL=S > 1, FP32=x2.dtype == torch.float32,
                          num_warps=warps, num_stages=stages)
    if S > 1:
        out = out.sum(0).to(x2.dtype)
    return out


def _candidates(B, T, n, sms, split):
    """(config, splits) pairs to time. Blocks of B or B/2 (at most 4 programs per tile). With
    split="auto": no split, the cost model's split and half of it, so the tuner can also refuse to split.
    Splits whose fp32 partial results would pass PARTIAL_BYTES are left out."""
    out = []
    s_cap = max(1, PARTIAL_BYTES // max(1, n * B * B * 4))
    for cfg in CONFIGS:
        BM = cfg[0]
        if B % BM or BM > B or 2 * BM < B or (cfg[1] > T and T >= 16):
            continue
        n_prog = n * (B // BM) ** 2
        if split == "auto":
            s = choose_split(n_prog, T, _slots(sms, BM), max_split=min(16, s_cap))
            out += [(cfg, S) for S in sorted({1, s, max(1, s // 2)})]
        else:
            out.append((cfg, int(split)))
    return out


def _time(fn, reps=5):
    """GPU time of one call, best of `reps`: up to 10 calls queued back to back behind a GPU sleep, so
    the GPU runs them without waiting for the CPU, timed with CUDA events. This ranks configs by what
    they cost in a GPU-bound step (split-K's extra sum and cast kernels included)."""
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    fn()
    e.record()
    e.synchronize()
    one = s.elapsed_time(e)
    inner = max(1, min(10, int(1.0 / max(one, 1e-3))))       # about 1 ms of work per timing
    best = float("inf")
    for _ in range(reps):
        torch.cuda._sleep(4_000_000)                         # ~1.5 ms: the launches below queue up meanwhile
        s.record()
        for _ in range(inner):
            fn()
        e.record()
        e.synchronize()
        best = min(best, s.elapsed_time(e) / inner)
    return best


def _cache_file():
    p = os.environ.get("TILE_KERNELS_CACHE", "")
    if p.lower() in ("0", "off", "no", "none", "false"):
        return None
    return p or os.path.join(os.path.expanduser("~"), ".cache", "tile_kernels", "tuned.json")


def _disk_key(key):
    kind, dev, dtype, B, T, n, nw, split = key
    return (f"v{CACHE_VERSION}|{torch.cuda.get_device_name(dev)}|triton {triton.__version__}|{kind}|"
            f"{str(dtype).split('.')[-1]}|B{B}|T{T}|tiles {n}|weights {nw}|split {split}")


def _disk_load():
    global _DISK
    if _DISK is None:
        f = _cache_file()
        try:
            with open(f) as fh:
                _DISK = json.load(fh)
        except (OSError, ValueError, TypeError):
            _DISK = {}
    return _DISK


def _disk_get(key):
    if _cache_file() is None:
        return None
    v = _disk_load().get(_disk_key(key))
    if not v or tuple(v.get("cfg", ())) not in CONFIGS:
        return None
    return {"cfg": tuple(v["cfg"]), "split": int(v["split"]), "ms": v.get("ms"), "tried": v.get("tried", 0),
            "source": "cache"}


def _disk_put(key, entry):
    """Merge one tuned entry into the cache file (re-read first, written atomically). Never fails the run."""
    global _DISK
    f = _cache_file()
    if f is None:
        return
    try:
        os.makedirs(os.path.dirname(os.path.abspath(f)), exist_ok=True)
        try:
            with open(f) as fh:
                cur = json.load(fh)
        except (OSError, ValueError):
            cur = {}
        cur[_disk_key(key)] = {"cfg": list(entry["cfg"]), "split": entry["split"], "ms": entry["ms"],
                               "tried": entry["tried"]}
        tmp = f"{f}.{os.getpid()}.tmp"
        with open(tmp, "w") as fh:
            json.dump(cur, fh, indent=1, sort_keys=True)
        os.replace(tmp, f)
        _DISK = cur
    except OSError:
        pass


def _tune(key, run, cands, on_gpu):
    """Pick the fastest (config, split) for `key`: from the cache file if it has it, else by timing
    `run(cfg, S)` on the real inputs. The interpreter takes the first candidate, untimed."""
    if not cands:
        raise ValueError(f"no kernel config fits tile size {key[3]}")
    if not on_gpu:
        _TUNED[key] = {"cfg": cands[0][0], "split": cands[0][1], "ms": None, "tried": 0, "source": "first"}
        return _TUNED[key]
    hit = _disk_get(key)
    if hit and any(hit["cfg"] == c and hit["split"] == S for c, S in cands):
        _TUNED[key] = hit
        return hit
    best = None
    for cfg, S in cands:
        try:
            run(cfg, S)                                       # compile + warm up
            ms = _time(lambda: run(cfg, S))                   # noqa: B023
        except Exception as ex:                               # e.g. out of shared memory
            if "out of resource" in str(ex).lower() or "OutOfResources" in type(ex).__name__:
                continue
            raise
        if best is None or ms < best["ms"]:
            best = {"cfg": cfg, "split": S, "ms": ms}
    if best is None:
        raise RuntimeError(f"no kernel config ran for tile size {key[3]} on this GPU")
    best.update(tried=len(cands), source="tuned")
    _TUNED[key] = best
    _disk_put(key, best)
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
    key = ("weight", x2.device, x2.dtype, B, T, rows.numel(), 1, split)
    t = _TUNED.get(key) or _tune(key, lambda cfg, S: _launch(x2, gy2, rows, cols, order, B, cfg, S),
                                 _candidates(B, T, rows.numel(), _sms(x2.device), split), x2.is_cuda)
    return _launch(x2, gy2, rows, cols, order, B, t["cfg"], t["split"])


class TileGroup:
    """The active tiles of several weights, computed in one kernel launch (the deferred W pass).

        grp = TileGroup([(rows_0, cols_0, in_0, out_0), (rows_1, cols_1, in_1, out_1), ...], B)
        flat = grp([x2_0, x2_1, ...], [gy2_0, gy2_1, ...])   # (k_0 + k_1 + ..., B, B), weight by weight
        per_weight = grp.split(flat)                          # views: (k_0, B, B), (k_1, B, B), ...

    x2_i: (tokens, in_i), gy2_i: (tokens, out_i). The tile lists are fixed, so the per-tile tables
    (weight, row, column, visiting order) are built once here. Each call passes the weights' current
    X / dY addresses in a small int64 table. check=True (default) validates the inputs and reads the
    row strides from them, so column slices of wider tensors work. check=False is the training path:
    no validation; the inputs must be contiguous (row strides in_i / out_i), share one dtype, token
    count and device, and the calls must stay on one CUDA stream. A call then costs one numpy fill,
    one non-blocking copy from a ring of pinned buffers and one launch.

    The write-back: TileGroup(tiles, B, weights=[W_0, ...], sources=[s_0, ...]); grp.scatter() then
    copies s_i[j] (s_i: contiguous (k_i, B, B), e.g. the optimizer's tile parameters) into tile
    (rows_i[j], cols_i[j]) of W_i, for every weight in one launch. The addresses are read once
    here, so the tensors must stay where they are (in-place updates only)."""

    RING = 8                                  # host buffers per group (one call per backward reuses a slot every 8)

    def __init__(self, tiles, B, weights=None, sources=None):
        i32 = torch.int32
        dev = tiles[0][0].device
        self.B, self.device = B, dev
        self.ks = [int(r.numel()) for r, _, _, _ in tiles]
        self.n, self.nw = sum(self.ks), len(tiles)
        self.offsets = [0]
        for k in self.ks:
            self.offsets.append(self.offsets[-1] + k)
        self.wid = torch.cat([torch.full((k,), i, dtype=i32, device=dev) for i, k in enumerate(self.ks)])
        self.rows = torch.cat([r.to(i32) for r, _, _, _ in tiles])
        self.cols = torch.cat([c.to(i32) for _, c, _, _ in tiles])
        self.order = torch.cat([row_major_order(r.to(i32), c.to(i32), n_in // B) + o
                                for (r, c, n_in, _), o in zip(tiles, self.offsets)])
        self.lds = [int(n_in) for _, _, n_in, _ in tiles] + [int(n_out) for _, _, _, n_out in tiles]
        self.lds_aligned = all(v % 16 == 0 for v in self.lds)
        self._slot = 0
        if dev.type == "cuda":
            import numpy as np
            self._lds_np = np.asarray(self.lds, dtype=np.int64)
            self._host = [torch.empty(4 * self.nw, dtype=torch.int64, pin_memory=True) for _ in range(self.RING)]
            self._np = [h.numpy() for h in self._host]
            self._dev = [torch.empty(4 * self.nw, dtype=torch.int64, device=dev) for _ in range(self.RING)]
            self._ev = [torch.cuda.Event() for _ in range(self.RING)]
        self.weights = None
        if weights is not None or sources is not None:
            if weights is None or sources is None or len(weights) != self.nw or len(sources) != self.nw:
                raise ValueError(f"TileGroup of {self.nw} weights: scatter needs {self.nw} weights and {self.nw} sources")
            for (_, _, n_in, n_out), k, W, src in zip(tiles, self.ks, weights, sources):
                if tuple(W.shape) != (n_out, n_in) or W.stride(1) != 1:
                    raise ValueError(f"weight of shape {tuple(W.shape)} does not match its tiles ({n_out}, {n_in})")
                if (tuple(src.shape) != (k, B, B) or not src.is_contiguous() or src.dtype != W.dtype
                        or src.device != W.device):
                    raise ValueError(f"scatter source {tuple(src.shape)} {src.dtype}: needs a contiguous ({k}, {B}, "
                                     f"{B}) {W.dtype} tensor on {W.device}")
            self.weights, self.sources = list(weights), list(sources)
            self.local = torch.cat([torch.arange(k, dtype=i32, device=dev) for k in self.ks])
            self._wmeta = torch.tensor([W.data_ptr() for W in weights] + [W.stride(0) for W in weights]
                                       + [src.data_ptr() for src in sources], dtype=torch.int64).to(dev)

    def _meta(self, xs, gys, check):
        """(int64 table on the device: X addresses | dY addresses | X row strides | dY row strides, aligned)."""
        n = self.nw
        ptrs = [x.data_ptr() for x in xs] + [g.data_ptr() for g in gys]
        if check:
            lds = [x.stride(0) for x in xs] + [g.stride(0) for g in gys]
            lds_aligned = all(v % 16 == 0 for v in lds)
        else:
            lds, lds_aligned = self.lds, self.lds_aligned
        if self.device.type != "cuda":
            return torch.tensor(ptrs + lds, dtype=torch.int64), lds_aligned and all(v % 16 == 0 for v in ptrs)
        i = self._slot
        self._slot = (i + 1) % self.RING
        self._ev[i].synchronize()             # the copy that last read this host buffer has run (normally long ago)
        a = self._np[i]
        a[:2 * n] = ptrs
        a[2 * n:] = lds if check else self._lds_np
        aligned = lds_aligned and not (a[:2 * n] & 15).any()
        self._dev[i].copy_(self._host[i], non_blocking=True)
        self._ev[i].record()
        return self._dev[i], aligned

    def _run(self, ref, T, dtype, cfg, S, meta):
        BM, BK, warps, stages = cfg
        B = self.B
        t_chunk, S = _chunks(T, BK, S)
        out = _out(self.n, B, S, self.device, dtype)
        grid = (self.n * (B // BM) ** 2, S)
        _tile_dw_grouped_kernel[grid](ref, meta[0], self.nw, self.wid, self.rows, self.cols, self.order, out,
                                      T, t_chunk, self.n, B=B, BM=BM, BK=BK, EVEN_K=T % BK == 0, PARTIAL=S > 1,
                                      FP32=dtype == torch.float32, ALIGNED=meta[1],
                                      num_warps=warps, num_stages=stages)
        if S > 1:
            out = out.sum(0).to(dtype)
        return out

    def __call__(self, xs, gys, split="auto", check=True):
        if check:
            if len(xs) != self.nw or len(gys) != self.nw:
                raise ValueError(f"TileGroup of {self.nw} weights got {len(xs)} X and {len(gys)} dY")
            xs = [x if x.stride(-1) == 1 else x.contiguous() for x in xs]
            gys = [g if g.stride(-1) == 1 else g.contiguous() for g in gys]
            T, dtype = xs[0].shape[0], xs[0].dtype
            if any(t.shape[0] != T or t.dtype != dtype or t.device != self.device for t in xs + gys):
                raise ValueError("TileGroup: every X and dY needs the same token count, dtype and device")
        ref = xs[0]
        T, dtype = ref.shape[0], ref.dtype
        meta = self._meta(xs, gys, check)
        key = ("group", self.device, dtype, self.B, T, self.n, self.nw, split)
        t = _TUNED.get(key) or _tune(key, lambda cfg, S: self._run(ref, T, dtype, cfg, S, meta),
                                     _candidates(self.B, T, self.n, _sms(self.device), split),
                                     self.device.type == "cuda")
        return self._run(ref, T, dtype, t["cfg"], t["split"], meta)

    def split(self, flat):
        """Per-weight views (k_i, B, B) of a flat (tiles, B, B) tensor."""
        return flat.split(self.ks)

    def scatter(self):
        """weights[i][tile j] = sources[i][j] for every weight, in place, in one launch."""
        if self.weights is None:
            raise ValueError("TileGroup.scatter needs weights=... and sources=...")
        B = self.B
        BM = min(B, 64)
        _tile_scatter_kernel[(self.n * (B // BM) ** 2,)](self.weights[0], self._wmeta, self.nw, self.wid, self.local,
                                                         self.rows, self.cols, B=B, BM=BM)


def reference(x2, gy2, rows, cols, B):
    """fp32 tile dW by plain indexing, for checks."""
    T = x2.shape[0]
    xg = x2.float().reshape(T, -1, B)[:, cols.long()]          # (T, k, B)
    gg = gy2.float().reshape(T, -1, B)[:, rows.long()]
    return torch.einsum("tkm,tkn->kmn", gg, xg)


def self_check(device="cuda", dtypes=(torch.bfloat16,)):
    """Compare tile_dw_fused and TileGroup with `reference` on cases that cover the kernels' branches:
    token counts that are not a multiple of the K step (masked loads), split-K (partial sums), tile
    sizes 32-256 (one or several programs per tile), a shuffled visiting order, and for TileGroup
    weights of different shapes, an X that is a column slice of a wider tensor (row stride > width)
    and a dY at an address that is not 16-byte aligned; then TileGroup's training path (check=False,
    called more often than its ring has buffers while the GPU lags behind) and its write-back
    (scatter). Raises AssertionError."""
    big = device != "cpu"
    cases = [  # tokens, in, out, B, active tiles, splits to try
        (2048 if big else 256, 2048 if big else 256, 512 if big else 256, 128, 3, (1, "auto", 4)),
        (1000 if big else 200, 256, 512, 64, 20, (1, "auto", 3)),
        (512 if big else 128, 1024, 1024, 128, 40, (1, "auto")),
        (256 if big else 64, 512, 512, 256, 2, (1, 2)),
        (96, 128, 64, 32, 6, (1, 2)),
    ]
    g = torch.Generator().manual_seed(0)
    worst, n, ng = 0.0, 0, 0
    for dtype in dtypes:
        tol = 1e-5 if dtype == torch.float32 else 1e-2

        def err_of(got, ref):
            return ((got.float() - ref).abs().max() / ref.abs().max()).item()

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
                    err = err_of(got, ref)
                    assert err < tol, (f"{dtype} T={T} in={I} out={O} B={B} k={k} split={split}: "
                                       f"relative error {err:.2e} (limit {tol})")
                    worst, n = max(worst, err), n + 1

        # TileGroup: (in, out, active tiles) per weight; T not a multiple of 32 or 64
        T = 1000 if big else 72
        shapes = ([(2048, 2048, 13), (2048, 512, 3), (2048, 8192, 51), (8192, 2048, 51)] if big else
                  [(256, 256, 4), (256, 128, 1), (128, 512, 6)])
        for B, unaligned in ((128 if big else 64, False), (64, True)):
            xs, gys, tiles, refs = [], [], [], []
            for j, (I, O, k) in enumerate(shapes):
                wide = torch.randn(T, I + 64, generator=g).to(device=device, dtype=dtype)
                x = wide[:, 32:32 + I] if j == 0 else wide[:, :I].contiguous()   # weight 0: row stride I + 64
                if unaligned and j == 1:                                         # dY 1 starts one element in
                    gy = torch.randn(T * O + 1, generator=g).to(device=device, dtype=dtype)[1:].view(T, O)
                else:
                    gy = torch.randn(T, O, generator=g).to(device=device, dtype=dtype)
                ti = I // B
                kk = min(k, (O // B) * ti)
                idx = torch.randperm((O // B) * ti, generator=g)[:kk].to(device)
                tiles.append((idx // ti, idx % ti, I, O))
                xs.append(x)
                gys.append(gy)
                refs.append(reference(x, gy, idx // ti, idx % ti, B))
            grp = TileGroup(tiles, B)
            for split in (1, "auto", 3):
                outs = grp.split(grp(xs, gys, split=split))
                for j, (got, ref) in enumerate(zip(outs, refs)):
                    assert got.shape == ref.shape and got.dtype == dtype, f"group weight {j}: shape {tuple(got.shape)}"
                    err = err_of(got, ref)
                    assert err < tol, (f"{dtype} TileGroup B={B} unaligned={unaligned} split={split} weight {j}: "
                                       f"relative error {err:.2e} (limit {tol})")
                    worst, n, ng = max(worst, err), n + 1, ng + 1

        # the training path (check=False), called more times than the ring has buffers while the GPU
        # lags behind, then the write-back
        B = 128 if big else 64
        tiles, Ws = [], []
        for I, O, k in shapes:
            ti = I // B
            idx = torch.randperm((O // B) * ti, generator=g)[:min(k, (O // B) * ti)].to(device)
            tiles.append((idx // ti, idx % ti, I, O))
            Ws.append(torch.randn(O, I, generator=g).to(device=device, dtype=dtype))
        ks = [int(t[0].numel()) for t in tiles]
        srcs = list(torch.randn(sum(ks), B, B, generator=g).to(device=device, dtype=dtype).split(ks))
        grp = TileGroup(tiles, B, weights=Ws, sources=srcs)
        calls = []
        for _ in range(TileGroup.RING + 2):
            xs = [torch.randn(T, I, generator=g).to(device=device, dtype=dtype) for I, _, _ in shapes]
            gys = [torch.randn(T, O, generator=g).to(device=device, dtype=dtype) for _, O, _ in shapes]
            calls.append((xs, gys))
        grp(*calls[0], check=False)                # tuned (or from the cache) before the GPU is held back
        if big:
            torch.cuda._sleep(100_000_000)         # the calls below are queued while the GPU is busy
        outs = [grp(xs, gys, check=False) for xs, gys in calls]
        for (xs, gys), out in zip(calls, outs):
            for j, (got, (r, c, _, _)) in enumerate(zip(grp.split(out), tiles)):
                err = err_of(got, reference(xs[j], gys[j], r, c, B))
                assert err < tol, f"{dtype} TileGroup check=False weight {j}: relative error {err:.2e} (limit {tol})"
                worst, n, ng = max(worst, err), n + 1, ng + 1
        before = [W.clone() for W in Ws]
        grp.scatter()
        for j, (W, W0, part, (r, c, I, O)) in enumerate(zip(Ws, before, srcs, tiles)):
            to, ti = O // B, I // B
            assert torch.equal(W.view(to, B, ti, B)[r, :, c, :], part), f"scatter: weight {j}'s tiles not written"
            m = torch.ones(to, ti, dtype=torch.bool, device=W.device)
            m[r, c] = False
            m = m[:, None, :, None].expand(to, B, ti, B).reshape(O, I)
            assert torch.equal(W[m], W0[m]), f"scatter: weight {j} changed outside its tiles"
            n, ng = n + 1, ng + 1
    return {"device": device, "dtypes": [str(d).split(".")[-1] for d in dtypes], "checks": n, "group_checks": ng,
            "max_rel_err": float(f"{worst:.2e}")}


def tuned_summary():
    """What the tuner picked, for the result files: one entry per (kernel, tile size, tokens, tile count,
    weight count, split mode). source: tuned (timed in this process) or cache (from the cache file)."""
    return [{"kernel": k[0], "dtype": str(k[2]).split(".")[-1], "block": k[3], "tokens": k[4], "tiles": k[5], "weights": k[6], "split_mode": str(k[7]),
             "BM": v["cfg"][0], "BK": v["cfg"][1], "warps": v["cfg"][2], "stages": v["cfg"][3], "split": v["split"],
             "ms": None if v["ms"] is None else round(v["ms"], 4), "candidates": v["tried"],
             "source": v.get("source", "tuned")}
            for k, v in sorted(_TUNED.items(), key=lambda kv: (kv[0][0], kv[0][3], kv[0][4], kv[0][5], str(kv[0][7])))]
