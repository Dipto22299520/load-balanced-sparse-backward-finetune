#!/usr/bin/env python3
"""
selftest.py - correctness checks for profile_step.py, on a tiny random Llama (1-2 minutes on a GPU).

  python selftest.py
  python selftest.py --json selftest.json      # also write the results to a file

What the Phase 0 numbers depend on, checked one by one:
  1. backward depth of every mode, with and without gradient checkpointing (exact matmul counts)
  2. masked mode: gradients equal the dense gradient inside active tiles and are zero elsewhere,
     and an optimizer step leaves masked-out weights unchanged
  3. dense_linears trains exactly the tensors masked mode trains, with the same optimizer settings
  3b. sparse_opt (optimizer state only for active tiles) matches masked mode's update bit for bit
  3c. sparse_dw computes no dense dW, its compact tile gradients match the dense masked dW, and its
      update matches dense AdamW on those gradients bit for bit
      (3b, 3c on a GPU with Triton: through the grouped write-back, TileGroup.scatter)
  3d. the Triton tile kernels (tile_kernels.py: per weight, grouped, the grouped training path and
      the write-back) match an fp32 reference (GPU: bf16; no GPU: Triton's CPU interpreter,
      fp16/fp32). Skipped without Triton.
  3e. sparse_dw_fused end to end: no dense dW, tile gradients match sparse_dw's (GPU only)
  3f. sparse_dw_layer / sparse_dw_model (deferred W pass, grouped launches) end to end: one launch per
      layer / per backward, tile gradients match sparse_dw's with and without gradient checkpointing,
      they accumulate over two backward passes, and an optimizer step keeps W in sync (GPU: bf16 and
      fp32; no GPU: the interpreter, fp32)
  4. LoRA adapters are bf16 (no fp32 matmuls)
  5. the profiler breakdown is not empty and does not count annotations
  6. using more memory than was free exits with the out-of-memory code
  7. the GPU architecture check (sm_86 code runs on sm_89)
  8. the report's go / no-go verdicts and extra rows on synthetic results
  9. an attention backend other than SDPA's math path is available (warning only)
  10. tilebench: every tile dW variant matches the dense dW's active tiles
Exit code 0 when every check passes.
"""

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback

import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import profile_step as ps  # noqa: E402

CUDA = torch.cuda.is_available()
DEV = torch.device("cuda" if CUDA else "cpu")


class SkipTest(Exception):
    pass


class CountLinearMatmuls(TorchDispatchMode):
    """Counts aten.mm / aten.addmm: the nn.Linear matmuls (attention and RoPE use bmm)."""

    def __init__(self):
        super().__init__()
        self.n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if str(func.overloadpacket) in ("aten.mm", "aten.addmm"):
            self.n += 1
        return func(*args, **(kwargs or {}))


def tiny_args(**kw):
    a = dict(tiny=True, dtype="bf16", seq_len=64, mode="full", grad_ckpt=False, top_k=1, lora_r=8,
             density=0.25, block=64, seed=0, model="", attn="sdpa", sdpa="auto")
    a.update(kw)
    return argparse.Namespace(**a)


def build(**kw):
    a = tiny_args(**kw)
    torch.manual_seed(0)
    m = ps.load_model(a, DEV)
    m.train()
    m, info = ps.setup_mode(m, a, 70)
    return m, a, info


def ids_for(m, batch=2, seq=64):
    g = torch.Generator(device=DEV).manual_seed(1)
    return torch.randint(0, m.config.vocab_size, (batch, seq), device=DEV, generator=g)


# ----------------------------------------------------------------------------------------------
def test_backward_depth():
    """Exact nn.Linear matmul counts in backward for each mode (tiny Llama: 4 layers x 7 linears,
    separate lm_head). dW and dX are one matmul each."""
    m, _, _ = build(mode="full")
    L = len(ps.decoder_layers(m))
    per_layer = sum(isinstance(x, nn.Linear) for x in ps.decoder_layers(m)[0].modules())
    n_lin = L * per_layer
    expect = {
        "full": 2 * (n_lin + 1),          # dX + dW for every linear and the lm_head
        "dx_only": n_lin + 1,             # dX only, through every layer
        "top_k": 2 * per_layer + 1,       # top layer dX + dW, lm_head dX; nothing below
        "masked": 2 * (n_lin + 1) - 4,    # no lm_head dW, no dX into layer 0's q/k/v (input is frozen)
        "dense_linears": 2 * (n_lin + 1) - 4,   # same tensors as masked, so the same matmuls
        "sparse_dw": n_lin - 2,           # dX only (as masked); its dW tiles are one bmm per weight
    }
    got = {}
    for mode in expect:
        for ckpt in (False, True):
            mm, _, _ = build(mode=mode, grad_ckpt=ckpt, top_k=1)
            loss = mm(input_ids=ids_for(mm), labels=ids_for(mm)).loss
            with CountLinearMatmuls() as c:
                loss.backward()
            got[(mode, ckpt)] = c.n
        assert got[(mode, False)] == expect[mode], (
            f"{mode}: {got[(mode, False)]} backward linear matmuls, expected {expect[mode]} (the mode does "
            f"more or less backward work than it should)")
    # Checkpointing adds a forward recompute of every layer that backward goes through. PyTorch stops
    # recomputing once it has what backward needs, so a layer costs <= per_layer matmuls. top_k=1 must
    # recompute exactly one layer; the other modes must recompute all L layers.
    extra = {m: got[(m, True)] - got[(m, False)] for m in expect}
    assert 0 < extra["top_k"] <= per_layer, f"top_k=1 recompute is {extra['top_k']} matmuls, not one layer"
    for m in ("full", "dx_only", "masked", "dense_linears"):
        assert extra[m] == L * extra["top_k"], (
            f"{m}: grad-ckpt recompute is {extra[m]} matmuls, expected {L} layers x {extra['top_k']}")
    # sparse_dw's linears are custom autograd Functions, which save their inputs only after their
    # forward has run, so the early stop can't skip a layer's last matmul: every linear is recomputed.
    assert extra["sparse_dw"] == L * per_layer, (
        f"sparse_dw: grad-ckpt recompute is {extra['sparse_dw']} matmuls, expected {L} layers x {per_layer}")
    return {f"{k[0]}{'+ckpt' if k[1] else ''}": v for k, v in got.items()}


def test_masked_gradients():
    """Masked dW equals the dense dW on active tiles and is exactly zero elsewhere (fp32), and a
    fused AdamW step does not move masked-out weights."""
    full, _, _ = build(mode="full", dtype="fp32")
    masked, a, info = build(mode="masked", dtype="fp32", density=0.25, block=64)
    ids = ids_for(full)
    full(input_ids=ids, labels=ids).loss.backward()
    masked(input_ids=ids, labels=ids).loss.backward()
    B, checked = a.block, 0
    fmods = dict(ps.decoder_layers(full).named_modules())
    for name, mod in ps.decoder_layers(masked).named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        g, ref = mod.weight.grad, fmods[name].weight.grad
        to, ti = g.shape[0] // B, g.shape[1] // B
        gt, rt = g.reshape(to, B, ti, B), ref.reshape(to, B, ti, B)
        active = gt.abs().amax(dim=(1, 3)) > 0
        k = max(1, round(a.density * to * ti))
        assert int(active.sum()) == k, f"{name}: {int(active.sum())} active tiles, expected {k}"
        on = active[:, None, :, None].expand_as(gt)
        assert torch.allclose(gt[on], rt[on], rtol=1e-5, atol=1e-7), f"{name}: active tiles differ from dense dW"
        assert (gt[~on] == 0).all(), f"{name}: gradient outside active tiles is not zero"
        checked += 1
    # one optimizer step must not move weights outside the active tiles
    before = {n: p.detach().clone() for n, p in masked.named_parameters() if p.requires_grad}
    opt = ps.make_optimizer(masked, a, DEV)
    opt.step()
    for name, mod in ps.decoder_layers(masked).named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        W = mod.weight
        pname = next(n for n, p in masked.named_parameters() if p is W)
        to, ti = W.shape[0] // B, W.shape[1] // B
        moved = (W.detach() != before[pname]).reshape(to, B, ti, B).any(dim=3).any(dim=1)
        active = (W.grad.reshape(to, B, ti, B).abs().amax(dim=(1, 3)) > 0)
        assert not (moved & ~active).any(), f"{name}: optimizer moved weights outside the active tiles"
    return {"weights_checked": checked, "tiles_per_weight_example": info["tile_census"][0]}


def test_matched_baseline():
    """dense_linears is the matched baseline for masked: the same trainable tensors (no embeddings,
    LM head, norms or biases), the same optimizer settings, and a dense dW (no tile is zeroed)."""
    masked, a, _ = build(mode="masked", block=64)
    dense, ad, _ = build(mode="dense_linears", block=64)
    tm = {n for n, p in masked.named_parameters() if p.requires_grad}
    td = {n for n, p in dense.named_parameters() if p.requires_grad}
    assert tm == td, f"trainable tensors differ: only masked {sorted(tm - td)[:3]}, only dense {sorted(td - tm)[:3]}"
    assert not any(k in n for n in td for k in ("embed", "lm_head", "norm", "bias")), "frozen parts are trainable"
    om, od = ps.make_optimizer(masked, a, DEV), ps.make_optimizer(dense, ad, DEV)
    for key in ("lr", "weight_decay", "betas", "eps"):
        assert om.defaults[key] == od.defaults[key], f"optimizer {key} differs: {om.defaults[key]} vs {od.defaults[key]}"
    ids = ids_for(dense)
    dense(input_ids=ids, labels=ids).loss.backward()
    B, zero_tiles = 64, 0
    for name, mod in ps.decoder_layers(dense).named_modules():
        if isinstance(mod, nn.Linear):
            g = mod.weight.grad
            tiles = g.reshape(g.shape[0] // B, B, g.shape[1] // B, B).abs().amax(dim=(1, 3))
            zero_tiles += int((tiles == 0).sum())
    assert zero_tiles == 0, f"dense_linears has {zero_tiles} all-zero gradient tiles (looks masked)"
    return {"trainable_tensors": len(td), "weight_decay": od.defaults["weight_decay"]}


def test_sparse_optimizer():
    """sparse_opt (TileAdamW: AdamW state and update only for the active tiles) gives bit for bit
    what masked mode gives: the same AdamW applied densely to masked gradients. Inactive tiles never
    move, the trained tensors match masked mode, and the optimizer state is ~density x dense.
    Both optimizers get the same gradients, so attention-backward nondeterminism can't interfere."""
    masked, _, _ = build(mode="masked", block=64)
    model, a, _ = build(mode="sparse_opt", block=64)
    tm = {n for n, p in masked.named_parameters() if p.requires_grad}
    ts = {n for n, p in model.named_parameters() if p.requires_grad}
    assert tm == ts, "sparse_opt trains different tensors than masked"
    opt = ps.make_optimizer(model, a, DEV)
    assert isinstance(opt, ps.TileAdamW), f"sparse_opt got {type(opt).__name__}"
    lr = 1e-2                       # big enough that bf16 weights visibly move in 3 steps
    for g in opt.param_groups:
        g["lr"] = lr
    tiles = model._block_tiles
    refs, masks, init = [], [], []
    for W, rows, cols, B in tiles:
        to, ti = W.shape[0] // B, W.shape[1] // B
        m = torch.zeros(to, ti, device=W.device, dtype=torch.bool)
        m[rows, cols] = True
        masks.append(m[:, None, :, None].expand(to, B, ti, B).reshape(W.shape))
        refs.append(W.detach().clone())
        init.append(W.detach().clone())
    ref_opt = torch.optim.AdamW(refs, lr=lr, weight_decay=opt.defaults["weight_decay"],
                                **({"fused": True} if CUDA else {}))
    ids = ids_for(model)
    for _ in range(3):
        model(input_ids=ids, labels=ids).loss.backward()
        for (W, *_), r, m in zip(tiles, refs, masks):
            r.grad = W.grad * m
        ref_opt.step()
        ref_opt.zero_grad(set_to_none=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
    diff = max((W.detach().float() - r.float()).abs().max().item() for (W, *_), r in zip(tiles, refs))
    assert diff == 0, f"sparse_opt differs from dense AdamW on masked grads by up to {diff}"
    moved_out = sum(int(((W.detach() != w0) & ~m).sum()) for (W, *_), w0, m in zip(tiles, init, masks))
    moved_in = sum(int(((W.detach() != w0) & m).sum()) for (W, *_), w0, m in zip(tiles, init, masks))
    assert moved_out == 0, f"{moved_out} elements outside the active tiles changed"
    assert moved_in > 0, "no active element changed (the test would pass trivially)"
    state = sum(t.numel() for st in opt.state.values() for k, t in st.items() if k in ("exp_avg", "exp_avg_sq"))
    dense_state = 2 * sum(W.numel() for W, *_ in tiles)
    frac = state / dense_state
    assert abs(frac - a.density) < 0.05, f"optimizer state is {frac:.3f} of dense, expected ~{a.density}"
    return {"weights": len(tiles), "state_vs_dense": round(frac, 3), "active_elements_moved": moved_in,
            "writeback": opt.writeback}


def test_sparse_dw():
    """sparse_dw: the frozen weights get no gradient (no dense dW), backward runs only the dX
    matmuls, the compact tile gradients equal masked mode's dense dW on the same tiles (fp32: to
    rounding; bf16: max relative error < 1e-2, the plan's limit), and TileAdamW on them gives bit for
    bit what dense AdamW gives on the same gradients scattered into a zero dW."""
    out = {}
    for dtype, tol in (("fp32", 1e-5), ("bf16", 1e-2)):
        masked, _, _ = build(mode="masked", dtype=dtype, block=64)
        model, a, _ = build(mode="sparse_dw", dtype=dtype, block=64)
        ids = ids_for(model)
        masked(input_ids=ids, labels=ids).loss.backward()
        loss = model(input_ids=ids, labels=ids).loss
        with CountLinearMatmuls() as c:
            loss.backward()
        n_lin = sum(isinstance(x, nn.Linear) for x in ps.decoder_layers(model).modules())
        assert c.n == n_lin - 2, f"{dtype}: {c.n} dense matmuls in backward, expected {n_lin - 2} (dX only)"
        worst = 0.0
        for (W, rows, cols, B), p, (Wm, rm, cm, _) in zip(model._block_tiles, model._tile_params,
                                                           masked._block_tiles):
            assert W.grad is None and not W.requires_grad, "a frozen weight got a dense gradient"
            assert torch.equal(rows, rm) and torch.equal(cols, cm), "sparse_dw picked different tiles"
            to, ti = W.shape[0] // B, W.shape[1] // B
            ref = Wm.grad.reshape(to, B, ti, B)[rm, :, cm, :].float()
            worst = max(worst, ((p.grad.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-12)).item())
        assert worst < tol, f"{dtype}: tile gradients differ from the dense masked dW by {worst:.2e} (limit {tol})"
        out[f"max_rel_err_{dtype}"] = float(f"{worst:.2e}")

    # one optimizer step (fp32 model from the loop above is gone; use the bf16 one, as in training)
    opt = ps.make_optimizer(model, a, DEV)
    assert isinstance(opt, ps.TileAdamW), f"sparse_dw got {type(opt).__name__}"
    lr = 1e-2
    for g in opt.param_groups:
        g["lr"] = lr
    refs, masks, init = [], [], []
    for (W, rows, cols, B), p in zip(model._block_tiles, model._tile_params):
        to, ti = W.shape[0] // B, W.shape[1] // B
        m = torch.zeros(to, ti, device=W.device, dtype=torch.bool)
        m[rows, cols] = True
        masks.append(m[:, None, :, None].expand(to, B, ti, B).reshape(W.shape))
        r = W.detach().clone()
        g = torch.zeros_like(W)
        g.view(to, B, ti, B)[rows, :, cols, :] = p.grad
        r.grad = g
        refs.append(r)
        init.append(W.detach().clone())
    ref_opt = torch.optim.AdamW(refs, lr=lr, weight_decay=opt.defaults["weight_decay"],
                                **({"fused": True} if CUDA else {}))
    ref_opt.step()
    opt.step()
    opt.zero_grad(set_to_none=True)
    diff = max((W.detach().float() - r.float()).abs().max().item() for (W, *_), r in zip(model._block_tiles, refs))
    assert diff == 0, f"sparse_dw's update differs from dense AdamW on the same gradients by up to {diff}"
    moved_out = sum(int(((W.detach() != w0) & ~m).sum()) for (W, *_), w0, m in zip(model._block_tiles, init, masks))
    moved_in = sum(int(((W.detach() != w0) & m).sum()) for (W, *_), w0, m in zip(model._block_tiles, init, masks))
    assert moved_out == 0, f"{moved_out} elements outside the active tiles changed"
    assert moved_in > 0, "no active element changed (the test would pass trivially)"
    # the next forward must see the updated tiles: the compact parameters and W agree
    for (W, rows, cols, B), p in zip(model._block_tiles, model._tile_params):
        to, ti = W.shape[0] // B, W.shape[1] // B
        assert torch.equal(W.view(to, B, ti, B)[rows, :, cols, :], p.detach()), "W and its tile parameter disagree"
    out["active_elements_moved"] = moved_in
    out["writeback"] = opt.writeback
    return out


def test_fused_kernel():
    """tile_kernels' fused Triton kernel gives the same tiles as an fp32 reference: token counts that
    are not a multiple of the K step, split-K, tile sizes 32-256, shuffled visiting order. GPU: bf16
    with the tuned configs. No GPU: Triton's CPU interpreter in a subprocess, fp16 and fp32 (the
    interpreter mishandles bf16 loads; the GPU run checks bf16)."""
    try:
        import triton  # noqa: F401
    except ImportError:
        raise SkipTest('Triton is not installed (Windows: pip install "triton-windows<3.7")') from None
    if CUDA:
        import tile_kernels
        return tile_kernels.self_check("cuda", (torch.bfloat16,))
    code = ("import json, torch, tile_kernels as t; "
            "print('RESULT', json.dumps(t.self_check('cpu', (torch.float16, torch.float32))))")
    p = subprocess.run([sys.executable, "-c", code], cwd=HERE, capture_output=True, text=True, timeout=900,
                       env=dict(os.environ, TRITON_INTERPRET="1"))
    assert p.returncode == 0, f"interpreter check failed:\n{p.stdout[-2000:]}\n{p.stderr[-3000:]}"
    line = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")][-1]
    return json.loads(line[len("RESULT "):])


def test_sparse_dw_fused():
    """sparse_dw_fused end to end (GPU, bf16): the frozen weights get no dense dW, backward runs only
    the dX matmuls, the tile gradients match sparse_dw's (cuBLAS) to bf16 rounding, and one TileAdamW
    step keeps W and the tile parameters in sync."""
    if not CUDA:
        raise SkipTest("needs a CUDA GPU (test_fused_kernel checks the kernel itself on CPU)")
    import tile_kernels
    ok, why = tile_kernels.available()
    if not ok:
        raise SkipTest(why)
    ref, _, _ = build(mode="sparse_dw", block=64)
    model, a, _ = build(mode="sparse_dw_fused", block=64)
    ids = ids_for(model)
    ref(input_ids=ids, labels=ids).loss.backward()
    loss = model(input_ids=ids, labels=ids).loss
    with CountLinearMatmuls() as c:
        loss.backward()
    n_lin = sum(isinstance(x, nn.Linear) for x in ps.decoder_layers(model).modules())
    assert c.n == n_lin - 2, f"{c.n} dense matmuls in backward, expected {n_lin - 2} (dX only)"
    worst = 0.0
    for (W, rows, cols, B), p, q in zip(model._block_tiles, model._tile_params, ref._tile_params):
        assert W.grad is None and not W.requires_grad, "a frozen weight got a dense gradient"
        assert p.grad is not None and p.grad.shape == q.grad.shape, "missing or misshaped tile gradient"
        worst = max(worst, ((p.grad.float() - q.grad.float()).abs().max()
                            / q.grad.float().abs().max().clamp_min(1e-12)).item())
    assert worst < 1e-2, f"fused tile gradients differ from sparse_dw's by {worst:.2e} (limit 1e-2)"
    opt = ps.make_optimizer(model, a, DEV)
    assert isinstance(opt, ps.TileAdamW), f"sparse_dw_fused got {type(opt).__name__}"
    opt.step()
    for (W, rows, cols, B), p in zip(model._block_tiles, model._tile_params):
        to, ti = W.shape[0] // B, W.shape[1] // B
        assert torch.equal(W.view(to, B, ti, B)[rows, :, cols, :], p.detach()), "W and its tile parameter disagree"
    return {"max_rel_err_vs_sparse_dw": float(f"{worst:.2e}"), "tuned_configs": len(tile_kernels.tuned_summary())}


def _grouped_check(dtypes):
    """sparse_dw_layer and sparse_dw_model against sparse_dw on the tiny model (see test_sparse_dw_grouped)."""
    out = {}
    for dtype in dtypes:
        tol = 1e-5 if dtype == "fp32" else 1e-2
        ref, _, _ = build(mode="sparse_dw", dtype=dtype, block=64)
        ids = ids_for(ref)
        ref(input_ids=ids, labels=ids).loss.backward()
        n_lin = sum(isinstance(x, nn.Linear) for x in ps.decoder_layers(ref).modules())
        L = len(ps.decoder_layers(ref))

        def rel(a, b):
            return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-12)).item()

        for mode in ("sparse_dw_layer", "sparse_dw_model"):
            for ckpt in (False, True):
                model, a, _ = build(mode=mode, dtype=dtype, block=64, grad_ckpt=ckpt)
                wp = model._wpass
                assert wp is not None and len(wp.groups) == (L if mode == "sparse_dw_layer" else 1), \
                    f"{mode}: {len(wp.groups)} groups"
                loss = model(input_ids=ids, labels=ids).loss
                with CountLinearMatmuls() as c:
                    loss.backward()
                want = n_lin - 2 + (n_lin if ckpt else 0)          # dX only, plus the recomputed forward
                assert c.n == want, f"{mode} ckpt={ckpt}: {c.n} dense matmuls in backward, expected {want} (dX only)"
                assert wp.launches == len(wp.groups), \
                    f"{mode}: {wp.launches} tile launches in one backward, expected {len(wp.groups)} (one per group)"
                assert not any(wp.count), f"{mode}: tiles still pending after backward"
                worst = 0.0
                for (W, *_), pp, q in zip(model._block_tiles, model._tile_params, ref._tile_params):
                    assert W.grad is None and not W.requires_grad, "a frozen weight got a dense gradient"
                    assert pp.grad is not None and pp.grad.shape == q.grad.shape, f"{mode}: missing tile gradient"
                    worst = max(worst, rel(pp.grad, q.grad))
                assert worst < tol, f"{mode} {dtype} ckpt={ckpt}: tile gradients differ from sparse_dw's by {worst:.2e}"
                out[f"{mode}_{dtype}{'_ckpt' if ckpt else ''}_max_rel_err"] = float(f"{worst:.2e}")
            # a second backward adds to .grad, as autograd would
            first = [pp.grad.clone() for pp in model._tile_params]
            model(input_ids=ids, labels=ids).loss.backward()
            acc = max(rel(pp.grad, 2 * g) for pp, g in zip(model._tile_params, first))
            assert acc < tol, f"{mode}: the second backward did not accumulate ({acc:.2e})"
            opt = ps.make_optimizer(model, a, DEV)
            assert isinstance(opt, ps.TileAdamW) and opt.before_step is not None, f"{mode}: optimizer {type(opt).__name__}"
            opt.step()
            for (W, rows, cols, B), pp in zip(model._block_tiles, model._tile_params):
                to, ti = W.shape[0] // B, W.shape[1] // B
                assert torch.equal(W.view(to, B, ti, B)[rows, :, cols, :], pp.detach()), "W and its tile parameter disagree"
            out[f"{mode}_launches_per_backward"] = wp.summary()["launches_per_backward"]
            out[f"{mode}_writeback"] = opt.writeback
    return out


def test_sparse_dw_grouped():
    """sparse_dw_layer / sparse_dw_model (the deferred W pass) end to end: backward runs only the dX
    matmuls, each group's tiles come from one launch, the tile gradients match sparse_dw's with and
    without gradient checkpointing, a second backward accumulates, and a TileAdamW step keeps W and
    the tile parameters in sync. GPU: bf16 and fp32. No GPU: Triton's interpreter in a subprocess, fp32."""
    try:
        import triton  # noqa: F401
    except ImportError:
        raise SkipTest('Triton is not installed (Windows: pip install "triton-windows<3.7")') from None
    if CUDA:
        import tile_kernels
        ok, why = tile_kernels.available(group=True)
        if not ok:
            raise SkipTest(why)
        return _grouped_check(("bf16", "fp32"))
    code = ("import json, selftest; "
            "print('RESULT', json.dumps(selftest._grouped_check(('fp32',))))")
    p = subprocess.run([sys.executable, "-c", code], cwd=HERE, capture_output=True, text=True, timeout=1800,
                       env=dict(os.environ, TRITON_INTERPRET="1"))
    assert p.returncode == 0, f"interpreter check failed:\n{p.stdout[-2000:]}\n{p.stderr[-3000:]}"
    line = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")][-1]
    return json.loads(line[len("RESULT "):])


def test_lora_bf16():
    m, _, info = build(mode="lora")
    dtypes = {str(p.dtype) for p in m.parameters() if p.requires_grad}
    assert dtypes == {"torch.bfloat16"}, f"LoRA trainable params have dtypes {dtypes}, expected only bf16"
    return {"adapter_dtype": info.get("lora_adapter_dtype")}


def test_profiler_breakdown():
    if not CUDA:
        raise SkipTest("needs a CUDA GPU")
    with tempfile.TemporaryDirectory() as d:
        cmd = [sys.executable, os.path.join(HERE, "profile_step.py"), "step", "--tiny", "--mode", "full",
               "--steps", "3", "--warmup", "1", "--prof-steps", "2", "--out", d]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, f"profile_step.py step failed:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}"
        r = json.load(open(os.path.join(d, "step_full.json")))
    assert r.get("gpu_kernel_ms_per_step", 0) > 0, "kernel breakdown is empty (profiler schedule problem)"
    names = [k["name"] for k in r["top_kernels"]]
    bad = [n for n in names if n.startswith("ProfilerStep") or "#" in n]
    assert not bad, f"profiler annotations counted as kernels: {bad}"
    total = sum(r["breakdown_ms_per_step"].values())
    assert abs(total - r["gpu_kernel_ms_per_step"]) < 0.05 * r["gpu_kernel_ms_per_step"] + 0.02, \
        "breakdown buckets do not add up to the kernel total"
    if r.get("sdpa_backend") not in (None, "math"):
        assert r["breakdown_ms_per_step"].get("attention", 0) > 0, "no kernels classified as attention"
    return {"kernel_ms": r["gpu_kernel_ms_per_step"], "busy": r["gpu_busy_frac_approx"],
            "sdpa": r.get("sdpa_backend")}


def test_spill_check():
    if not CUDA:
        raise SkipTest("needs a CUDA GPU")
    x = torch.empty(64 * 2**20, dtype=torch.uint8, device=DEV)   # make sure something is reserved
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            ps.check_spill(DEV, 1, "selftest")
    except SystemExit as e:
        assert e.code == ps.EXIT_OOM, f"exit code {e.code}, expected {ps.EXIT_OOM}"
        return {"exit_code": e.code}
    finally:
        del x
    raise AssertionError("check_spill did not exit although usage was above the free memory")


def test_tilebench():
    """tilebench runs end to end on the tiny shapes, and every tile dW variant (per-weight, pooled,
    sparse_dw's tile_dw) matches the dense dW's active tiles (it exits if not)."""
    with tempfile.TemporaryDirectory() as d:
        a = argparse.Namespace(tiny=True, model="", tokens=64, densities=[0.25, 0.5], block=64, reps=2,
                               warmup=1, seed=0, out=d)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                ps.cmd_tilebench(a)
        except SystemExit as e:                  # tilebench exits when a variant is wrong
            raise AssertionError(str(e)) from None
        r = json.load(open(os.path.join(d, "tilebench_tiny_M64_B64.json")))
    rows = r["rows"]
    assert len(rows) == 2 and all("skipped" not in x for x in rows), f"rows: {rows}"
    for x in rows:
        assert x["max_rel_err"] < 1e-2, f"density {x['density']}: tile dW error {x['max_rel_err']}"
        assert x["launches"]["per_weight"] == 4 * 7 and x["launches"]["pooled_layer"] == 4
        assert 0 < x["ideal_ms"] and abs(x["active_frac"] - x["density"]) < 0.05
    return {"active_tiles": [x["active_tiles"] for x in rows], "max_rel_err": max(x["max_rel_err"] for x in rows)}


def test_arch_supported():
    cases = [((8, 9), ["sm_80", "sm_86", "sm_90"], True),      # Ada runs sm_86 code
             ((12, 0), ["sm_80", "sm_90", "sm_100"], False),    # Blackwell consumer needs sm_120/PTX
             ((12, 0), ["sm_80", "sm_120"], True),
             ((12, 1), ["sm_80", "sm_120"], True),              # GB10 (sm_121) runs sm_120 code
             ((12, 0), ["sm_80", "compute_90"], True),          # PTX JIT
             ((7, 5), ["sm_80", "sm_86"], False)]
    for cc, archs, want in cases:
        assert ps.arch_supported(cc, archs) == want, f"arch_supported({cc}, {archs}) != {want}"
    return {"cases": len(cases)}


def _write_results(d, full=100.0, dx=70.0, m5=95.0, wave_frac=0.3, batch2=2, with_wave=True, dense=None):
    def step(mode, ms, batch=2, **extra):
        r = {"mode": mode, "model": "synthetic", "gpu": {"name": "TestGPU", "sms": 10}, "batch": batch,
             "seq_len": 1024, "dtype": "bf16", "grad_ckpt": False, "sdpa_backend": "cudnn", "tag": "",
             "step_ms_median": ms, "step_ms_all": [ms] * 5, "step_spread": 1.0,
             "tokens_per_s": 2048 / ms * 1e3, "peak_mem_gib": 1.0,
             "breakdown_ms_per_step": {"matmul": ms / 2}, "gpu_busy_frac_approx": 0.9,
             "density": None, "top_k": None, "lora_r": None}
        r.update(extra)
        return r
    runs = {"full": step("full", full), "dx_only": step("dx_only", dx, batch=batch2),
            "lora": step("lora", 90.0, lora_r=16), "top_k_k4": step("top_k", 60.0, top_k=4),
            "masked_d0.05": step("masked", m5, density=0.05, block=128, tile_census=[])}
    if dense is not None:
        runs["dense_linears"] = step("dense_linears", dense, block=128)
    for k, r in runs.items():
        with open(os.path.join(d, f"step_{k}.json"), "w") as f:
            json.dump(r, f)
        time.sleep(0.01)
    if with_wave:
        rows = [{"active_tiles": n, "tiles_per_sm": n / 10, "ms": 0.01, "tflops": 1.0,
                 "frac_of_dense_peak": wave_frac} for n in range(1, 31)]
        with open(os.path.join(d, "wave_M2048_B128.json"), "w") as f:
            json.dump({"gpu": "TestGPU", "sms": 10, "tokens": 2048, "block": 128,
                       "dense_ref": {"shape": [8192, 2048], "ms": 1.0, "tflops": 100.0}, "rows": rows}, f)


def test_report_verdicts():
    cases = [("GO", {}), ("NO-GO", {"dx": 90.0}), ("HOLD", {"m5": 85.0}), ("HOLD", {"wave_frac": 0.7}),
             ("INCOMPLETE", {"with_wave": False})]
    for want, kw in cases:
        with tempfile.TemporaryDirectory() as d:
            _write_results(d, **kw)
            with contextlib.redirect_stdout(io.StringIO()):
                ps.cmd_report(argparse.Namespace(dir=d))
            s = json.load(open(os.path.join(d, "summary.json")))
            assert s["verdict"].startswith(want), f"{kw}: verdict '{s['verdict'][:40]}', expected {want}"
    with tempfile.TemporaryDirectory() as d:
        _write_results(d, batch2=1)
        with contextlib.redirect_stdout(io.StringIO()):
            ps.cmd_report(argparse.Namespace(dir=d))
        s = json.load(open(os.path.join(d, "summary.json")))
        assert s["settings_consistent"] is False, "mixed batch sizes were not flagged"
    # Extra rows: check 2 fails against full FT (0.85) but passes against the matched baseline
    # (85 / 86 = 0.988). The verdict must stay HOLD, rows 1b / 2b must be right, and the report
    # must say why check 2 failed.
    with tempfile.TemporaryDirectory() as d:
        _write_results(d, m5=85.0, dense=86.0)
        with contextlib.redirect_stdout(io.StringIO()):
            ps.cmd_report(argparse.Namespace(dir=d))
        s = json.load(open(os.path.join(d, "summary.json")))
        md = open(os.path.join(d, "summary.md"), encoding="utf-8").read()
        assert s["verdict"].startswith("HOLD"), f"extra rows changed the verdict: {s['verdict'][:40]}"
        info = {c["check"].split(".")[0]: c for c in s["info"]}
        assert info["2b"]["value"] == "0.988" and info["2b"]["result"] == "pass", f"row 2b: {info.get('2b')}"
        assert info["1b"]["value"] == "1.214" and info["1b"]["result"] == "fail", f"row 1b: {info.get('1b')}"
        assert abs(s["ratios"]["masked 0.05 / dense_linears"] - 85 / 86) < 1e-9
        assert "Check 2 fails only against full FT" in md, "report does not explain the check 2 failure"
    return {"cases": len(cases) + 2}


def test_attention_backend():
    if not CUDA:
        raise SkipTest("needs a CUDA GPU")
    m, a, _ = build(mode="full")
    name = ps.pick_sdpa_for_model(m, 64, "auto")
    assert name in ps.SDPA_ORDER, f"no SDPA backend works ({name})"
    ps.use_sdpa_backend("flash")          # restore defaults for anything that runs after
    for f in (torch.backends.cuda.enable_cudnn_sdp, torch.backends.cuda.enable_mem_efficient_sdp,
              torch.backends.cuda.enable_math_sdp):
        f(True)
    return {"auto_backend": name, "warning": "only the slow math path works" if name == "math" else None}


TESTS = [test_backward_depth, test_masked_gradients, test_matched_baseline, test_sparse_optimizer, test_sparse_dw,
         test_fused_kernel, test_sparse_dw_fused, test_sparse_dw_grouped, test_lora_bf16, test_profiler_breakdown, test_spill_check, test_tilebench, test_arch_supported, test_report_verdicts,
         test_attention_backend]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default="", help="also write the results to this file")
    args = ap.parse_args()
    print(f"selftest on {torch.cuda.get_device_name(0) if CUDA else 'CPU'} | torch {torch.__version__} | "
          f"transformers {ps.versions()['transformers']} | peft {ps.versions()['peft']}")
    results, failed = {}, 0
    for t in TESTS:
        t0 = time.time()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                detail = t()
            status = "PASS"
        except SkipTest as e:
            status, detail = "SKIP", str(e)
        except Exception as e:
            status, detail = "FAIL", f"{type(e).__name__}: {e}"
            failed += 1
            traceback.print_exc()
        results[t.__name__] = {"status": status, "detail": detail, "seconds": round(time.time() - t0, 1)}
        print(f"{status:<5} {t.__name__:<26} {time.time() - t0:5.1f} s   {json.dumps(detail, default=str)[:150]}")
    print(f"\n{len(TESTS) - failed} of {len(TESTS)} checks passed" + ("" if not failed else f", {failed} FAILED"))
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"failed": failed, "results": results}, f, indent=2, default=str)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
