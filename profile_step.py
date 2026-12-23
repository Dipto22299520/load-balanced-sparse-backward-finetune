#!/usr/bin/env python3
"""
profile_step.py - Phase 0 profiling for the sparse W-pass fine-tuning plan.

Sub-commands:

  env    : check the GPU, the software versions, and access to the model.
  step   : run one fine-tuning setup and split GPU time into
           matmul / attention / optimizer / other kernels / idle gaps.
  wave   : time a weight-gradient-shaped matmul while growing the number of
           active 128x128 tiles, to show how throughput depends on tiles vs SMs.
  tilebench : one backward's tile dW work at real tile counts, variant by variant.
  launchcost : CPU time per call of the small operations a training step is made
           of (kernel launches, the grouped W pass, the optimizer write-back), on
           tiny tensors: how fast this host drives the GPU.
  report : read a results folder and print the Phase 0 go / no-go checks.

To run the whole Phase 0 sweep in one go, use run_phase0.py.

Modes for `step`:
  full     all weights trainable (baseline)
  dx_only  all weights frozen, but gradients still flow back through every
           layer (dX only, no dW, no optimizer). This is the SPEED CEILING.
  lora     LoRA on all linear layers (needs `peft`; --lora-impl lean: the same
           adapters without peft's per-layer overhead, no peft needed)
  top_k    only the top K decoder layers trainable
  masked   today's usual sparse FT: every linear weight gets a dense dW,
           then a random block mask zeroes most of it (expect ~no speedup).
           Also prints a tile census (active tiles per weight vs SM count).
  sparse_opt
           masked's tiles and update, but AdamW state and update only for the
           active tiles. The dense dW is still computed.
  sparse_dw
           sparse_opt without the dense dW: frozen weights, and backward computes
           dX plus only the active dW tiles (one batched matmul per weight).
  sparse_dw_fused
           sparse_dw with the fused Triton kernel (tile_kernels.py): reads the tiles'
           X and dY slices in place (no gathered copies) and splits the tokens of
           weights with few tiles across more programs (load balancing). Needs Triton.
           One kernel launch per weight.
  sparse_dw_layer
           sparse_dw_fused with the W pass deferred: backward computes dX at once,
           and each decoder layer's tile dW runs as ONE grouped launch once all 7
           of its weights have their dY (7x fewer launches). Needs Triton.
  sparse_dw_model
           the same with the whole W pass deferred to the end of backward: one
           launch for every tile of the model. Keeps every linear's X and dY alive
           until then. The recommended sparse dW mode.
  The tile modes' optimizer (TileAdamW) writes the updated tiles back into the
  weights with one Triton launch for all of them when Triton works (--writeback
  auto, the default), else with one indexed copy per weight (--writeback loop).
  dense_linears
           dense FT of exactly the weights masked mode trains (every decoder
           nn.Linear weight; embeddings, LM head, norms and biases frozen).
           The matched baseline for masked: same tensors, no mask.

Examples:
  python profile_step.py step --model meta-llama/Llama-3.2-1B --mode full
  python profile_step.py step --model meta-llama/Llama-3.2-1B --mode dx_only
  python profile_step.py step --model meta-llama/Llama-3.2-1B --mode lora
  python profile_step.py step --model meta-llama/Llama-3.2-1B --mode top_k --top-k 4
  python profile_step.py step --model meta-llama/Llama-3.2-1B --mode masked --density 0.05
  python profile_step.py wave --tokens 2048
  python profile_step.py launchcost                   # host CPU speed, ~1 minute
  python profile_step.py step --tiny --mode masked     # smoke test, no download
  python profile_step.py env --model meta-llama/Llama-3.2-1B
  python profile_step.py report --dir results

Needs: torch (a build that supports your GPU), transformers; peft for --mode lora.
Results go to ./results/*.json (and a Chrome trace with --trace).
"""

import argparse
import csv
import functools
import glob
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
import warnings
from collections import defaultdict
from datetime import datetime

import torch
import torch.nn as nn

EXIT_OOM = 3            # run_phase0.py uses this to retry with a smaller config
EXIT_ENV_PROBLEM = 2


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def gpu_info(device, fallback_sms):
    if device.type != "cuda":
        return {"name": "cpu", "sms": fallback_sms}
    p = torch.cuda.get_device_properties(device)
    return {"name": p.name, "sms": p.multi_processor_count,
            "total_mem_gib": round(p.total_memory / 2**30, 2)}


def cublas_version():
    """Version of the cuBLAS library loaded in this process, e.g. '12.9.1' (None if unreadable).
    torch.version.cuda is only the toolkit torch was built with; a separately installed cuBLAS
    (as on the GB10, where 12.8 -> 12.9 changed bf16 matmul speed about 6x) does not show there."""
    if not torch.cuda.is_available():
        return None
    try:
        import ctypes
        if os.name == "nt":
            names = ["cublas64_12.dll", "cublas64_13.dll", "cublas64_11.dll"]
        else:
            names = []
            try:       # the exact file this process mapped, so a system copy can't be picked up instead
                with open("/proc/self/maps") as f:
                    names = sorted({ln.split()[-1] for ln in f if "/libcublas.so" in ln})
            except OSError:
                pass
            names = names or ["libcublas.so.12", "libcublas.so.13"]
        for n in names:
            try:
                lib = ctypes.CDLL(n)
            except OSError:
                continue
            parts = []
            for prop in range(3):          # MAJOR_VERSION, MINOR_VERSION, PATCH_LEVEL
                val = ctypes.c_int()
                if lib.cublasGetProperty(prop, ctypes.byref(val)) != 0:
                    break
                parts.append(str(val.value))
            if len(parts) == 3:
                return ".".join(parts)
    except Exception:
        pass
    return None


def versions():
    v = {"python": platform.python_version(), "torch": torch.__version__,
         "cuda": torch.version.cuda,
         "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
         "cublas": cublas_version()}
    for mod in ("transformers", "peft", "triton"):
        try:
            v[mod] = __import__(mod).__version__
        except Exception:
            v[mod] = None
    return v


def decoder_layers(model):
    """Llama/Qwen/Mistral/Gemma-style HF models keep layers at model.model.layers."""
    base = getattr(model, "model", model)
    layers = getattr(base, "layers", None)
    if layers is None:
        raise SystemExit("Could not find model.model.layers. This script expects a "
                         "Llama-style Hugging Face causal LM.")
    return layers


# ----------------------------------------------------------------------------
# model + modes
# ----------------------------------------------------------------------------

def load_model(args, device):
    from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    if args.tiny:
        cfg = LlamaConfig(vocab_size=1024, hidden_size=256, intermediate_size=1024,
                          num_hidden_layers=4, num_attention_heads=4,
                          num_key_value_heads=2, max_position_embeddings=max(2048, args.seq_len))
        model = LlamaForCausalLM(cfg)
    else:
        import transformers
        from packaging import version
        # transformers >= 4.56 calls it `dtype`; older versions call it `torch_dtype`
        dkey = "dtype" if version.parse(transformers.__version__) >= version.parse("4.56") else "torch_dtype"
        model = AutoModelForCausalLM.from_pretrained(
            args.model, attn_implementation=args.attn, **{dkey: dtype})
    model.to(device=device, dtype=dtype)
    model.config.use_cache = False
    return model


# ----------------------------------------------------------------------------
# attention backend
# ----------------------------------------------------------------------------
# PyTorch's SDPA silently falls back to its "math" path (fp32, ~10x slower) when no fused
# kernel fits. That happens for GQA models (Llama-3.2, Qwen2.5) on builds without
# FlashAttention, e.g. the Windows wheels. The math path adds the same large cost to every
# mode and pulls full / dx_only toward 1, so we pick the backend explicitly and record it.

SDPA_ORDER = ["flash", "cudnn", "efficient", "math"]


def _sdpa_enum(name):
    from torch.nn.attention import SDPBackend
    return {"flash": SDPBackend.FLASH_ATTENTION, "cudnn": SDPBackend.CUDNN_ATTENTION,
            "efficient": SDPBackend.EFFICIENT_ATTENTION, "math": SDPBackend.MATH}[name]


def use_sdpa_backend(name):
    """Allow only this backend for the rest of the process (forward, backward and recompute)."""
    torch.backends.cuda.enable_flash_sdp(name == "flash")
    torch.backends.cuda.enable_cudnn_sdp(name == "cudnn")
    torch.backends.cuda.enable_mem_efficient_sdp(name == "efficient")
    torch.backends.cuda.enable_math_sdp(name == "math")


def pick_sdpa_for_model(model, seq_len, choice="auto"):
    """First backend that runs a short real forward + backward of this model (so masks, GQA and
    head_dim are exactly what training will use). Weights get no gradients during the probe."""
    from torch.nn.attention import sdpa_kernel
    device = next(model.parameters()).device
    ids = torch.randint(0, model.config.vocab_size, (1, min(seq_len, 256)), device=device)
    saved = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in saved:
        p.requires_grad_(False)
    hook = model.get_input_embeddings().register_forward_hook(lambda m, i, o: o.requires_grad_(True))
    try:
        for name in (SDPA_ORDER if choice == "auto" else [choice]):
            try:
                with warnings.catch_warnings(), sdpa_kernel(_sdpa_enum(name)):
                    warnings.simplefilter("ignore")
                    model(input_ids=ids, labels=ids).loss.backward()
                torch.cuda.synchronize()
                return name
            except torch.cuda.OutOfMemoryError:
                raise                       # a real OOM, not "backend unsupported" (exit code 3)
            except RuntimeError:
                continue
        return None
    finally:
        hook.remove()
        for p, rg in saved:
            p.requires_grad_(rg)
        model.zero_grad(set_to_none=True)


def probe_sdpa_for_config(cfg, batch, seq_len, dtype):
    """Cheaper check from the config only (used by `env`, before weights are downloaded)."""
    import torch.nn.functional as F
    from torch.nn.attention import sdpa_kernel
    H = cfg.num_attention_heads
    KV = getattr(cfg, "num_key_value_heads", None) or H
    D = getattr(cfg, "head_dim", None) or cfg.hidden_size // H
    S = min(seq_len, 512)
    q = torch.randn(batch, H, S, D, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(batch, KV, S, D, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(batch, KV, S, D, device="cuda", dtype=dtype, requires_grad=True)
    works = []
    for name in SDPA_ORDER:
        try:
            with warnings.catch_warnings(), sdpa_kernel(_sdpa_enum(name)):
                warnings.simplefilter("ignore")
                F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=KV < H).float().sum().backward()
            torch.cuda.synchronize()
            works.append(name)
        except (RuntimeError, TypeError):
            continue
    return works, {"heads": H, "kv_heads": KV, "head_dim": D, "gqa": KV < H}


TRITON_MODES = ("sparse_dw_fused", "sparse_dw_layer", "sparse_dw_model")   # tile dW from tile_kernels.py
SPARSE_DW_MODES = ("sparse_dw",) + TRITON_MODES                              # frozen W, compact tile parameters
TILE_MODES = ("masked", "sparse_opt") + SPARSE_DW_MODES                     # random block mask (density, block)
TILE_GRAD_HOW = {"sparse_dw": "cublas", "sparse_dw_fused": "fused", "sparse_dw_layer": "layer",
                 "sparse_dw_model": "model"}


def maskable_linears(model, B):
    """The weights masked mode trains: every decoder nn.Linear whose shape divides into B x B tiles.
    Returns ([(name, module)], [skipped descriptions]). dense_linears trains the same list."""
    weights, skipped = [], []
    for name, mod in decoder_layers(model).named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        out_f, in_f = mod.weight.shape
        if out_f % B or in_f % B:
            skipped.append(f"{name} {tuple(mod.weight.shape)}")
        else:
            weights.append((name, mod))
    return weights, skipped


def attach_block_masks(model, args, sms, hook=True):
    """Random block mask on every decoder nn.Linear weight.
    The full dense dW is still computed by autograd; the hook only zeroes it.
    Optimizer state stays full-size. This mimics most current sparse-FT code.

    The active tiles of each weight are also stored as model._block_tiles, a list of
    (weight, tile rows, tile cols, B), for sparse_opt. hook=False (sparse_opt) leaves the gradient
    unmasked: the tile-sparse optimizer never reads it outside the active tiles."""
    B = args.block
    gen = torch.Generator().manual_seed(args.seed)
    census = defaultdict(lambda: {"shape": None, "tiles": 0, "active": 0, "count": 0})
    weights, skipped = maskable_linears(model, B)
    model._block_tiles = []

    for name, mod in weights:
        W = mod.weight
        out_f, in_f = W.shape
        to, ti = out_f // B, in_f // B
        n = to * ti
        k = max(1, round(args.density * n))
        idx = torch.randperm(n, generator=gen)[:k]
        idx_dev = idx.to(W.device)
        model._block_tiles.append((W, idx_dev // ti, idx_dev % ti, B))
        W.requires_grad_(True)
        if hook:
            m = torch.zeros(n, dtype=W.dtype)
            m[idx] = 1
            m = m.view(to, 1, ti, 1).to(W.device)

            def mask_grad(grad, m=m, to=to, ti=ti, B=B):
                return (grad.reshape(to, B, ti, B) * m).reshape(grad.shape)

            W.register_hook(mask_grad)

        kind = name.split(".")[-1]
        c = census[kind]
        c["shape"] = [out_f, in_f]
        c["tiles"] = n
        c["active"] = k
        c["count"] += 1

    table = []
    for kind, c in census.items():
        table.append({"weight": kind, "shape": c["shape"], "tiles_per_weight": c["tiles"],
                      "active_per_weight": c["active"], "n_weights": c["count"],
                      "active_vs_sms": round(c["active"] / sms, 2)})
    return {"tile_census": table, "skipped_not_divisible": skipped}


LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LeanLoRALinear(nn.Module):
    """A frozen nn.Linear plus LoRA, with nothing else in the forward:

        y = x W^T (+ b) + (alpha / r) (x A^T) B^T

    Three matmuls and one scaled add. peft's layer computes the same thing, but goes through a dropout
    module, a ModuleDict lookup, a dtype cast and a separate multiply for every adapted linear. This
    module is the LoRA speed baseline without that overhead (--lora-impl lean). Same init as peft:
    A Kaiming-uniform (a = sqrt 5), B zero. With fp32 adapters and a bf16 model it needs autocast."""

    def __init__(self, base, r, alpha, dtype):
        super().__init__()
        self.base = base
        A = torch.empty(r, base.in_features)
        nn.init.kaiming_uniform_(A, a=5 ** 0.5)
        self.lora_A = nn.Parameter(A.to(device=base.weight.device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=dtype))
        self.scale = alpha / r

    def forward(self, x):
        y = nn.functional.linear(x, self.base.weight, self.base.bias)
        return torch.add(y, nn.functional.linear(nn.functional.linear(x, self.lora_A), self.lora_B), alpha=self.scale)


def attach_lean_lora(model, r, dtype, alpha=None):
    """Replace every LORA_TARGETS linear of the decoder with a LeanLoRALinear (the modules peft adapts with
    the same target list). Returns the adapter parameters, A then B per linear, in module order."""
    params = []
    for layer in decoder_layers(model):
        for parent in list(layer.modules()):
            for name, child in list(parent.named_children()):
                if name in LORA_TARGETS and isinstance(child, nn.Linear):
                    mod = LeanLoRALinear(child, r, alpha if alpha is not None else 2 * r, dtype)
                    setattr(parent, name, mod)
                    params += [mod.lora_A, mod.lora_B]
    return params


def lean_lora_state(model):
    """{module name: {"A": tensor, "B": tensor}} of every LeanLoRALinear, on the CPU (the checkpoint)."""
    return {n: {"A": m.lora_A.detach().cpu(), "B": m.lora_B.detach().cpu()}
            for n, m in model.named_modules() if isinstance(m, LeanLoRALinear)}


def load_lean_lora_state(model, state):
    mods = {n: m for n, m in model.named_modules() if isinstance(m, LeanLoRALinear)}
    if set(mods) != set(state):
        raise ValueError(f"adapter checkpoint has {len(state)} linears, the model has {len(mods)}")
    with torch.no_grad():
        for n, m in mods.items():
            m.lora_A.copy_(state[n]["A"])
            m.lora_B.copy_(state[n]["B"])


def setup_mode(model, args, sms):
    for p in model.parameters():
        p.requires_grad_(False)
    info = {}

    if args.mode == "full":
        for p in model.parameters():
            p.requires_grad_(True)

    elif args.mode == "dx_only":
        # Make the embedding output require grad, so backward runs dX through
        # every layer while no weight gets a gradient.
        model.enable_input_require_grads()

    elif args.mode == "lora" and getattr(args, "lora_impl", "peft") == "lean":
        # the same adapters without peft's per-layer overhead (LeanLoRALinear), in the model dtype
        attach_lean_lora(model, args.lora_r, next(model.parameters()).dtype)
        info["lora_impl"] = "lean"
        info["lora_adapter_dtype"] = str(next(p.dtype for p in model.parameters() if p.requires_grad))

    elif args.mode == "lora":
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0,
                         target_modules=list(LORA_TARGETS),
                         task_type="CAUSAL_LM")
        # peft's default (autocast_adapter_dtype=True) makes the adapters fp32. Without autocast,
        # that runs every LoRA matmul on fp32 SIMT kernels (no tensor cores) and adds bf16<->fp32
        # copies, while every other mode is pure bf16. Keep the adapters in the model dtype.
        model = get_peft_model(model, cfg, autocast_adapter_dtype=False)
        info["lora_impl"] = "peft"
        info["lora_adapter_dtype"] = str(next(p.dtype for p in model.parameters() if p.requires_grad))

    elif args.mode == "top_k":
        layers = decoder_layers(model)
        k = min(args.top_k, len(layers))
        for layer in layers[len(layers) - k:]:
            for p in layer.parameters():
                p.requires_grad_(True)

    elif args.mode == "masked":
        info = attach_block_masks(model, args, sms)

    elif args.mode == "sparse_opt":
        # masked mode's tiles, but AdamW state and update cover only the active tiles (TileAdamW).
        # The dense dW is still computed; it is just never masked or read outside the active tiles.
        info = attach_block_masks(model, args, sms, hook=False)

    elif args.mode in SPARSE_DW_MODES:
        # masked mode's tiles, sparse_opt's optimizer, and no dense dW at all: the weights are frozen,
        # and each linear's backward computes dX densely plus only its active dW tiles (tile_dw, or
        # the Triton kernels: per weight for sparse_dw_fused, deferred and grouped for _layer / _model).
        if args.mode in TRITON_MODES:
            import tile_kernels
            ok, why = tile_kernels.available(group=args.mode != "sparse_dw_fused")
            if not ok:
                print(f"{args.mode}: {why}", file=sys.stderr)
                sys.exit(EXIT_ENV_PROBLEM)
        info = attach_block_masks(model, args, sms, hook=False)
        attach_tile_grads(model, TILE_GRAD_HOW[args.mode])

    elif args.mode == "dense_linears":
        # Same trainable tensors as masked (and the same weight decay, see make_optimizer), no mask.
        # Full FT also trains the embeddings, LM head, norms and biases; masked mode freezes them, and
        # PyTorch skips their dW and optimizer work for free. This baseline takes that out of H1.
        weights, skipped = maskable_linears(model, args.block)
        for _, mod in weights:
            mod.weight.requires_grad_(True)
        info = {"skipped_not_divisible": skipped}

    else:
        raise SystemExit(f"unknown mode {args.mode}")

    if args.grad_ckpt:
        if hasattr(model, "activation_checkpointing_enable"):   # transformers v5+
            model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # Non-reentrant checkpointing does not need inputs that require grad. But transformers
        # (v5 always, for input_ids models) calls enable_input_require_grads() inside the call
        # above. That makes backward run dX through every layer, even frozen ones: for top_k it
        # turns the short backward into a full-depth one, and for lora/masked it adds layer 0's
        # dX. Only dx_only wants it (and enabled it above), so remove it for the other modes.
        if args.mode != "dx_only" and getattr(model, "_require_grads_hook", None) is not None:
            model.disable_input_require_grads()

    # sparse_dw's compact tile parameters are copies of tiles of W, so they don't add to the total
    total = sum(p.numel() for n, p in model.named_parameters() if not n.endswith("tile_params"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info["params_total"] = total
    info["params_with_grad"] = trainable
    if args.mode in TILE_MODES:
        active = sum(r["active_per_weight"] * r["n_weights"] for r in info["tile_census"]) * args.block ** 2
        info["params_actually_trained"] = active
    return model, info


def tile_dw(x2, gy2, rows, cols, B):
    """Weight-gradient tiles dW[r, c] = dY[:, rB:(r+1)B]^T . X[:, cB:(c+1)B] for the active tiles
    only, as a (k, B, B) tensor. The full dW is never formed. x2: (tokens, in), gy2: (tokens, out).
    One batched cuBLAS matmul per weight (k problems of B x B with K = tokens): the reference for
    the sparse W-pass kernels, with no pooling across weights and no load balancing."""
    T = x2.shape[0]
    xg = x2.reshape(T, -1, B).index_select(1, cols)      # (T, k, B)
    gg = gy2.reshape(T, -1, B).index_select(1, rows)     # (T, k, B)
    return torch.bmm(gg.permute(1, 2, 0), xg.permute(1, 0, 2))


class TileGradLinear(torch.autograd.Function):
    """y = x W^T + b with a frozen W. Backward: dX = dY W (dense) and, for the compact `tiles`
    parameter (k, B, B), the active dW tiles from tile_dw. `tiles` is an input only so that
    autograd delivers its gradient; the forward reads W, which TileAdamW keeps in sync with it.
    A kernel that returns None has deferred the tiles (DeferredWPass): it sets tiles.grad itself."""

    @staticmethod
    def forward(ctx, x, weight, tiles, rows, cols, B, bias, kernel=None):
        ctx.save_for_backward(x, weight, rows, cols)
        ctx.B, ctx.kernel = B, kernel or tile_dw
        return nn.functional.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, gy):
        x, weight, rows, cols = ctx.saved_tensors
        gx = gt = None
        if ctx.needs_input_grad[0]:
            gx = gy.matmul(weight)
        if ctx.needs_input_grad[2]:
            gt = ctx.kernel(x.reshape(-1, x.shape[-1]), gy.reshape(-1, gy.shape[-1]), rows, cols, ctx.B)
        return gx, None, gt, None, None, None, None, None


def _tile_grad_forward(mod, x):
    return TileGradLinear.apply(x, mod.weight, mod.tile_params, mod.tile_rows, mod.tile_cols, mod.tile_B, mod.bias,
                                mod.tile_kernel)


class DeferredWPass:
    """The deferred W pass of sparse_dw_layer / sparse_dw_model. TileGradLinear's backward computes dX
    at once (the layer below needs it) but only records X and dY for the tile dW. When every weight of
    a group has reported (sparse_dw_layer: the weights of one decoder layer; sparse_dw_model: every
    weight, i.e. at the end of backward), ONE tile_kernels.TileGroup launch computes all of the group's
    active tiles and adds them to the tile parameters' .grad.
    Anything still pending when backward ends (a weight whose output got no gradient) is flushed by an
    autograd final callback, with the per-weight kernel, and TileAdamW flushes before every step, so
    the optimizer always sees complete gradients.
    CPU cost per backward is kept small (the CPU-bound runs pay for every microsecond): record() only
    stores two tensors, a complete group runs TileGroup's check=False path (validated on the group's
    first launch), and the tile gradients are views of that launch's output.
    Memory: a group's X and dY stay alive until its launch. For a layer that is one layer's worth; for
    the whole model it is every linear's X and dY, but the peak comes earlier (when backward starts,
    with every activation alive), so the measured peak equals sparse_dw_fused's."""

    def __init__(self, groups, B):
        import tile_kernels
        self.tk, self.B = tile_kernels, B
        self.groups = [(mods, tile_kernels.TileGroup([(m.tile_rows, m.tile_cols, m.weight.shape[1], m.weight.shape[0])
                                                      for m in mods], B)) for mods in groups]
        self.params = [[m.tile_params for m in mods] for mods in groups]
        for ps_ in self.params:
            if len({q.dtype for q in ps_}) != 1:
                raise ValueError("DeferredWPass: the weights of a group need one dtype")
        self.xs = [[None] * len(mods) for mods in groups]
        self.gys = [[None] * len(mods) for mods in groups]
        self.count = [0] * len(groups)         # weights recorded per group since its last flush
        self.checked = [False] * len(groups)
        self.armed = False
        self.launches = self.backwards = 0

    def recorder(self, gi, slot):
        return functools.partial(self.record, gi, slot)

    def record(self, gi, slot, x2, gy2, rows, cols, B):
        if not self.armed:                    # first weight of this backward: flush when it ends
            torch.autograd.Variable._execution_engine.queue_callback(self.flush_all)
            self.armed = True
            self.backwards += 1
        xs, gys = self.xs[gi], self.gys[gi]
        if xs[slot] is not None:              # the same weight twice in one backward (a shared module)
            self._add(self.params[gi][slot], self.tk.tile_dw_fused(xs[slot], gys[slot], rows, cols, B))
            self.launches += 1
            self.count[gi] -= 1
        xs[slot] = x2 if x2.is_contiguous() else x2.contiguous()
        gys[slot] = gy2 if gy2.is_contiguous() else gy2.contiguous()
        self.count[gi] += 1
        if self.count[gi] == len(xs):
            self.flush(gi)
        return None                           # no tile gradient through autograd: flush() sets .grad

    @staticmethod
    def _add(p, g):
        if g.dtype != p.dtype:
            g = g.to(p.dtype)
        if p.grad is None:
            p.grad = g
        else:
            p.grad.add_(g)

    def flush(self, gi):
        if not self.count[gi]:
            return
        mods, grp = self.groups[gi]
        xs, gys, params = self.xs[gi], self.gys[gi], self.params[gi]
        if self.count[gi] == len(mods):
            out = grp(xs, gys, check=not self.checked[gi])
            self.checked[gi] = True
            self.launches += 1
            if out.dtype != params[0].dtype:
                out = out.to(params[0].dtype)
            for q, g in zip(params, grp.split(out)):
                if q.grad is None:
                    q.grad = g
                else:
                    q.grad.add_(g)
        else:                                 # part of a group: per-weight kernel for the ones that reported
            for i, (x, g) in enumerate(zip(xs, gys)):
                if x is not None:
                    self._add(params[i], self.tk.tile_dw_fused(x, g, mods[i].tile_rows, mods[i].tile_cols, self.B))
                    self.launches += 1
        self.xs[gi], self.gys[gi], self.count[gi] = [None] * len(mods), [None] * len(mods), 0

    def flush_all(self):
        self.armed = False
        for gi in range(len(self.groups)):
            self.flush(gi)

    def summary(self):
        return {"groups": len(self.groups), "weights_per_group": sorted({len(m) for m, _ in self.groups}),
                "tiles_per_group": sorted({g.n for _, g in self.groups}),
                "launches_per_backward": round(self.launches / self.backwards, 2) if self.backwards else None}


def attach_tile_grads(model, how="cublas"):
    """sparse_dw: freeze every masked weight and give its module a compact (k, B, B) parameter with
    the active tiles' current values. The module's forward becomes TileGradLinear, so backward
    computes only those tiles of dW. model._tile_params lines up with model._block_tiles.
    how: cublas (sparse_dw: tile_dw), fused (sparse_dw_fused: tile_kernels.tile_dw_fused per weight,
    with the visiting order and int32 indices prepared once here), layer / model (sparse_dw_layer /
    sparse_dw_model: DeferredWPass, one grouped launch per decoder layer / per backward)."""
    owner = {id(m.weight): (name, m) for name, m in decoder_layers(model).named_modules() if isinstance(m, nn.Linear)}
    model._tile_params, model._wpass, named = [], None, []
    for W, rows, cols, B in model._block_tiles:
        name, mod = owner[id(W)]
        to, ti = W.shape[0] // B, W.shape[1] // B
        W.requires_grad_(False)
        with torch.no_grad():
            p = nn.Parameter(W.view(to, B, ti, B)[rows, :, cols, :].clone())
        mod.register_parameter("tile_params", p)
        mod.tile_rows, mod.tile_cols, mod.tile_B, mod.tile_kernel = rows, cols, B, None
        if how != "cublas":
            mod.tile_rows, mod.tile_cols = rows.to(torch.int32), cols.to(torch.int32)
        if how == "fused":
            import tile_kernels
            order = tile_kernels.row_major_order(mod.tile_rows, mod.tile_cols, ti)
            mod.tile_kernel = functools.partial(tile_kernels.tile_dw_fused, order=order)
        mod.forward = functools.partial(_tile_grad_forward, mod)
        model._tile_params.append(p)
        named.append((name, mod))
    if how in ("layer", "model"):
        groups = {}
        for name, mod in named:              # names inside model.model.layers start with the layer index
            groups.setdefault(name.split(".")[0] if how == "layer" else "all", []).append(mod)
        groups = list(groups.values())
        model._wpass = DeferredWPass(groups, model._block_tiles[0][3])
        for gi, mods in enumerate(groups):
            for slot, mod in enumerate(mods):
                mod.tile_kernel = model._wpass.recorder(gi, slot)


class TileAdamW:
    """AdamW whose state and update cover only the active B x B tiles of each masked weight.

    Each weight's active tiles live in a (k, B, B) shadow tensor. The shadows are the parameters of
    an ordinary torch.optim.AdamW (fused on CUDA, the same settings as the dense optimizer), so every
    active element gets exactly the update masked mode gives it, and inactive elements never move
    (as in masked mode, where their gradient, moments and weight decay are all zero).
    step(): gather the gradient tiles, run AdamW on the shadows, write the shadows into the weights.
    Optimizer state is k*B*B per weight instead of out*in.
    writeback: loop (one indexed copy per weight: ~110 launches and ~0.6 ms of CPU per step on
    Llama-3.2-1B) or grouped (tile_kernels.TileGroup.scatter: every weight in one Triton launch).
    Both copy the same values.
    sparse_opt: autograd still computes the dense dW, and step() gathers its active tiles.
    sparse_dw: `shadows` are the compact tile parameters, whose gradients autograd fills directly
    (TileGradLinear), so there is no dense dW to gather."""

    def __init__(self, tiles, shadows=None, before_step=None, writeback="loop", **kw):
        self.tiles, made, self.before_step = [], [], before_step
        self.gather = shadows is None         # sparse_opt: gradients come from the dense dW
        with torch.no_grad():
            for i, (W, rows, cols, B) in enumerate(tiles):
                to, ti = W.shape[0] // B, W.shape[1] // B
                s = shadows[i] if shadows is not None else W.view(to, B, ti, B)[rows, :, cols, :].clone()
                made.append(s)
                self.tiles.append((W, rows, cols, to, ti, B, s))
        self.opt = torch.optim.AdamW(made, **kw)
        self.defaults, self.param_groups, self.state = self.opt.defaults, self.opt.param_groups, self.opt.state
        self.writeback, self._scatter = writeback, None
        if writeback == "grouped":
            import tile_kernels
            self._scatter = tile_kernels.TileGroup([(rows, cols, W.shape[1], W.shape[0]) for W, rows, cols, *_ in self.tiles],
                                                   self.tiles[0][5], weights=[t[0] for t in self.tiles], sources=made)
        elif writeback != "loop":
            raise ValueError(f"TileAdamW writeback={writeback!r}: loop or grouped")

    @torch.no_grad()
    def step(self):
        if self.before_step is not None:      # sparse_dw_layer / _model: tiles still pending (normally none)
            self.before_step()
        if self.gather:
            for W, rows, cols, to, ti, B, s in self.tiles:
                if W.grad is not None:        # sparse_opt: gather the tiles from the dense dW
                    s.grad = W.grad.reshape(to, B, ti, B)[rows, :, cols, :]
                    W.grad = None             # the dense dW is not needed any more
        self.opt.step()
        if self._scatter is not None:
            self._scatter.scatter()
            for *_, s in self.tiles:
                s.grad = None
        else:
            for W, rows, cols, to, ti, B, s in self.tiles:
                W.view(to, B, ti, B)[rows, :, cols, :] = s
                s.grad = None

    def zero_grad(self, set_to_none=True):
        for W, *_, s in self.tiles:
            W.grad = None
            s.grad = None


def writeback_mode(args, device):
    """TileAdamW's write-back for --writeback: auto = grouped (one Triton launch) when the Triton kernels
    work on this GPU, else loop."""
    want = getattr(args, "writeback", "auto")
    if want == "loop" or (want == "auto" and device.type != "cuda"):
        return "loop"
    try:
        import tile_kernels
        ok, why = tile_kernels.available(group=True)
        ok = ok and (device.type == "cuda" or tile_kernels.INTERPRET)
    except Exception as ex:                                     # noqa: BLE001  (broken Triton install)
        ok, why = False, f"{type(ex).__name__}: {ex}"
    if ok:
        return "grouped"
    if want == "grouped":
        print(f"--writeback grouped: {why or 'needs a CUDA GPU or TRITON_INTERPRET=1'}", file=sys.stderr)
        sys.exit(EXIT_ENV_PROBLEM)
    return "loop"


def make_optimizer(model, args, device):
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return None
    # masked: decay would move masked-out weights. dense_linears and the tile modes match masked exactly.
    wd = 0.0 if args.mode in ("masked", "dense_linears") + TILE_MODES else 0.01
    kw = {"lr": 1e-5, "weight_decay": wd}
    if device.type == "cuda":
        kw["fused"] = True
    if args.mode == "sparse_opt":
        return TileAdamW(model._block_tiles, writeback=writeback_mode(args, device), **kw)
    if args.mode in SPARSE_DW_MODES:
        wp = getattr(model, "_wpass", None)
        return TileAdamW(model._block_tiles, shadows=model._tile_params,
                         before_step=wp.flush_all if wp is not None else None,
                         writeback=writeback_mode(args, device), **kw)
    return torch.optim.AdamW(params, **kw)


class _NoNvtx:
    def __call__(self, name):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def nvtx_range(enabled):
    """NVTX markers (forward / backward / optimizer) for Nsight Systems timelines."""
    return torch.cuda.nvtx.range if enabled and torch.cuda.is_available() else _NoNvtx()


def train_step(model, opt, ids, nvtx=None):
    nvtx = nvtx or _NoNvtx()
    with nvtx("forward"):
        out = model(input_ids=ids, labels=ids)
    with nvtx("backward"):
        out.loss.backward()
    if opt is not None:
        with nvtx("optimizer"):
            opt.step()
            opt.zero_grad(set_to_none=True)
    return out.loss.detach()


# ----------------------------------------------------------------------------
# kernel classification
# ----------------------------------------------------------------------------

ATTN_KEYS = ("flash", "fmha", "attention", "sdpa", "attn")
MATMUL_KEYS = ("gemm", "cutlass", "xmma", "cublas", "nvjet", "matmul", "gemv", "wgmma", "tile_dw",
               "sm80_", "sm86_", "sm89_", "sm90_", "sm100_", "sm120_", "ampere_", "hopper_")
OPT_KEYS = ("adam", "multi_tensor", "foreach", "fused_adam")


def classify(kernel_name):
    n = kernel_name.lower()
    if any(s in n for s in ATTN_KEYS):
        return "attention"
    if any(s in n for s in MATMUL_KEYS):
        return "matmul"
    if any(s in n for s in OPT_KEYS):
        return "optimizer"
    if "memcpy" in n or "memset" in n:
        return "memcpy/memset"
    return "other"


def gpu_kernel_breakdown(prof):
    """Sum self device time of GPU kernels by category (microseconds)."""
    from torch.autograd import DeviceType
    buckets = defaultdict(float)
    kernels = []
    for evt in prof.key_averages():
        if evt.device_type != DeviceType.CUDA:
            continue
        # record_function ranges (ProfilerStep#, Optimizer.step#AdamW.step, ...) also show up as
        # CUDA events spanning their kernels. Counting them would double the GPU time.
        if getattr(evt, "is_user_annotation", False) or evt.key.startswith("ProfilerStep") \
                or "#" in evt.key:
            continue
        t = getattr(evt, "self_device_time_total", None)
        if t is None:
            t = getattr(evt, "self_cuda_time_total", 0.0)
        if not t:
            continue
        buckets[classify(evt.key)] += t
        kernels.append((t, evt.key, evt.count))
    kernels.sort(reverse=True)
    return dict(buckets), kernels[:15]


# ----------------------------------------------------------------------------
# step command
# ----------------------------------------------------------------------------

def can_spill_to_host():
    """On Windows (and WSL, which uses the Windows driver) the NVIDIA driver can spill GPU memory
    into system RAM instead of raising out-of-memory ("CUDA Sysmem Fallback Policy")."""
    return platform.system() == "Windows" or "microsoft" in platform.release().lower()


def spill_limit_frac():
    """Share of the VRAM free at the start that PyTorch may reserve before a run counts as spilling.
    Windows keeps a 3% safety margin by default. LBSB_SPILL_MARGIN=1.0 drops it, for runs that fit
    just under free VRAM (check step_spread and memcpy time to confirm there is no spill)."""
    if not can_spill_to_host():
        return 1.0
    return float(os.environ.get("LBSB_SPILL_MARGIN", "0.97"))


def check_spill(device, free_at_start, where):
    """Treat 'used more than the free VRAM' as out of memory: with sysmem fallback the run
    would not crash, it would just get several times slower and the timings would be wrong."""
    if device.type != "cuda":
        return
    frac = spill_limit_frac()
    limit = free_at_start * frac
    peak = torch.cuda.max_memory_reserved(device)
    if peak > limit:
        print(f"\nGPU memory reserved by PyTorch peaked at {peak / 2**30:.2f} GiB ({where}), more than the "
              f"{limit / 2**30:.2f} GiB limit ({frac:.0%} of the {free_at_start / 2**30:.2f} GiB of VRAM "
              "that was free at the start). The driver may spill into system RAM, which makes steps much "
              "slower, so this run counts as out of memory. If it only misses the margin, "
              "LBSB_SPILL_MARGIN=1.0 allows up to all of the free VRAM.",
              file=sys.stderr)
        sys.exit(EXIT_OOM)


def cmd_step(args):
    device = get_device()
    torch.manual_seed(args.seed)
    info_gpu = gpu_info(device, args.sms)
    sms = info_gpu["sms"]
    free_at_start = torch.cuda.mem_get_info(device)[0] if device.type == "cuda" else None

    model = load_model(args, device)
    model.train()
    sdpa = None
    if device.type == "cuda" and (args.tiny or args.attn == "sdpa"):
        sdpa = pick_sdpa_for_model(model, args.seq_len, args.sdpa)
        if sdpa is None:
            raise SystemExit(f"SDPA backend '{args.sdpa}' does not run this model on this GPU. "
                             "Use --sdpa auto.")
        use_sdpa_backend(sdpa)
        print(f"attention: SDPA backend '{sdpa}'" + (" (requested)" if args.sdpa != "auto" else " (auto)"))
        if sdpa == "math":
            print("WARNING: attention runs on SDPA's math path (fp32, much slower). That adds the same "
                  "cost to every mode and pulls full / dx_only toward 1. See README, 'Attention backend'.")
    model, info = setup_mode(model, args, sms)
    opt = make_optimizer(model, args, device)
    vocab = model.config.vocab_size
    ids = torch.randint(0, vocab, (args.batch, args.seq_len), device=device)
    tokens = args.batch * args.seq_len
    nvtx = nvtx_range(args.nvtx)

    # warm-up (also lets cuBLAS/attention pick kernels)
    for _ in range(args.warmup):
        train_step(model, opt, ids, nvtx)
    sync(device)
    check_spill(device, free_at_start, "warm-up")

    # clean timing, no profiler
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for i in range(args.steps):
        t0 = time.perf_counter()
        with nvtx(f"step {i}"):
            train_step(model, opt, ids, nvtx)
        sync(device)
        times.append(time.perf_counter() - t0)
    step_s = statistics.median(times)
    check_spill(device, free_at_start, "timed steps")
    peak_gib = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None
    peak_reserved_gib = torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else None

    # profiled steps
    from torch.profiler import ProfilerActivity, profile, schedule
    acts = [ProfilerActivity.CPU]
    if device.type == "cuda":
        acts.append(ProfilerActivity.CUDA)
    active = args.prof_steps
    # repeat=1 matters: with the default repeat=0 the schedule starts a new cycle
    # after the last active step, the profiler throws away the recorded events,
    # and key_averages() comes back empty (0 ms kernel time).
    with profile(activities=acts, schedule=schedule(wait=0, warmup=1, active=active, repeat=1)) as prof:
        for _ in range(1 + active):
            train_step(model, opt, ids)
            sync(device)
            prof.step()

    os.makedirs(args.out, exist_ok=True)
    tag = f"{args.mode}" + (f"_d{args.density}" if args.mode in TILE_MODES else "") + \
          (f"_k{args.top_k}" if args.mode == "top_k" else "") + (f"_{args.tag}" if args.tag else "")
    if args.trace:
        prof.export_chrome_trace(os.path.join(args.out, f"trace_{tag}.json"))

    result = {
        "mode": args.mode, "model": "tiny" if args.tiny else args.model, "gpu": info_gpu,
        "batch": args.batch, "seq_len": args.seq_len, "dtype": args.dtype,
        "grad_ckpt": args.grad_ckpt, "attn": args.attn, "sdpa_backend": sdpa,
        "density": args.density if args.mode in TILE_MODES else None,
        "block": args.block if args.mode in TILE_MODES + ("dense_linears",) else None,
        "top_k": args.top_k if args.mode == "top_k" else None,
        "lora_r": args.lora_r if args.mode == "lora" else None,
        "tag": args.tag, "warmup": args.warmup, "steps": args.steps, "seed": args.seed,
        "versions": versions(), "timestamp": datetime.now().isoformat(timespec="seconds"),
        "step_ms_median": round(step_s * 1e3, 2),
        "step_ms_all": [round(t * 1e3, 2) for t in times],
        "tokens_per_s": round(tokens / step_s, 1),
        "peak_mem_gib": round(peak_gib, 3) if peak_gib is not None else None,
        "peak_reserved_gib": round(peak_reserved_gib, 3) if peak_reserved_gib is not None else None,
        "free_vram_at_start_gib": round(free_at_start / 2**30, 3) if free_at_start is not None else None,
        "spill_limit_frac": spill_limit_frac() if free_at_start is not None else None,
        "step_spread": round(max(times) / step_s, 3),
        **info,
    }
    if args.mode in TRITON_MODES:
        import tile_kernels
        result["tile_kernel"] = tile_kernels.tuned_summary()
    if getattr(model, "_wpass", None) is not None:
        result["wpass"] = model._wpass.summary()
    if isinstance(opt, TileAdamW):
        result["writeback"] = opt.writeback

    print("\n" + "=" * 72)
    print(f"mode={tag}  model={result['model']}  device={info_gpu['name']} ({sms} SMs)")
    pt, pg = info["params_total"], info["params_with_grad"]
    print(f"params with grad: {pg:,} / {pt:,} ({100 * pg / pt:.2f}%)")
    if "params_actually_trained" in info:
        pa = info["params_actually_trained"]
        print(f"params actually trained (unmasked): {pa:,} ({100 * pa / pt:.2f}%)")
    mem = f"{peak_gib:.2f} GiB" if peak_gib is not None else "n/a (cpu)"
    print(f"step time (median of {args.steps}): {step_s * 1e3:.1f} ms | "
          f"tokens/s: {tokens / step_s:,.0f} | peak mem: {mem}")

    if device.type == "cuda":
        buckets, top = gpu_kernel_breakdown(prof)
        kern_ms = sum(buckets.values()) / 1e3 / active
        busy = kern_ms / (step_s * 1e3)
        result["gpu_kernel_ms_per_step"] = round(kern_ms, 2)
        result["gpu_busy_frac_approx"] = round(busy, 3)
        result["breakdown_ms_per_step"] = {k: round(v / 1e3 / active, 2) for k, v in buckets.items()}
        result["top_kernels"] = [{"ms_per_step": round(t / 1e3 / active, 3), "name": n[:120],
                                  "calls": c} for t, n, c in top]
        print(f"GPU kernel time per step: {kern_ms:.1f} ms  "
              f"(busy ~{100 * busy:.0f}%, gaps/launch overhead ~{100 * max(0, 1 - busy):.0f}%)")
        for k, v in sorted(result["breakdown_ms_per_step"].items(), key=lambda x: -x[1]):
            print(f"   {k:<14} {v:9.1f} ms  {100 * v / kern_ms:5.1f}%")
        print("top kernels:")
        for row in result["top_kernels"][:8]:
            print(f"   {row['ms_per_step']:8.2f} ms  x{row['calls']:<5} {row['name'][:80]}")
        print("note: 'busy' compares profiled kernel time with un-profiled wall time; "
              "treat it as approximate.")
    else:
        print("(CPU run: no GPU kernel breakdown. This was a smoke test.)")

    if args.mode in TILE_MODES:
        print(f"\ntile census (block={args.block}, density={args.density}, SMs={sms}):")
        print(f"   {'weight':<10} {'shape':<14} {'tiles':>7} {'active':>7} {'active/SMs':>11}")
        for r in info["tile_census"]:
            shape = f"{r['shape'][0]}x{r['shape'][1]}"
            print(f"   {r['weight']:<10} {shape:<14} {r['tiles_per_weight']:>7} "
                  f"{r['active_per_weight']:>7} {r['active_vs_sms']:>11}")
        if info["skipped_not_divisible"]:
            print(f"   skipped (shape not divisible by {args.block}): "
                  f"{len(info['skipped_not_divisible'])} weights")

    path = os.path.join(args.out, f"step_{tag}.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nsaved {path}")


# ----------------------------------------------------------------------------
# wave command
# ----------------------------------------------------------------------------

def cmd_wave(args):
    device = get_device()
    if device.type != "cuda":
        raise SystemExit("wave needs a CUDA GPU")
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    B, M = args.block, args.tokens
    max_tiles = args.max_tiles or 3 * sms
    dtype = torch.bfloat16

    # dW tile = dY[:, rows]^T @ X[:, cols]  -> (B x B), reduced over M tokens.
    # n active tiles stacked in one column: (n*B x M) @ (M x B).
    # Contiguous slices make this an optimistic lower bound on real gather cost.
    dY = torch.randn(M, max_tiles * B, device=device, dtype=dtype)
    X = torch.randn(M, B, device=device, dtype=dtype)

    def bench(fn, reps):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        return statistics.median(ts)

    # reference: one big dense dW (e.g. up_proj 8192x2048) for peak throughput
    Xb = torch.randn(M, args.in_features, device=device, dtype=dtype)
    dYb = torch.randn(M, args.out_features, device=device, dtype=dtype)
    ms_big = bench(lambda: dYb.t() @ Xb, args.reps)
    tflops_big = 2 * M * args.in_features * args.out_features / (ms_big * 1e-3) / 1e12

    rows = []
    for n in range(1, max_tiles + 1, args.stride):
        a = dY[:, : n * B]
        ms = bench(lambda: a.t() @ X, args.reps)
        tf = 2 * M * (n * B) * B / (ms * 1e-3) / 1e12
        rows.append({"active_tiles": n, "tiles_per_sm": round(n / sms, 3), "ms": round(ms, 4),
                     "tflops": round(tf, 2), "frac_of_dense_peak": round(tf / tflops_big, 3)})

    print("\n" + "=" * 72)
    print(f"GPU {torch.cuda.get_device_name(device)} | SMs={sms} | tokens M={M} | tile={B}")
    print(f"dense reference dW {args.out_features}x{args.in_features}: "
          f"{ms_big:.3f} ms, {tflops_big:.1f} TFLOP/s")
    print(f"{'tiles':>6} {'tiles/SM':>9} {'ms':>9} {'TFLOP/s':>9} {'% of dense':>11}")
    for r in rows:
        if r["active_tiles"] in (1, 2, 4, 8, 16, 32) or r["active_tiles"] % sms in (0, 1) \
                or r["active_tiles"] == rows[-1]["active_tiles"]:
            print(f"{r['active_tiles']:>6} {r['tiles_per_sm']:>9} {r['ms']:>9} "
                  f"{r['tflops']:>9} {100 * r['frac_of_dense_peak']:>10.1f}%")

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"wave_M{M}_B{B}.json")
    with open(path, "w") as f:
        json.dump({"gpu": torch.cuda.get_device_name(device), "sms": sms, "tokens": M, "block": B,
                   "dense_ref": {"shape": [args.out_features, args.in_features], "ms": ms_big,
                                 "tflops": tflops_big}, "rows": rows}, f, indent=2)
    print(f"\nsaved {path} (plot tflops vs active_tiles; look for steps at multiples of {sms})")


# ----------------------------------------------------------------------------
# tilebench command
# ----------------------------------------------------------------------------

def linear_shapes(args):
    """[(name, out, in)] of one decoder layer's nn.Linear weights, and the layer count, from the model
    config only (no weights are downloaded). --tiny uses load_model's tiny Llama."""
    if args.tiny:
        H, I, nh, kv, L = 256, 1024, 4, 2, 4
        hd = H // nh
    else:
        from transformers import AutoConfig
        c = AutoConfig.from_pretrained(args.model)
        H, I, nh, L = c.hidden_size, c.intermediate_size, c.num_attention_heads, c.num_hidden_layers
        kv = getattr(c, "num_key_value_heads", None) or nh
        hd = getattr(c, "head_dim", None) or H // nh
    return [("q_proj", nh * hd, H), ("k_proj", kv * hd, H), ("v_proj", kv * hd, H), ("o_proj", H, nh * hd),
            ("gate_proj", I, H), ("up_proj", I, H), ("down_proj", H, I)], L


def cmd_tilebench(args):
    """The weight-gradient work of one backward pass at masked mode's tile counts, timed kernel by
    kernel (CUDA events, median of --reps). X and dY are random, so no model weights are needed.

      dense         one dW matmul per weight (what masked and sparse_opt compute)
      ideal         active share x dense: the active tiles at dense-matmul efficiency
      per-weight    one batched matmul per weight over its active tiles (sparse_dw's kernel)
      pooled/layer  one batched matmul per layer over all its weights' tiles
      pooled/all    one batched matmul over every tile of the model (the whole W-pass deferred to the
                    end of backward: plan 6.4 with the largest window)
      gathers       the index_select copies sparse_dw makes before its matmuls
      sparse_dw     tile_dw exactly as sparse_dw runs it: gathers + per-weight matmul
      fused         tile_kernels.tile_dw_fused per weight, split=1: reads the tiles in place (no gathers)
      fused+split   the same with split-K load balancing for weights with few tiles (sparse_dw_fused)
      layer         tile_kernels.TileGroup, one launch per decoder layer, split=1 (sparse_dw_layer)
      layer+split   the same with split-K load balancing
      all           one TileGroup launch for every tile of the model, split=1 (sparse_dw_model)
      all+split     the same with split-K load balancing
    The three cuBLAS matmul variants read pre-gathered tiles, so they time the kernels alone; the
    sparse_dw and Triton columns are whole paths and compare directly. The Triton columns need Triton
    and also run at densities where the gathered copies do not fit in memory. Each column is one
    backward's tile dW launched back to back, so at low density it can be bound by the CPU's launch
    rate (per-weight: ~112 launches on Llama-3.2-1B), which is what the grouped columns remove."""
    device = get_device()
    cuda = device.type == "cuda"
    dtype = torch.bfloat16 if cuda else torch.float32      # CPU: only a check (Triton's interpreter needs fp32)
    T, B = args.tokens, args.block
    shapes, L = linear_shapes(args)
    shapes = [s for s in shapes if s[1] % B == 0 and s[2] % B == 0]
    sms = torch.cuda.get_device_properties(device).multi_processor_count if cuda else None
    gname = torch.cuda.get_device_name(device) if cuda else "cpu"
    reps = args.reps if cuda else min(args.reps, 3)

    def bench(fn):
        for _ in range(args.warmup):
            fn()
        if cuda:
            torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            if cuda:
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                fn()
                e.record()
                torch.cuda.synchronize()
                ts.append(s.elapsed_time(e))
            else:
                t0 = time.perf_counter()
                fn()
                ts.append((time.perf_counter() - t0) * 1e3)
        return statistics.median(ts)

    if cuda:
        need = L * sum(o + i for _, o, i in shapes) * T * 2
        free = torch.cuda.mem_get_info(device)[0]
        if need > 0.85 * free:
            print(f"tilebench: X and dY for {L} layers at {T} tokens need {need / 2**30:.1f} GiB, "
                  f"{free / 2**30:.1f} GiB free. Use fewer --tokens.", file=sys.stderr)
            sys.exit(EXIT_OOM)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    xs = [[torch.randn(T, i, device=device, dtype=dtype) for _, o, i in shapes] for _ in range(L)]
    gys = [[torch.randn(T, o, device=device, dtype=dtype) for _, o, i in shapes] for _ in range(L)]
    total_params = L * sum(o * i for _, o, i in shapes)

    def dense():
        for l in range(L):
            for x, gy in zip(xs[l], gys[l]):
                torch.mm(gy.t(), x)

    ms_dense = bench(dense)
    print(f"GPU {gname} | SMs {sms} | {'tiny' if args.tiny else args.model} | {L} layers x {len(shapes)} "
          f"weights | tokens {T} | tile {B} | dense dW {ms_dense:.2f} ms "
          f"({2 * T * total_params / (ms_dense * 1e-3) / 1e12:.1f} TFLOP/s)")

    fused_ok, fused_why, group_ok, group_why = False, "", False, ""
    try:
        import tile_kernels
        fused_ok, fused_why = tile_kernels.available()
        fused_ok = fused_ok and (cuda or tile_kernels.INTERPRET)
        if fused_ok:
            group_ok, group_why = tile_kernels.available(group=True)
    except Exception as ex:                                  # noqa: BLE001  (broken Triton install)
        fused_why = f"{type(ex).__name__}: {ex}"
    if not fused_ok:
        print(f"Triton columns skipped: {fused_why or 'needs a CUDA GPU'}")
    elif not group_ok:
        print(f"grouped columns skipped: {group_why}")

    def rel_err(got, ref):
        return ((got.float() - ref).abs().max() / ref.abs().max()).item()

    rows = []
    for d in args.densities:
        tiles = []                                     # (layer, weight, tile rows, tile cols, k)
        for l in range(L):
            for w, (_, o, i) in enumerate(shapes):
                to, ti = o // B, i // B
                k = max(1, round(d * to * ti))
                idx = torch.randperm(to * ti, generator=gen)[:k].to(device)
                tiles.append((l, w, idx // ti, idx % ti, k))
        K = sum(t[4] for t in tiles)
        frac = K * B * B / total_params
        row = {"density": d, "active_tiles": K, "active_frac": round(frac, 5), "dense_ms": ms_dense,
               "ideal_ms": frac * ms_dense}
        # the active tiles of layer 0's weights, from the dense dW: every variant is checked against them
        refs = [(gys[0][w].float().t() @ xs[0][w].float()).reshape(o // B, B, i // B, B)[r, :, c, :]
                for (_, w, r, c, _), (_, o, i) in zip(tiles[:len(shapes)], shapes)]
        row.update(_tilebench_gathered(args, d, tiles, xs, gys, shapes, refs, bench, rel_err, cuda, device, dtype, L))
        if fused_ok:
            fargs = []
            for l, w, r, c, k in tiles:
                r32, c32 = r.to(torch.int32), c.to(torch.int32)
                fargs.append((xs[l][w], gys[l][w], r32, c32,
                              tile_kernels.row_major_order(r32, c32, shapes[w][2] // B)))
            worst = 0.0
            for (x, gy, r32, c32, od), ref in zip(fargs[:len(shapes)], refs):
                for split in (1, "auto"):
                    got = tile_kernels.tile_dw_fused(x, gy, r32, c32, B, order=od, split=split)
                    worst = max(worst, rel_err(got, ref))
            nw = len(shapes)
            if group_ok:
                # the deferred W pass: one launch per layer, or one for the whole model
                spec = [(a[2], a[3], shapes[t[1]][2], shapes[t[1]][1]) for a, t in zip(fargs, tiles)]
                lgroups = [tile_kernels.TileGroup(spec[l * nw:(l + 1) * nw], B) for l in range(L)]
                agroup = tile_kernels.TileGroup(spec, B)
                lx = [[a[0] for a in fargs[l * nw:(l + 1) * nw]] for l in range(L)]
                lg = [[a[1] for a in fargs[l * nw:(l + 1) * nw]] for l in range(L)]
                ax, ag = [a[0] for a in fargs], [a[1] for a in fargs]
                for split in (1, "auto"):
                    for got, ref in zip(lgroups[0].split(lgroups[0](lx[0], lg[0], split=split)), refs):
                        worst = max(worst, rel_err(got, ref))
                    for got, ref in zip(agroup.split(agroup(ax, ag, split=split))[:nw], refs):
                        worst = max(worst, rel_err(got, ref))
                    for got, ref in zip(agroup.split(agroup(ax, ag, split=split, check=False))[:nw], refs):
                        worst = max(worst, rel_err(got, ref))
            if worst >= 1e-2:
                raise SystemExit(f"tilebench: a Triton kernel differs from the dense dW by {worst:.2e} "
                                 "(limit 1e-2)")

            def fused(split):
                def run():
                    for x, gy, r32, c32, od in fargs:
                        tile_kernels.tile_dw_fused(x, gy, r32, c32, B, order=od, split=split)
                return run
            row.update({"fused_ms": bench(fused(1)), "fused_split_ms": bench(fused("auto")),
                        "fused_max_rel_err": float(f"{worst:.2e}")})
            if group_ok:
                def grouped(per_layer, split):              # as the training path calls them
                    def run():
                        if per_layer:
                            for l in range(L):
                                lgroups[l](lx[l], lg[l], split=split, check=False)
                        else:
                            agroup(ax, ag, split=split, check=False)
                    return run
                row.update({"layer_ms": bench(grouped(True, 1)), "layer_split_ms": bench(grouped(True, "auto")),
                            "all_ms": bench(grouped(False, 1)), "all_split_ms": bench(grouped(False, "auto"))})
                del lgroups, agroup, lx, lg, ax, ag
            del fargs
        if cuda:
            torch.cuda.empty_cache()
        rows.append(row)

    def eff(r, k):
        if r.get(k) is None:
            return "n/a"
        return f"{r[k]:.2f} ({100 * r['ideal_ms'] / r[k]:.0f}%)"

    def ms(r, k):
        return "n/a" if r.get(k) is None else f"{r[k]:.2f}"
    print(f"\nms per backward; (x%) = ideal / measured, i.e. efficiency against dense matmul speed")
    print("cuBLAS")
    print(f"{'density':>7} {'tiles':>6} {'ideal':>7} {'per-weight':>13} {'pooled/layer':>13} {'pooled/all':>13} "
          f"{'gathers':>8} {'sparse_dw':>10}")
    for r in rows:
        print(f"{r['density']:>7g} {r['active_tiles']:>6} {r['ideal_ms']:>7.2f} {eff(r, 'per_weight_ms'):>13} "
              f"{eff(r, 'pooled_layer_ms'):>13} {eff(r, 'pooled_all_ms'):>13} {ms(r, 'gathers_ms'):>8} "
              f"{ms(r, 'sparse_dw_ms'):>10}")
        if "skipped" in r:
            print(f"{'':>7} bmm columns skipped: {r['skipped']}")
    print("per-weight / pooled: cuBLAS bmm on pre-gathered tiles (kernel only). sparse_dw: gathers + per-weight bmm.")
    if fused_ok:
        tcols = ["fused_ms", "fused_split_ms", "layer_ms", "layer_split_ms", "all_ms", "all_split_ms"]
        print("\nTriton (tile_kernels.py, tiles read in place)")
        print(f"{'density':>7} {'tiles':>6} {'ideal':>7} " + " ".join(
            f"{c[:-3].replace('_split', '+split'):>13}" for c in tcols))
        for r in rows:
            print(f"{r['density']:>7g} {r['active_tiles']:>6} {r['ideal_ms']:>7.2f} "
                  + " ".join(f"{eff(r, c):>13}" for c in tcols))
        print("fused: one launch per weight. layer: one per decoder layer. all: one for the model. "
              "+split: split-K load balancing.")
        print("kernel configs (tuned, or from the cache file):")
        for t in tile_kernels.tuned_summary():
            print(f"   {t['kernel']:>6} tiles {t['tiles']:>6} weights {t['weights']:>4} split mode {t['split_mode']:>4}: "
                  f"BM {t['BM']} BK {t['BK']} warps {t['warps']} stages {t['stages']} split {t['split']}  "
                  f"{t['ms']} ms ({t['source']})")
    os.makedirs(args.out, exist_ok=True)
    name = "tiny" if args.tiny else re.sub(r"[^a-z0-9.]+", "-", args.model.split("/")[-1].lower())
    path = os.path.join(args.out, f"tilebench_{name}_M{T}_B{B}.json")
    with open(path, "w") as f:
        json.dump({"gpu": gname, "sms": sms, "model": "tiny" if args.tiny else args.model, "layers": L,
                   "shapes": shapes, "tokens": T, "block": B, "reps": reps, "versions": versions(),
                   "timestamp": datetime.now().isoformat(timespec="seconds"), "rows": rows,
                   "fused": {"available": fused_ok, "why_not": None if fused_ok else fused_why,
                             "group_available": group_ok, "group_why_not": None if group_ok else group_why,
                             "configs": tile_kernels.tuned_summary() if fused_ok else []}}, f, indent=2)
    print(f"\nsaved {path}")


WIN_CPU_COUNTERS = [r"\Processor(_Total)\% Processor Time",
                    r"\Processor Information(_Total)\% Processor Performance",
                    r"\Processor Information(_Total)\Processor Frequency"]
WIN_CPU_KEYS = ["load_pct", "performance_pct", "base_mhz"]


def win_cpu_sample(samples=3):
    """Windows' CPU counters over a few seconds (typeperf), averaged: load %, performance % (the actual
    clock over the base clock: well below 100 means power settings or heat hold the CPU back), base
    MHz. {} when typeperf is missing or the counter names differ (non-English Windows)."""
    if platform.system() != "Windows":
        return {}
    try:
        out = subprocess.run(["typeperf", *WIN_CPU_COUNTERS, "-sc", str(samples), "-si", "1"],
                             capture_output=True, text=True, timeout=30 + 2 * samples).stdout
        rows = list(csv.reader([x for x in out.splitlines() if x.startswith('"')]))[1:]
        cols = list(zip(*[[float(v) for v in r[1:]] for r in rows if len(r) == 4 and all(v.strip() for v in r[1:])]))
        return {k: round(sum(c) / len(c), 1) for k, c in zip(WIN_CPU_KEYS, cols)}
    except Exception:                                           # noqa: BLE001
        return {}


def cpu_info():
    """The host CPU: name, cores, Python's view of the clock, the Windows power plan and counters."""
    info = {"name": platform.processor() or platform.machine(), "logical_cores": os.cpu_count(),
            "torch_threads": torch.get_num_threads()}
    try:
        if platform.system() == "Windows":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            info["name"] = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        elif os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo") as f:
                txt = f.read()
            m = re.search(r"model name\s*:\s*(.+)", txt)
            if m:
                info["name"] = m.group(1).strip()
            mhz = [float(x) for x in re.findall(r"cpu MHz\s*:\s*([\d.]+)", txt)]
            if mhz:
                info["mhz_mean_now"] = round(sum(mhz) / len(mhz))
    except Exception:                                           # noqa: BLE001
        pass
    try:
        import psutil
        info["load_pct"] = psutil.cpu_percent(interval=0.5)
    except Exception:                                           # noqa: BLE001
        pass
    try:                                                        # which logical processors this process may use
        if platform.system() == "Windows":
            import ctypes
            from ctypes import wintypes
            k = ctypes.WinDLL("kernel32")
            k.GetCurrentProcess.restype = wintypes.HANDLE
            k.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t),
                                                 ctypes.POINTER(ctypes.c_size_t)]
            pm, sm = ctypes.c_size_t(), ctypes.c_size_t()
            if k.GetProcessAffinityMask(k.GetCurrentProcess(), ctypes.byref(pm), ctypes.byref(sm)):
                info["affinity"] = f"{bin(pm.value).count('1')} of {bin(sm.value).count('1')} ({pm.value:#x})"
        elif hasattr(os, "sched_getaffinity"):
            info["affinity"] = f"{len(os.sched_getaffinity(0))} of {os.cpu_count()}"
    except Exception:                                           # noqa: BLE001
        pass
    if platform.system() == "Windows":
        try:
            out = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=10).stdout
            m = re.search(r"\(([^)]+)\)\s*$", out.strip())
            info["power_plan"] = m.group(1) if m else out.strip()
        except Exception:                                       # noqa: BLE001
            pass
        info.update(win_cpu_sample())
    return info


def cmd_launchcost(args):
    """CPU time per call of the small operations a training step is made of, on tiny tensors so the GPU
    never holds the CPU up: what this host spends to drive the GPU. Steps that are bound by this
    (Qwen-1.5B at batch 1 in the night runs) slow down when the host does, while the GPU's own speed
    does not change, so compare these numbers between runs and machines to tell a slow host from a
    slow GPU. Each item: a few calls back to back (at most ~400 kernel launches, so the launch queue
    never fills), timed with perf_counter, then a synchronize; median over the rounds, in microseconds.
    The 112-weight items match Llama-3.2-1B (16 layers x 7 linears)."""
    device = get_device()
    cuda = device.type == "cuda"
    dt = torch.bfloat16 if cuda else torch.float32
    calls = args.calls if cuda else min(args.calls, 4)
    rounds = args.rounds if cuda else 1
    gname = torch.cuda.get_device_name(device) if cuda else "cpu"
    before = cpu_info()
    print(f"host: {before.get('name')} | {before.get('logical_cores')} logical cores | "
          + " | ".join(f"{k} {before[k]}" for k in ("affinity", "power_plan", "load_pct", "performance_pct", "base_mhz")
                       if k in before) + f" | GPU {gname}")
    items = []

    def timeit(name, fn, what, ops=1, launches=1):
        n = max(1, min(calls, 400 // max(1, launches)))       # calls per round
        r = max(rounds, min(200, calls // n))                  # rounds: about `calls` calls in all
        fn()
        if cuda:
            torch.cuda.synchronize()
        per = []
        for _ in range(r):
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            per.append((time.perf_counter() - t0) / n * 1e6)
            if cuda:
                torch.cuda.synchronize()
        x = {"name": name, "us": round(statistics.median(per), 2), "min_us": round(min(per), 2), "ops": ops,
             "us_per_op": round(statistics.median(per) / ops, 3), "calls": n * r, "what": what}
        items.append(x)
        print(f"{name:>20} {x['us']:>9.1f} us/call {x['us_per_op']:>8.2f} us/op   {what}")

    print(f"{'item':>20} {'median':>9} {'':>7} {'':>8}")
    timeit("python", lambda: sum(range(1000)), "pure Python, sum(range(1000)): the host's single-thread speed",
           launches=0)
    a = torch.zeros(16)
    timeit("torch_cpu_op", lambda: a.add_(1), "one PyTorch op on a CPU tensor (dispatcher, no CUDA)", launches=0)
    if cuda:
        g = torch.zeros(16, device=device)
        timeit("cuda_op", lambda: g.add_(1), "one tiny CUDA kernel launched by PyTorch")
        src = torch.randn(64, 64, device=device, dtype=dt)
        idx = torch.arange(8, device=device)
        timeit("index_select", lambda: torch.index_select(src, 0, idx), "one index_select (a sparse_dw gather)")
        a3 = torch.randn(4, 32, 32, device=device, dtype=dt)
        timeit("bmm", lambda: torch.bmm(a3, a3), "one small cuBLAS bmm (a sparse_dw tile matmul)")
        timeit("sync", torch.cuda.synchronize, "torch.cuda.synchronize() with nothing queued (round trip)",
               launches=0)

    B, T = 64, 64
    tk = None
    try:
        import tile_kernels
        if tile_kernels.available(group=True)[0] and (cuda or tile_kernels.INTERPRET):
            tk = tile_kernels
    except Exception:                                           # noqa: BLE001
        pass

    def weights(nw):
        """nw weights of 128 x 128 with one active 64 x 64 tile each, and their X, dY, tile tensors."""
        r = torch.tensor([0], device=device, dtype=torch.int32)
        c = torch.tensor([1], device=device, dtype=torch.int32)
        return ([(r, c, 128, 128) for _ in range(nw)],
                [torch.randn(T, 128, device=device, dtype=dt) for _ in range(nw)],
                [torch.randn(T, 128, device=device, dtype=dt) for _ in range(nw)],
                [torch.zeros(128, 128, device=device, dtype=dt) for _ in range(nw)],
                [torch.randn(1, B, B, device=device, dtype=dt) for _ in range(nw)])

    if tk is not None:
        spec, xs, gys, Ws, srcs = weights(1)
        order = tk.row_major_order(spec[0][0], spec[0][1], 2)
        timeit("fused_1w", lambda: tk.tile_dw_fused(xs[0], gys[0], spec[0][0], spec[0][1], B, order=order, split=1),
               "tile_dw_fused, one weight (one sparse_dw_fused launch; ~112 per backward)")
        for nw, mode in ((7, "sparse_dw_layer"), (112, "sparse_dw_model")):
            spec, xs, gys, Ws, srcs = weights(nw)
            grp = tk.TileGroup(spec, B, weights=Ws, sources=srcs)
            timeit(f"group_{nw}", functools.partial(grp, xs, gys, split=1, check=False),
                   f"TileGroup over {nw} weights, check=False (one {mode} launch)", ops=nw, launches=2)
            timeit(f"group_{nw}_checked", functools.partial(grp, xs, gys, split=1),
                   "the same with check=True (inputs validated)", ops=nw, launches=2)
        out = grp(xs, gys, split=1, check=False)
        params = [nn.Parameter(torch.zeros(1, B, B, device=device, dtype=dt)) for _ in range(112)]

        def set_grads():
            for q, g_ in zip(params, grp.split(out)):
                q.grad = g_
        timeit("set_grad_112", set_grads, "split a launch's output and set 112 .grad (DeferredWPass.flush)",
               ops=112, launches=0)
        timeit("scatter_112", grp.scatter, "TileGroup.scatter: the write-back of 112 weights in one launch "
               "(--writeback grouped)", ops=112)
    r64, c64 = torch.tensor([0], device=device), torch.tensor([1], device=device)
    Wl = [torch.zeros(128, 128, device=device, dtype=dt) for _ in range(112)]
    sl = [torch.randn(1, B, B, device=device, dtype=dt) for _ in range(112)]

    def writeback_loop():
        for W, s_ in zip(Wl, sl):
            W.view(2, B, 2, B)[r64, :, c64, :] = s_
    timeit("writeback_loop_112", writeback_loop, "the write-back as one indexed copy per weight, 112 weights "
           "(--writeback loop)", ops=112, launches=224)
    if cuda:
        ps112 = [nn.Parameter(torch.zeros(1, B, B, device=device, dtype=dt)) for _ in range(112)]
        for q in ps112:
            q.grad = torch.randn_like(q)
        opt112 = torch.optim.AdamW(ps112, lr=1e-5, weight_decay=0.0, fused=True)
        timeit("adamw_112", opt112.step, "fused AdamW step over 112 tile tensors (TileAdamW's step)", ops=112,
               launches=8)
        flat = nn.Parameter(torch.zeros(112, B, B, device=device, dtype=dt))
        flat.grad = torch.randn_like(flat)
        opt1 = torch.optim.AdamW([flat], lr=1e-5, weight_decay=0.0, fused=True)
        timeit("adamw_1", opt1.step, "fused AdamW step over the same tiles as one tensor", launches=8)
    after = cpu_info()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"launchcost{'_' + args.tag if args.tag else ''}.json")
    with open(path, "w") as f:
        json.dump({"gpu": gname, "cpu_before": before, "cpu_after": after, "items": items,
                   "triton": tk is not None, "versions": versions(),
                   "timestamp": datetime.now().isoformat(timespec="seconds")}, f, indent=2)
    print(f"\nsaved {path}")


def _tilebench_gathered(args, d, tiles, xs, gys, shapes, refs, bench, rel_err, cuda, device, dtype, L):
    """tilebench's cuBLAS columns: bmm on pre-gathered tiles (per weight, per layer, all at once),
    the gathers alone, and sparse_dw's tile_dw. Returns the row fields, or {"skipped": why}."""
    T, B = args.tokens, args.block
    K = sum(t[4] for t in tiles)
    if cuda:
        # Check before allocating: on Windows an allocation past free VRAM can spill silently into
        # system RAM instead of failing, and every timing after it would be wrong.
        torch.cuda.empty_cache()
        need = (2 * K * B * T + K * B * B) * 2           # A, X and the pooled output, bf16
        free = torch.cuda.mem_get_info(device)[0]
        if need > 0.85 * free:
            msg = f"needs {need / 2**30:.1f} GiB for the gathered tiles, {free / 2**30:.1f} GiB free"
            print(f"density {d:g}: {msg}, bmm columns skipped")
            return {"skipped": msg}
    A = X = None
    try:
        A = torch.empty(K, B, T, device=device, dtype=dtype)       # dY tiles, transposed
        X = torch.empty(K, T, B, device=device, dtype=dtype)
        spans, off = [], 0
        for l, w, r, c, k in tiles:
            A[off:off + k] = gys[l][w].reshape(T, -1, B).index_select(1, r).permute(1, 2, 0)
            X[off:off + k] = xs[l][w].reshape(T, -1, B).index_select(1, c).permute(1, 0, 2)
            spans.append((off, off + k))
            off += k
        layer_spans = [(spans[l * len(shapes)][0], spans[(l + 1) * len(shapes) - 1][1]) for l in range(L)]

        # correctness on layer 0: every variant gives the dense dW's active tiles
        pooled = torch.bmm(A, X)
        worst = 0.0
        for (l, w, r, c, k), (a, b), ref in zip(tiles[:len(shapes)], spans[:len(shapes)], refs):
            for got in (torch.bmm(A[a:b], X[a:b]), pooled[a:b], tile_dw(xs[l][w], gys[l][w], r, c, B)):
                worst = max(worst, rel_err(got, ref))
        del pooled
        if worst >= 1e-2:
            raise SystemExit(f"tilebench: tile dW differs from the dense dW by {worst:.2e} (limit 1e-2)")

        def per_weight():
            for a, b in spans:
                torch.bmm(A[a:b], X[a:b])

        def pooled_layer():
            for a, b in layer_spans:
                torch.bmm(A[a:b], X[a:b])

        def pooled_all():
            torch.bmm(A, X)

        def gathers():
            for l, w, r, c, _ in tiles:
                gys[l][w].reshape(T, -1, B).index_select(1, r)
                xs[l][w].reshape(T, -1, B).index_select(1, c)

        def sparse_dw_path():
            for l, w, r, c, _ in tiles:
                tile_dw(xs[l][w], gys[l][w], r, c, B)

        return {"per_weight_ms": bench(per_weight), "pooled_layer_ms": bench(pooled_layer),
                "pooled_all_ms": bench(pooled_all), "gathers_ms": bench(gathers),
                "sparse_dw_ms": bench(sparse_dw_path),
                "launches": {"per_weight": len(spans), "pooled_layer": L, "pooled_all": 1},
                "gathered_gib": round((A.numel() + X.numel()) * A.element_size() / 2**30, 2),
                "max_rel_err": float(f"{worst:.2e}")}
    except torch.cuda.OutOfMemoryError:
        print(f"density {d:g}: out of memory for the pre-gathered tiles ({K} tiles), bmm columns skipped")
        return {"skipped": "out of memory"}
    finally:
        del A, X


# ----------------------------------------------------------------------------
# env command
# ----------------------------------------------------------------------------

def _nvidia_smi(fields, query="--query-gpu"):
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        p = subprocess.run([exe, f"{query}={fields}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30)
    except Exception:
        return None
    if p.returncode != 0:
        return None
    return [[x.strip() for x in line.split(",")] for line in p.stdout.splitlines() if line.strip()]


def arch_supported(cc, arch_list):
    """True if this torch build has code that runs on compute capability `cc`.
    A cubin for sm_XY runs on sm_XZ when Z >= Y (same major), and PTX (compute_XY) JIT-compiles
    for newer GPUs. PyTorch wheels ship sm_86 but not sm_89; sm_86 code runs on Ada (sm_89)."""
    major, minor = cc
    for a in arch_list:
        kind, _, num = a.partition("_")
        if not num.isdigit():
            continue
        n = int(num)
        if kind == "sm" and n // 10 == major and n % 10 <= minor:
            return True
        if kind == "compute" and n <= major * 10 + minor:
            return True
    return False


def cmd_env(args):
    problems, warnings = [], []
    v = versions()
    report = {"versions": v, "platform": f"{platform.system()} {platform.release()}"}
    print("=" * 72)
    print(f"python {v['python']} on {report['platform']}")
    print(f"torch {v['torch']} (CUDA {v['cuda']}, cuDNN {v['cudnn']}, cuBLAS loaded {v['cublas'] or 'unknown'}) "
          f"| transformers {v['transformers']} "
          f"| peft {v['peft']} | triton {v['triton']}")
    if v["transformers"] is None:
        problems.append("transformers is not installed: pip install -r requirements.txt")
    if v["peft"] is None:
        warnings.append("peft is not installed, so --mode lora will fail: pip install -r requirements.txt")
    if v["triton"] is None:
        warnings.append("triton is not installed. Phase 0 does not need it; the kernels (weeks 4+) will.")

    if not torch.cuda.is_available():
        problems.append("PyTorch cannot see a CUDA GPU. Install a CUDA build of torch that matches "
                        "the driver (README, 'Setup').")
    else:
        # ask nvidia-smi before this process does any GPU work, so utilisation is other people's
        smi = _nvidia_smi("utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks.max.sm,driver_version")
        apps = _nvidia_smi("pid,process_name,used_memory", query="--query-compute-apps")
        p = torch.cuda.get_device_properties(0)
        cc = torch.cuda.get_device_capability(0)
        free, total = torch.cuda.mem_get_info(0)
        report["gpu"] = {"name": p.name, "sms": p.multi_processor_count, "cc": f"sm_{cc[0]}{cc[1]}",
                         "total_gib": round(total / 2**30, 2), "free_gib": round(free / 2**30, 2),
                         "bf16": torch.cuda.is_bf16_supported(), "count": torch.cuda.device_count()}
        print(f"GPU 0: {p.name} | {p.multi_processor_count} SMs | sm_{cc[0]}{cc[1]} | "
              f"{total / 2**30:.1f} GiB total, {free / 2**30:.1f} GiB free | "
              f"bf16 {'yes' if torch.cuda.is_bf16_supported() else 'NO'}")
        if torch.cuda.device_count() > 1:
            print(f"   {torch.cuda.device_count()} GPUs visible. The scripts use GPU 0; "
                  "pick another with CUDA_VISIBLE_DEVICES=<index>.")
        if smi:
            util, temp, power, clk, clk_max, drv = (smi[0] + [""] * 6)[:6]
            report["gpu"].update({"driver": drv, "util_pct": util, "sm_clock_mhz": clk,
                                  "sm_clock_max_mhz": clk_max})
            print(f"   driver {drv} | utilisation {util}% | {temp} C | {power} W | "
                  f"SM clock {clk}/{clk_max} MHz")
            if util.isdigit() and int(util) > 10:
                warnings.append(f"the GPU is already {util}% busy. Timings will be noisy; wait until "
                                "it is idle (check nvidia-smi).")
        others = [a for a in (apps or []) if a and a[0] != str(os.getpid())]
        if others:
            print("   other processes on the GPU:")
            for a in others:   # basename only: full paths on a shared machine show other users' homes
                name = re.split(r"[\\/]", a[1])[-1] if len(a) > 1 else "?"
                print(f"      pid {a[0]:<8} {name[:40]:<40} {a[2] if len(a) > 2 else ''} MiB")
        used_by_others = (total - free) / 2**30
        if used_by_others > 2.0:
            warnings.append(f"{used_by_others:.1f} GiB of GPU memory is already in use. Full FT may run "
                            "out of memory, and shared use makes timings noisy.")

        if not arch_supported(cc, torch.cuda.get_arch_list()):
            problems.append(f"this torch build has no kernels for sm_{cc[0]}{cc[1]} "
                            f"(it has {' '.join(torch.cuda.get_arch_list())}). Install a newer CUDA build.")
        elif not torch.cuda.is_bf16_supported():
            problems.append("this GPU has no bf16 support. Use --dtype fp32 (and say so in results).")
        else:
            try:
                a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
                (a @ a).float().sum().item()
                torch.cuda.synchronize()
            except Exception as e:
                problems.append(f"a bf16 matmul failed on the GPU: {type(e).__name__}: {e}")

    if args.model and not args.skip_model and v["transformers"] is not None:
        try:
            from transformers import AutoConfig
            cfg = AutoConfig.from_pretrained(args.model)
            report["model"] = {"id": args.model, "layers": cfg.num_hidden_layers,
                               "hidden": cfg.hidden_size, "intermediate": cfg.intermediate_size,
                               "vocab": cfg.vocab_size}
            print(f"model {args.model}: reachable | {cfg.num_hidden_layers} layers, hidden "
                  f"{cfg.hidden_size}, intermediate {cfg.intermediate_size}, vocab {cfg.vocab_size}")
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                works, shape = probe_sdpa_for_config(cfg, 2, 1024, torch.bfloat16)
                report["sdpa"] = {"works": works, **shape}
                print(f"   attention: {shape['heads']} heads, {shape['kv_heads']} kv heads, head_dim "
                      f"{shape['head_dim']}{' (GQA)' if shape['gqa'] else ''} | SDPA backends that run "
                      f"it: {', '.join(works) or 'none'} | auto picks: {works[0] if works else 'none'}")
                if works and works[0] == "math":
                    warnings.append("only SDPA's math path (fp32, ~10x slower) runs this model's attention "
                                    "here. Every mode gets the same extra cost, which pulls full / dx_only "
                                    "toward 1. Use a Linux PyTorch build (has FlashAttention) if you can.")
        except Exception as e:
            first = (str(e).strip().splitlines() or [""])[0][:300]
            problems.append(
                f"cannot read the config of {args.model} ({type(e).__name__}: {first})\n"
                "      Gated model (Llama)? Accept the license on its Hugging Face page, then log in with\n"
                "      `hf auth login` (older huggingface_hub: `huggingface-cli login`). No network on the\n"
                "      GPU machine? Download the model elsewhere and set HF_HOME. Or use Qwen/Qwen2.5-1.5B.")

    for w in warnings:
        print(f"WARNING: {w}")
    for pr in problems:
        print(f"PROBLEM: {pr}")
    print("environment OK" if not problems else f"{len(problems)} problem(s) to fix before profiling")
    report["warnings"], report["problems"] = warnings, problems
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2)
    if problems:
        sys.exit(EXIT_ENV_PROBLEM)


# ----------------------------------------------------------------------------
# report command
# ----------------------------------------------------------------------------

# Phase 0 go / no-go thresholds (plan, section 5)
GO_CEILING = 1.25        # full / dx_only must be at least this
NOGO_CEILING = 1.2       # below this the ceiling is too low: stop or pivot
H1_MASKED_VS_FULL = 0.9  # masked-5% step time must be at least this fraction of full FT
H1_DENSITY = 0.05
H2_FRAC = 0.5            # wave: throughput at <= SM-count tiles must stay below this fraction


def _load_results(d, pattern):
    files = sorted(glob.glob(os.path.join(d, pattern)), key=os.path.getmtime)
    out = []
    for f in files:
        try:
            with open(f) as fh:
                r = json.load(fh)
        except Exception as e:
            print(f"skipping {f}: {e}")
            continue
        r["_file"] = os.path.basename(f)
        out.append(r)
    return out


def _label(r):
    """Run label. Fills density / top_k from the file name for results from older script versions."""
    m, f = r["mode"], r["_file"]
    if m in TILE_MODES and r.get("density") is None:
        mm = re.search(r"_d([0-9.]+?)(?:_|\.json$)", f)
        r["density"] = float(mm.group(1)) if mm else None
    if m == "top_k" and r.get("top_k") is None:
        mm = re.search(r"_k(\d+)", f)
        r["top_k"] = int(mm.group(1)) if mm else None
    base = {"masked": f"masked {r.get('density'):g}" if r.get("density") is not None else "masked",
            "sparse_opt": f"sparse_opt {r.get('density'):g}" if r.get("density") is not None else "sparse_opt",
            "sparse_dw": f"sparse_dw {r.get('density'):g}" if r.get("density") is not None else "sparse_dw",
            **{k: f"{k} {r.get('density'):g}" if r.get("density") is not None else k for k in TRITON_MODES},
            "top_k": f"top_k {r.get('top_k')}", "lora": f"lora r={r.get('lora_r') or 16}"}.get(m, m)
    return base + (f" [{r['tag']}]" if r.get("tag") else "")


def _fmt(x, nd=2):
    return "n/a" if x is None else f"{x:.{nd}f}"


def cmd_report(args):
    d = args.dir
    steps = _load_results(d, "step_*.json")
    waves = _load_results(d, "wave_*.json")
    if not steps and not waves:
        raise SystemExit(f"no step_*.json or wave_*.json files in {d}")
    md = []
    out = md.append

    runs = {}
    for r in steps:                       # oldest first, so a re-run replaces the old result
        runs[_label(r)] = r
    untagged = {k: r for k, r in runs.items() if not r.get("tag")}
    full, dx = untagged.get("full"), untagged.get("dx_only")
    lora = next((r for k, r in untagged.items() if r["mode"] == "lora"), None)
    masked = sorted((r for r in untagged.values() if r["mode"] == "masked" and r.get("density") is not None),
                    key=lambda r: r["density"])
    topk = [r for r in untagged.values() if r["mode"] == "top_k"]
    dense = untagged.get("dense_linears")
    m5 = next((r for r in masked if abs(r["density"] - H1_DENSITY) < 1e-9), None)
    ref = full or (steps[-1] if steps else None)

    out("# Phase 0 report")
    out("")
    if ref:
        vv = ref.get("versions", {})
        out(f"- GPU: **{ref['gpu'].get('name')}** ({ref['gpu'].get('sms')} SMs)")
        out(f"- model: `{ref['model']}` | batch {ref['batch']} x seq {ref['seq_len']} "
            f"({ref['batch'] * ref['seq_len']} tokens) | {ref['dtype']} | grad-ckpt "
            f"{'on' if ref['grad_ckpt'] else 'off'}")
        if vv:
            out(f"- torch {vv.get('torch')} (CUDA {vv.get('cuda')}, cuBLAS {vv.get('cublas') or 'not recorded'}), "
                f"transformers {vv.get('transformers')}, peft {vv.get('peft')}")
        cbs = {r.get("versions", {}).get("cublas") for r in untagged.values()} - {None}
        if len(cbs) > 1:
            out(f"- **WARNING: runs loaded different cuBLAS versions ({', '.join(sorted(cbs))})**, "
                "so their step times are not comparable.")
        out(f"- attention: SDPA backend `{ref.get('sdpa_backend') or 'not recorded'}`")
    out(f"- results folder: `{d}`")
    out("")
    backends = {r.get("sdpa_backend") for r in untagged.values()}
    if len(backends) > 1:
        out(f"> **WARNING: runs used different attention backends ({', '.join(map(str, backends))})**, "
            "so their step times are not comparable.")
        out("")
    if "math" in backends:
        out("> **WARNING: attention ran on SDPA's math path** (fp32, much slower). It adds the same cost to "
            "every mode and pulls full / dx_only toward 1. See README, 'Attention backend'.")
        out("")

    def cfg(r):
        return (r.get("model"), r["gpu"].get("name"), r.get("batch"), r.get("seq_len"),
                r.get("dtype"), bool(r.get("grad_ckpt")))
    cfgs = {}
    for k, r in untagged.items():
        cfgs.setdefault(cfg(r), []).append(k)
    if len(cfgs) > 1:
        out("> **WARNING: these runs do not share one setting**, so the ratios below are not valid.")
        out("> Re-run every mode with the same model, batch, seq-len and grad-ckpt.")
        for c, ks in cfgs.items():
            out(f"> - model={c[0]} gpu={c[1]} batch={c[2]} seq={c[3]} {c[4]} ckpt={c[5]}: {', '.join(ks)}")
        out("")

    # --- step table
    if runs:
        order = {"full": 0, "dense_linears": 1, "dx_only": 2, "lora": 3, "top_k": 4, "masked": 5, "sparse_opt": 6,
                 "sparse_dw": 7, "sparse_dw_fused": 8, "sparse_dw_layer": 9, "sparse_dw_model": 10}
        rows = sorted(runs.items(), key=lambda kv: (order.get(kv[1]["mode"], 11), kv[1].get("density") or 0,
                                                     kv[1].get("top_k") or 0, kv[0]))
        cats = ["matmul", "attention", "optimizer", "other", "memcpy/memset"]
        out("## Step time")
        out("")
        out("| run | step ms | tokens/s | peak GiB | vs full | GPU busy | " + " | ".join(cats) + " |")
        out("|---|---:|---:|---:|---:|---:|" + "---:|" * len(cats))
        for k, r in rows:
            vs = r["step_ms_median"] / full["step_ms_median"] if full else None
            b = r.get("breakdown_ms_per_step", {})
            busy = r.get("gpu_busy_frac_approx")
            out(f"| {k} | {r['step_ms_median']:.1f} | {r['tokens_per_s']:,.0f} | {_fmt(r.get('peak_mem_gib'))} | "
                f"{_fmt(vs)} | {'n/a' if busy is None else f'{100 * busy:.0f}%'} | "
                + " | ".join(_fmt(b.get(c), 1) for c in cats) + " |")
        out("")
        out("Breakdown columns are GPU kernel ms per step (profiled). 'GPU busy' is approximate.")
        out("")
        noisy = [(k, r["step_spread"]) for k, r in rows if (r.get("step_spread") or 0) > 1.5]
        if noisy:
            out("> **WARNING: noisy timings.** The slowest timed step was much slower than the median in: "
                + ", ".join(f"{k} ({s:.1f}x)" for k, s in noisy)
                + ". Usual causes: another process on the GPU, thermal throttling, or memory spilling "
                  "into system RAM. Re-run those modes on an idle GPU.")
            out("")

    # --- ratios
    ratios = {}
    if full and dx:
        ratios["full / dx_only"] = full["step_ms_median"] / dx["step_ms_median"]
        ratios["dW + optimizer share of full step"] = 1 - dx["step_ms_median"] / full["step_ms_median"]
    if lora and dx:
        ratios["lora / dx_only"] = lora["step_ms_median"] / dx["step_ms_median"]
    if full and lora:
        ratios["full / lora"] = full["step_ms_median"] / lora["step_ms_median"]
    for r in topk:
        if full:
            ratios[f"top_k {r['top_k']} / full"] = r["step_ms_median"] / full["step_ms_median"]
    for r in masked:
        if full:
            ratios[f"masked {r['density']:g} / full"] = r["step_ms_median"] / full["step_ms_median"]
    if dense and full:
        ratios["dense_linears / full"] = dense["step_ms_median"] / full["step_ms_median"]
    for r in masked:
        if dense:
            ratios[f"masked {r['density']:g} / dense_linears"] = r["step_ms_median"] / dense["step_ms_median"]
    if m5 and dx:
        ratios["masked 0.05 / dx_only"] = m5["step_ms_median"] / dx["step_ms_median"]
    # sparse_opt: masked mode with AdamW state and update only for the active tiles.
    # sparse_dw: sparse_opt without the dense dW. sparse_dw_fused / _layer / _model: the Triton kernels.
    for r in sorted((r for r in untagged.values() if r["mode"] in ("sparse_opt",) + SPARSE_DW_MODES
                     and r.get("density") is not None), key=lambda r: (r["mode"], r["density"])):
        same = next((x for x in masked if abs(x["density"] - r["density"]) < 1e-9), None)
        if same:
            ratios[f"{r['mode']} {r['density']:g} / masked {r['density']:g}"] = \
                r["step_ms_median"] / same["step_ms_median"]
        if dx:
            ratios[f"{r['mode']} {r['density']:g} / dx_only"] = r["step_ms_median"] / dx["step_ms_median"]
    if ratios:
        out("## Ratios")
        out("")
        out("| ratio | value |")
        out("|---|---:|")
        for k, val in ratios.items():
            out(f"| {k} | {val:.3f} |")
        out("")

    # --- wave
    wave = None
    if waves:
        want = ref["batch"] * ref["seq_len"] if ref else None
        match = [w for w in waves if w["tokens"] == want]
        wave = (match or sorted(waves, key=lambda w: w["tokens"]))[-1]
        sms = wave["sms"]
        out(f"## Wave sweep (M = {wave['tokens']} tokens, tile {wave['block']}, {sms} SMs)")
        out("")
        if want is not None and wave["tokens"] != want:
            out(f"> WARNING: no wave run with M = batch x seq_len = {want}; using M = {wave['tokens']}. "
                f"Run `profile_step.py wave --tokens {want}`.")
            out("")
        dr = wave["dense_ref"]
        out(f"Dense reference dW {dr['shape'][0]}x{dr['shape'][1]}: {dr['ms']:.3f} ms, "
            f"{dr['tflops']:.1f} TFLOP/s.")
        out("")
        pick = sorted({1, 2, 4, 8, 16, 32, sms // 2, sms, sms + 1, 2 * sms, 3 * sms})
        out("| active tiles | tiles / SM | ms | TFLOP/s | % of dense |")
        out("|---:|---:|---:|---:|---:|")
        for row in wave["rows"]:
            if row["active_tiles"] in pick:
                out(f"| {row['active_tiles']} | {row['tiles_per_sm']} | {row['ms']} | {row['tflops']} | "
                    f"{100 * row['frac_of_dense_peak']:.1f}% |")
        out("")

    # --- tile census
    if masked and masked[0].get("tile_census"):
        sms_c = masked[0]["gpu"].get("sms")
        block = masked[0].get("block") or "?"
        out(f"## Tile census ({block}x{block} tiles, {sms_c} SMs)")
        out("")
        out("Active tiles per weight matrix at each density, and that count as a fraction of the SM count.")
        out("")
        out("| weight | shape | tiles | " + " | ".join(f"active @ {r['density']:g}" for r in masked) + " |")
        out("|---|---|---:|" + "---:|" * len(masked))
        names = [c["weight"] for c in masked[0]["tile_census"]]
        for nm in names:
            cells = []
            base = None
            for r in masked:
                c = next((c for c in r.get("tile_census", []) if c["weight"] == nm), None)
                base = base or c
                cells.append("n/a" if c is None else f"{c['active_per_weight']} ({c['active_vs_sms']}x SMs)")
            shape = f"{base['shape'][0]}x{base['shape'][1]}"
            out(f"| {nm} | {shape} | {base['tiles_per_weight']} | " + " | ".join(cells) + " |")
        out("")

    # --- go / no-go
    checks = []
    if full and dx:
        x = ratios["full / dx_only"]
        st = "PASS" if x >= GO_CEILING else ("NO-GO" if x < NOGO_CEILING else "BORDERLINE")
        checks.append(("1. ceiling: full / dx_only >= 1.25", f"{x:.3f}", st))
    else:
        checks.append(("1. ceiling: full / dx_only >= 1.25", "missing full or dx_only run", "MISSING"))
    if full and m5:
        x = m5["step_ms_median"] / full["step_ms_median"]
        checks.append(("2. H1: masked-5% step >= 0.9 x full step", f"{x:.3f}",
                       "PASS" if x >= H1_MASKED_VS_FULL else "FAIL"))
    else:
        checks.append(("2. H1: masked-5% step >= 0.9 x full step", "missing full or masked 0.05 run", "MISSING"))
    # Extra rows that do not change the verdict. Full FT also trains the embeddings, LM head, norms
    # and biases, which masked mode freezes (and PyTorch skips for free), so check 2 compares
    # different sets of trained weights. 2b compares masked with dense FT of the same weights.
    # 1b is the ceiling measured from today's sparse FT, the step a sparse W-pass would replace.
    info_rows = []
    if m5 and dx:
        x = m5["step_ms_median"] / dx["step_ms_median"]
        info_rows.append(("1b. ceiling over masked FT: masked-5% / dx_only >= 1.25", f"{x:.3f}",
                          "pass" if x >= GO_CEILING else "fail"))
    if m5 and dense:
        x = m5["step_ms_median"] / dense["step_ms_median"]
        info_rows.append(("2b. H1, same weights trained: masked-5% / dense_linears >= 0.9", f"{x:.3f}",
                          "pass" if x >= H1_MASKED_VS_FULL else "fail"))
    if wave:
        sms = wave["sms"]
        under = [r for r in wave["rows"] if r["active_tiles"] <= sms]
        if under:
            # Mean over 1..SMs tiles. The single point at exactly SMs tiles is one full wave
            # (one tile per SM) and cuBLAS can run it near dense speed, so a max would be
            # dominated by that one point; it is shown next to the mean instead.
            mean = statistics.mean(r["frac_of_dense_peak"] for r in under)
            best = max(under, key=lambda r: r["frac_of_dense_peak"])
            at_sms = next((r for r in under if r["active_tiles"] == sms), None)
            val = (f"mean {100 * mean:.1f}% over 1-{sms} tiles (max {100 * best['frac_of_dense_peak']:.1f}% "
                   f"at {best['active_tiles']}" + (f"; {100 * at_sms['frac_of_dense_peak']:.1f}% at exactly "
                                                   f"{sms} = one full wave" if at_sms else "") + ")")
            checks.append((f"3. H2: throughput at <= {sms} tiles < 50% of dense", val,
                           "PASS" if mean < H2_FRAC else "FAIL"))
        # What the masked runs' real per-weight tile counts would get if each weight's active
        # tiles were one launch (cuBLAS, from the wave times). Closest to H2's "at 1-10% density".
        by_n = {r["active_tiles"]: r for r in wave["rows"]}
        flop_tile = 2 * wave["tokens"] * wave["block"] ** 2
        for r in masked:
            if r.get("block") not in (None, wave["block"]) or not r.get("tile_census"):
                continue
            num = den = 0.0
            for c in r["tile_census"]:
                row = by_n.get(c["active_per_weight"])
                if row is None:
                    num = None
                    break
                num += c["n_weights"] * c["active_per_weight"] * flop_tile
                den += c["n_weights"] * row["ms"] * 1e-3
            if num:
                frac = num / den / 1e12 / wave["dense_ref"]["tflops"]
                info_rows.append((f"info: one launch per weight at density {r['density']:g} "
                                  f"({min(c['active_per_weight'] for c in r['tile_census'])}-"
                                  f"{max(c['active_per_weight'] for c in r['tile_census'])} tiles each)",
                                  f"{100 * frac:.1f}% of dense", "-"))
    else:
        checks.append(("3. H2: throughput at <= SM-count tiles < 50% of dense", "missing wave run",
                       "MISSING"))

    statuses = [c[2] for c in checks]
    if "NO-GO" in statuses:
        verdict = "NO-GO: the ceiling is too low (full / dx_only < 1.2). Plan: stop, or pivot to " \
                  "stacking with forward sparsity."
    elif "MISSING" in statuses:
        verdict = "INCOMPLETE: some runs are missing."
    elif all(s == "PASS" for s in statuses):
        verdict = "GO: all three Phase 0 conditions hold."
    else:
        verdict = "HOLD: not every go condition holds. Look at the failing checks before moving on."
    if len(cfgs) > 1:
        verdict += " (Settings differ between runs, so this verdict is not valid yet.)"

    out("## Go / no-go (plan, section 5)")
    out("")
    out("| check | value | result |")
    out("|---|---|---|")
    for c in checks:
        out(f"| {c[0]} | {c[1]} | **{c[2]}** |")
    for c in info_rows:
        out(f"| {c[0]} | {c[1]} | {c[2]} |")
    out("")
    out(f"**Verdict: {verdict}**")
    out("")
    c2 = next(c for c in checks if c[0].startswith("2."))
    if c2[2] == "FAIL" and m5 and dense and m5["step_ms_median"] / dense["step_ms_median"] >= H1_MASKED_VS_FULL:
        out(f"> Check 2 fails only against full FT. Full FT also trains the embeddings, LM head, norms and "
            f"biases. Masked mode freezes them, and PyTorch skips their dW and optimizer work for free. "
            f"With the same weights trained, masked-5% takes "
            f"{m5['step_ms_median'] / dense['step_ms_median']:.3f} x the dense step (row 2b), so the "
            f"mask itself saves almost nothing.")
        out("")
    if info_rows:
        out("Rows without bold results do not change the verdict. 1b and 2b: `dense_linears` is dense FT of "
            "exactly the weights masked mode trains (every decoder nn.Linear weight).")
        out("")
    out("The wave sweep uses cuBLAS on contiguous slices, so it is an optimistic stand-in for the naive "
        "one-block-per-tile kernel in H2.")
    out("")

    text = "\n".join(md)
    print(text)
    with open(os.path.join(d, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(os.path.join(d, "summary.json"), "w") as f:
        json.dump({"ratios": ratios, "checks": [{"check": c[0], "value": c[1], "result": c[2]} for c in checks],
                   "info": [{"check": c[0], "value": c[1], "result": c[2]} for c in info_rows],
                   "verdict": verdict, "settings_consistent": len(cfgs) <= 1,
                   "runs": {k: {"file": r["_file"], "step_ms": r["step_ms_median"]} for k, r in runs.items()}},
                  f, indent=2)
    print(f"\nsaved {os.path.join(d, 'summary.md')} and summary.json")


# ----------------------------------------------------------------------------
# cli
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("step", help="profile one fine-tuning setup")
    s.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    s.add_argument("--tiny", action="store_true", help="random tiny Llama, no download (smoke test)")
    s.add_argument("--mode", default="full", choices=["full", "dx_only", "lora", "top_k", "masked", "dense_linears",
                                                         "sparse_opt", "sparse_dw", *TRITON_MODES])
    s.add_argument("--batch", type=int, default=2)
    s.add_argument("--seq-len", type=int, default=1024)
    s.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    s.add_argument("--attn", default="sdpa", help="attn_implementation for from_pretrained")
    s.add_argument("--sdpa", default="auto", choices=["auto"] + SDPA_ORDER,
                   help="SDPA backend. auto = first that works: flash > cudnn > efficient > math. "
                        "Force the same one on every GPU you compare if you want identical kernels.")
    s.add_argument("--grad-ckpt", action="store_true")
    s.add_argument("--lora-r", type=int, default=16)
    s.add_argument("--lora-impl", default="peft", choices=["peft", "lean"],
                   help="lora mode: peft's layers, or LeanLoRALinear (the same adapters, three matmuls and an add "
                        "per linear). Give lean runs a --tag, or they overwrite step_lora.json")
    s.add_argument("--top-k", type=int, default=4)
    s.add_argument("--density", type=float, default=0.05)
    s.add_argument("--block", type=int, default=128)
    s.add_argument("--writeback", default="auto", choices=["auto", "grouped", "loop"],
                   help="tile modes' optimizer write-back: grouped = one Triton launch for every weight, loop = "
                        "one indexed copy per weight; auto = grouped when Triton works")
    s.add_argument("--warmup", type=int, default=3)
    s.add_argument("--steps", type=int, default=10)
    s.add_argument("--prof-steps", type=int, default=3)
    s.add_argument("--sms", type=int, default=70, help="SM count to assume on CPU runs")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--trace", action="store_true", help="also export a Chrome trace")
    s.add_argument("--nvtx", action="store_true", help="add NVTX ranges for Nsight Systems")
    s.add_argument("--tag", default="")
    s.add_argument("--out", default="results")
    s.set_defaults(func=cmd_step)

    w = sub.add_parser("wave", help="throughput vs number of active dW tiles")
    w.add_argument("--tokens", type=int, default=2048,
                   help="M = batch * seq_len (default 2048 = the step defaults, 2 x 1024)")
    w.add_argument("--block", type=int, default=128)
    w.add_argument("--max-tiles", type=int, default=0, help="default: 3 x SM count")
    w.add_argument("--stride", type=int, default=1)
    w.add_argument("--in-features", type=int, default=2048)
    w.add_argument("--out-features", type=int, default=8192)
    w.add_argument("--reps", type=int, default=20)
    w.add_argument("--out", default="results")
    w.set_defaults(func=cmd_wave)

    t = sub.add_parser("tilebench", help="one backward's dW work at real tile counts: per-weight vs pooled "
                                         "vs dense matmuls (no model weights needed)")
    t.add_argument("--model", default="meta-llama/Llama-3.2-1B", help="read for its config (shapes) only")
    t.add_argument("--tiny", action="store_true", help="the tiny Llama's shapes (smoke test)")
    t.add_argument("--tokens", type=int, default=2048, help="M = batch x seq_len (default 2048)")
    t.add_argument("--densities", type=float, nargs="+", default=[0.01, 0.05, 0.10])
    t.add_argument("--block", type=int, default=128)
    t.add_argument("--reps", type=int, default=30)
    t.add_argument("--warmup", type=int, default=3)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default="results")
    t.set_defaults(func=cmd_tilebench)

    c = sub.add_parser("launchcost", help="CPU time per call of a step's small operations (how fast this host "
                                          "drives the GPU)")
    c.add_argument("--calls", type=int, default=2000, help="calls per item (in rounds of at most ~400 launches)")
    c.add_argument("--rounds", type=int, default=5, help="at least this many rounds per item")
    c.add_argument("--tag", default="", help="appended to the file name: launchcost_<tag>.json")
    c.add_argument("--out", default="results")
    c.set_defaults(func=cmd_launchcost)

    e = sub.add_parser("env", help="check the GPU, software versions and model access")
    e.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    e.add_argument("--skip-model", action="store_true", help="do not check access to the model")
    e.add_argument("--json", default="", help="also write the findings to this JSON file")
    e.set_defaults(func=cmd_env)

    r = sub.add_parser("report", help="go / no-go summary of a results folder")
    r.add_argument("--dir", default="results")
    r.set_defaults(func=cmd_report)

    args = ap.parse_args()
    try:
        args.func(args)
    except Exception as ex:
        msg = str(ex)
        if isinstance(ex, torch.cuda.OutOfMemoryError) or (
                isinstance(ex, RuntimeError) and ("out of memory" in msg.lower()
                                                 or "CUBLAS_STATUS_ALLOC_FAILED" in msg)):
            print("\nOut of GPU memory. Try --batch 1, a shorter --seq-len, or --grad-ckpt.\n"
                  "Use the SAME batch / seq-len / grad-ckpt settings for every mode you compare.",
                  file=sys.stderr)
            sys.exit(EXIT_OOM)
        raise


if __name__ == "__main__":
    main()
