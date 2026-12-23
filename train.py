#!/usr/bin/env python3
"""
train.py - real fine-tuning runs: the quality side of the paper (plan H4 / H5).

profile_step.py times training steps on random token ids. This script trains on real data and
evaluates the result, with the same kernels (sparse_dw_model: deferred, grouped tile dW) and the same
tile census (the density of every weight's B x B tiles).

  python train.py run --method sparse --select grad --density 0.05      # MetaMathQA -> GSM8K
  python train.py run --method lora
  python train.py run --method none                                     # the base model, no training
  python train.py suite --plan first                                    # the first quality study (~2.5 h)
  python train.py suite --plan fair --hours 6.5 --skip-done             # again after a stop: skips finished runs
  python train.py suite --plan speed                                    # is the LoRA speed baseline fair? (~1 h)
  python train.py suite --plan dense --hours 7 --skip-done              # 20-30% tiles against LoRA r128 / r256
  python train.py suite --plan budget --hours 8 --skip-done             # the same wall-clock time for every arm
  python train.py report                                                # every run so far, one table

Google Colab (or any Linux machine with an Ampere or newer GPU): colab_train.ipynb runs a suite there, with
the results on Google Drive so that a disconnect loses at most the run in progress.
  python train.py compare <run dir A> <run dir B>                       # loss curves step by step
  python train.py eval --run <run dir>                                  # evaluate a saved run again

Methods:
  none     no training: the base model's GSM8K score with the same prompt (the floor)
  lora     LoRA r=16 on every linear of the decoder (peft), fp32 adapters under bf16 autocast.
           --lora-impl lean: the same adapters as profile_step.LeanLoRALinear (three matmuls and an add per
           linear, none of peft's per-layer overhead): the LoRA speed baseline a reviewer would ask for.
  sparse   ours: the active tiles of every decoder linear, trained with frozen weights and the tile dW
           kernels (--kernel model: one grouped launch per backward). AdamW on fp32 master tiles.
  masked   the reference: autograd's dense dW, then only the active tiles are kept. Same tiles, same
           optimizer as sparse, so the two loss curves must overlap (plan section 7, `suite --plan check`).

Tile selection (--select; per weight, the same number of tiles as profile_step.py's census):
  random     torch.randperm with --seed: exactly the tiles profile_step.py times
  grad       sum of dW^2 per tile over --select-batches warm-up micro-batches (no updates; SMT-style)
  wanda      sum over the tile of |W_ij| * ||X_j|| (activation norms from the same warm-up batches)
  magnitude  sum of |W_ij| over the tile (no data)

bf16 weights cannot hold small updates (an update below bf16's step rounds to zero), so the trained
tiles keep an fp32 master copy with the AdamW state; after each step the master is rounded into a bf16
copy, which is written into W (one grouped Triton launch with --writeback auto on CUDA).

Batches: examples are tokenized as prompt + response + EOS; only the response is in the loss. Micro-
batches hold examples of similar length, right-padded to a multiple of 128 tokens (so the tuned
kernels see at most max_len/128 token counts). Right padding needs no attention mask: in causal
attention no real token sees a pad, and pads carry no loss, so their dY is zero.

--time-budget M trains for M minutes of wall-clock time instead of a number of steps: warm-up and the
cosine decay follow the elapsed share of the budget, and the GPU is synchronized once per optimizer step so
that the clock is exact. The budget covers the whole training loop, the kernels' first-use tuning included
(tile selection, before the loop, is reported apart as select_seconds). Use it with more --examples than
the fastest arm can reach, so that no arm starts a second epoch.

Output: results/train/<gpu>/<model>/<timestamp>-<tag>/
  run.json         configuration, training summary (loss, step time, tokens/s, peak memory), GSM8K score
  log.jsonl        one line per optimizer step: loss, learning rate, gradient norm (+ timing per window)
  eval_samples.jsonl   every GSM8K question with the model's output, the extracted answer and the gold one
checkpoints/<same name>/   the trained tiles (sparse, masked) or the adapter (lora). Not in git.
"""

import argparse
import contextlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import profile_step as ps  # noqa: E402
import run_overnight as ro  # noqa: E402  (pinning, keep-awake, gpu name)
import run_phase0 as rp  # noqa: E402  (slug)

PROMPT = ("Below is an instruction that describes a task. Write a response that appropriately completes "
          "the request.\n\n### Instruction:\n{query}\n\n### Response:\n")
TRAIN_DATA = "meta-math/MetaMathQA"
EVAL_DATA = "openai/gsm8k:main"
DEFAULT_LR = {"lora": 2e-4, "sparse": 1e-4, "masked": 1e-4, "none": 0.0}
PAD_TO = 128


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------

def load_rows(spec, split):
    """A local .json / .jsonl file, or a Hugging Face dataset 'name' or 'name:config'."""
    if os.path.isfile(spec):
        with open(spec, encoding="utf-8") as f:
            text = f.read().strip()
        return json.loads(text) if text.startswith("[") else [json.loads(line) for line in text.splitlines() if line.strip()]
    from datasets import load_dataset
    name, _, config = spec.partition(":")
    return load_dataset(name, config or None, split=split)


def train_examples(tok, args):
    """[(prompt ids, response ids + EOS)], the first --examples of a fixed shuffle (seed 0: every run and
    seed trains on the same subset; --seed only changes the order)."""
    rows = load_rows(args.train_data, "train")
    idx = list(range(len(rows)))
    random.Random(0).shuffle(idx)
    idx = idx[:args.examples] if args.examples else idx
    rows = list(rows.select(idx)) if hasattr(rows, "select") else [rows[i] for i in idx]
    prompts = tok([PROMPT.format(query=r["query"]) for r in rows])["input_ids"]
    answers = tok([r["response"] for r in rows], add_special_tokens=False)["input_ids"]
    out, dropped = [], 0
    for p, a in zip(prompts, answers):
        a = a + [tok.eos_token_id]
        if len(p) + len(a) > args.max_len:
            dropped += 1
            continue
        out.append((p, a))
    return out, dropped


def micro_batches(examples, mb, seed, epoch):
    """Lists of example indices: shuffled, then sorted by length inside chunks of 64 micro-batches (little
    padding), then the micro-batches shuffled again. Incomplete micro-batches are dropped."""
    rng = random.Random(seed * 1000 + epoch)
    idx = list(range(len(examples)))
    rng.shuffle(idx)
    chunk, out = mb * 64, []
    for s in range(0, len(idx), chunk):
        part = sorted(idx[s:s + chunk], key=lambda i: len(examples[i][0]) + len(examples[i][1]))
        out += [part[j:j + mb] for j in range(0, len(part) - mb + 1, mb)]
    rng.shuffle(out)
    return out


def collate(examples, ids, pad_id):
    L = max(len(examples[i][0]) + len(examples[i][1]) for i in ids)
    L = -(-L // PAD_TO) * PAD_TO
    inp = torch.full((len(ids), L), pad_id, dtype=torch.long)
    lab = torch.full((len(ids), L), -100, dtype=torch.long)
    for b, i in enumerate(ids):
        p, a = examples[i]
        n = len(p) + len(a)
        inp[b, :n] = torch.tensor(p + a)
        lab[b, len(p):n] = torch.tensor(a)
    return inp, lab


def to_dev(t, device):
    return t.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else t.to(device)


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------

def load_tokenizer(args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(args, tok, device):
    from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM
    dtype = torch.bfloat16 if getattr(args, "dtype", "bf16") == "bf16" else torch.float32
    if args.tiny:                            # CPU smoke tests: a 4-layer Llama with the tokenizer's vocabulary
        torch.manual_seed(0)
        cfg = LlamaConfig(vocab_size=len(tok), hidden_size=256, intermediate_size=1024, num_hidden_layers=4,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                          bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        model = LlamaForCausalLM(cfg)
    else:
        import transformers
        from packaging import version
        dkey = "dtype" if version.parse(transformers.__version__) >= version.parse("4.56") else "torch_dtype"
        model = AutoModelForCausalLM.from_pretrained(args.model, attn_implementation=args.attn, **{dkey: dtype})
    model.to(device=device, dtype=dtype)
    model.config.use_cache = False
    return model


def maybe_grad_ckpt(model, args):
    if not args.grad_ckpt:
        return
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if getattr(model, "_require_grads_hook", None) is not None:      # see profile_step.setup_mode
        model.disable_input_require_grads()


# ----------------------------------------------------------------------------
# tile selection
# ----------------------------------------------------------------------------

def warmup_scores(model, weights, args, examples, pad_id, device, kind):
    """Per-tile scores (to, ti) for every weight, from --select-batches micro-batches. No weight moves."""
    B = args.block
    shapes = {name: (mod.weight.shape[0] // B, mod.weight.shape[1] // B) for name, mod in weights}
    scores = {name: torch.zeros(*shapes[name], dtype=torch.float32, device=device) for name, _ in weights}
    batches = micro_batches(examples, args.micro_batch, args.seed + 12345, 0)[:args.select_batches]
    hooks = []
    try:
        if kind == "grad":
            for name, mod in weights:
                to, ti = shapes[name]

                def h(p, name=name, to=to, ti=ti):
                    scores[name] += p.grad.float().pow(2).view(to, B, ti, B).sum((1, 3))
                    p.grad = None                     # one weight's dense dW alive at a time
                mod.weight.requires_grad_(True)
                hooks.append(mod.weight.register_post_accumulate_grad_hook(h))
            for ids in batches:
                inp, lab = collate(examples, ids, pad_id)
                loss = lm_loss(model, to_dev(inp, device), to_dev(lab, device))
                loss.backward()
            for _, mod in weights:
                mod.weight.requires_grad_(False)
                mod.weight.grad = None
        else:                                         # wanda: ||X_j|| per input column (pads included)
            xsq = {name: torch.zeros(mod.weight.shape[1], dtype=torch.float32, device=device) for name, mod in weights}
            for name, mod in weights:
                def fh(m, inp, out, name=name):
                    x = inp[0].detach()
                    xsq[name] += x.reshape(-1, x.shape[-1]).float().pow(2).sum(0)
                hooks.append(mod.register_forward_hook(fh))
            with torch.no_grad():
                for ids in batches:
                    inp, _ = collate(examples, ids, pad_id)
                    model(input_ids=to_dev(inp, device))
            for name, mod in weights:
                to, ti = shapes[name]
                s = mod.weight.detach().abs().float() * xsq[name].sqrt()[None, :]
                scores[name] = s.view(to, B, ti, B).sum((1, 3))
    finally:
        for h in hooks:
            h.remove()
    return scores, len(batches)


def choose_tiles(model, args, examples, pad_id, device):
    """[(W, tile rows, tile cols, B)] like profile_step.attach_block_masks, with --select's scores."""
    B = args.block
    weights, skipped = ps.maskable_linears(model, B)
    t0 = time.time()
    scores, used = None, 0
    if args.select in ("grad", "wanda"):
        scores, used = warmup_scores(model, weights, args, examples, pad_id, device, args.select)
    elif args.select == "magnitude":
        scores = {name: mod.weight.detach().abs().float().view(mod.weight.shape[0] // B, B, mod.weight.shape[1] // B, B)
                  .sum((1, 3)) for name, mod in weights}
    gen = torch.Generator().manual_seed(args.seed)
    tiles, names, active = [], [], 0
    for name, mod in weights:
        W = mod.weight
        to, ti = W.shape[0] // B, W.shape[1] // B
        n = to * ti
        k = max(1, round(args.density * n))
        if scores is None:
            idx = torch.randperm(n, generator=gen)[:k]          # the same draws as attach_block_masks
        else:
            idx = torch.topk(scores[name].flatten(), k).indices.sort().values.cpu()
        idx = idx.to(W.device)
        tiles.append((W, idx // ti, idx % ti, B))
        names.append(name)
        active += k * B * B
    if device.type == "cuda":
        torch.cuda.synchronize()
    info = {"select": args.select, "select_seconds": round(time.time() - t0, 1), "select_batches": used,
            "weights": len(tiles), "params_trained": active, "skipped_not_divisible": skipped}
    return tiles, names, info


# ----------------------------------------------------------------------------
# optimizers
# ----------------------------------------------------------------------------

class MasterTileAdamW:
    """AdamW on fp32 master copies of the active tiles.

    holders: the bf16 (k, B, B) tensors whose .grad the backward fills (sparse: the modules' tile_params,
    set by profile_step's TileGradLinear / DeferredWPass). None (masked): the gradients are gathered from
    the dense W.grad, and bf16 holders are made here. ready() moves the gradients into the masters' fp32
    .grad (call it before clipping), step() runs AdamW on the masters, rounds them into the holders and
    writes the holders into W (writeback loop: one indexed copy per weight; grouped: one Triton launch)."""

    def __init__(self, tiles, holders=None, before_step=None, writeback="loop", **kw):
        self.before_step, self.gather = before_step, holders is None
        self.tiles = []
        with torch.no_grad():
            for i, (W, rows, cols, B) in enumerate(tiles):
                to, ti = W.shape[0] // B, W.shape[1] // B
                h = holders[i] if holders is not None else W.view(to, B, ti, B)[rows, :, cols, :].contiguous()
                m = h.detach().float().clone()
                m.grad = torch.zeros_like(m)
                self.tiles.append((W, rows, cols, to, ti, B, h, m))
        self.masters = [t[7] for t in self.tiles]
        self.holders = [t[6] for t in self.tiles]
        self.opt = torch.optim.AdamW(self.masters, **kw)
        self.param_groups = self.opt.param_groups
        self._scatter = None
        if writeback == "grouped":
            import tile_kernels
            self._scatter = tile_kernels.TileGroup([(rows, cols, W.shape[1], W.shape[0]) for W, rows, cols, *_ in self.tiles],
                                                   self.tiles[0][5], weights=[t[0] for t in self.tiles],
                                                   sources=self.holders)

    @property
    def clip_params(self):
        return self.masters

    @torch.no_grad()
    def ready(self):
        if self.before_step is not None:
            self.before_step()
        dst, src = [], []
        for W, rows, cols, to, ti, B, h, m in self.tiles:
            g = None
            if self.gather:
                if W.grad is not None:
                    g = W.grad.view(to, B, ti, B)[rows, :, cols, :]
                    W.grad = None
            else:
                g = h.grad
            if g is None:
                m.grad.zero_()
            else:
                dst.append(m.grad)
                src.append(g)
        if dst:
            torch._foreach_copy_(dst, src)

    @torch.no_grad()
    def step(self):
        self.opt.step()
        torch._foreach_copy_(self.holders, self.masters)
        if self._scatter is not None:
            self._scatter.scatter()
        else:
            for W, rows, cols, to, ti, B, h, m in self.tiles:
                W.view(to, B, ti, B)[rows, :, cols, :] = h

    def zero_grad(self):
        for W, *_, h, m in self.tiles:
            W.grad = None
            h.grad = None

    def state_dict_tiles(self, names):
        return {"block": self.tiles[0][5],
                "weights": [{"name": n, "rows": t[1].cpu(), "cols": t[2].cpu(), "tiles": t[6].detach().cpu()}
                            for n, t in zip(names, self.tiles)]}


class PlainAdamW:
    def __init__(self, params, **kw):
        self.params = params
        self.opt = torch.optim.AdamW(params, **kw)
        self.param_groups = self.opt.param_groups

    @property
    def clip_params(self):
        return self.params

    def ready(self):
        pass

    def step(self):
        self.opt.step()

    def zero_grad(self):
        self.opt.zero_grad(set_to_none=True)


# ----------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------

def lm_loss(model, inp, lab, reduction="mean"):
    """Next-token cross-entropy over the response tokens (fp32 logits, like transformers' own loss)."""
    logits = model(input_ids=inp).logits
    return F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), lab[:, 1:].flatten(), ignore_index=-100,
                           reduction=reduction)


def autocast_ctx(args, device):
    if args.method == "lora" and getattr(args, "lora_dtype", "fp32") == "fp32" and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def lr_at(step, total, base, warmup):
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def lr_at_time(p, base, warmup):
    """lr_at for --time-budget: p is the elapsed share of the budget, warmup the warm-up share."""
    if p < warmup:
        return base * max(p / warmup, 0.05)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, (p - warmup) / max(1e-9, 1 - warmup))))


def lean_lora_dtype(args, model, device):
    """fp32 adapters need autocast_ctx's bf16 autocast (CUDA); otherwise the adapters take the model's dtype."""
    if getattr(args, "lora_dtype", "fp32") == "fp32" and device.type == "cuda":
        return torch.float32
    return next(model.parameters()).dtype


def setup_method(model, args, examples, pad_id, device):
    """Returns (model, optimizer, info, names)."""
    for p in model.parameters():
        p.requires_grad_(False)
    info, names = {}, None
    kw = {"lr": args.lr, "weight_decay": args.weight_decay, "betas": (0.9, 0.999)}
    if device.type == "cuda":
        kw["fused"] = True
    if args.method == "none":
        return model, None, info, names
    if args.method == "lora" and getattr(args, "lora_impl", "peft") == "lean":
        torch.manual_seed(args.seed)
        params = ps.attach_lean_lora(model, args.lora_r, lean_lora_dtype(args, model, device))
        info.update(params_trained=sum(p.numel() for p in params), adapter_dtype=str(params[0].dtype), lora_impl="lean")
        maybe_grad_ckpt(model, args)
        return model, PlainAdamW(params, **kw), info, names
    if args.method == "lora":
        from peft import LoraConfig, get_peft_model
        torch.manual_seed(args.seed)
        cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0, task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        if getattr(args, "lora_dtype", "fp32") == "bf16":         # as the speed runs: bf16 adapters, no autocast
            model = get_peft_model(model, cfg, autocast_adapter_dtype=False)
        else:                                                     # fp32 adapters (peft's default), bf16 autocast
            model = get_peft_model(model, cfg)
        params = [p for p in model.parameters() if p.requires_grad]
        info["params_trained"] = sum(p.numel() for p in params)
        info["adapter_dtype"] = str(params[0].dtype)
        info["lora_impl"] = "peft"
        maybe_grad_ckpt(model, args)
        return model, PlainAdamW(params, **kw), info, names

    tiles, names, info = choose_tiles(model, args, examples, pad_id, device)
    model._block_tiles = tiles
    writeback = ps.writeback_mode(args, device)
    info["writeback"] = writeback
    if args.method == "masked":
        for W, *_ in tiles:
            W.requires_grad_(True)
        opt = MasterTileAdamW(tiles, writeback=writeback, **kw)
    else:
        how = args.kernel
        if how in ("fused", "layer", "model"):
            import tile_kernels
            ok, why = tile_kernels.available(group=how != "fused")
            if not ok:
                raise SystemExit(f"--kernel {how}: {why}")
        ps.attach_tile_grads(model, how)
        wp = getattr(model, "_wpass", None)
        opt = MasterTileAdamW(tiles, holders=model._tile_params, before_step=wp.flush_all if wp is not None else None,
                              writeback=writeback, **kw)
        info["kernel"] = how
    maybe_grad_ckpt(model, args)
    return model, opt, info, names


@contextlib.contextmanager
def plain_linears(model):
    """Generation through the plain nn.Linear forward (sparse replaced it with TileGradLinear)."""
    saved = []
    for mod in model.modules():
        if isinstance(mod, nn.Linear) and "forward" in mod.__dict__:
            saved.append((mod, mod.__dict__.pop("forward")))
    try:
        yield
    finally:
        for mod, fwd in saved:
            mod.forward = fwd


def train(model, opt, examples, pad_id, args, device, log_path):
    mb, accum = args.micro_batch, args.accum
    per_epoch = len(micro_batches(examples, mb, args.seed, 0)) // accum
    budget = 60.0 * (getattr(args, "time_budget", 0) or 0)          # seconds of wall-clock time; 0: count steps
    total = 0 if budget else args.max_steps or per_epoch * args.epochs
    warmup = max(1, round(args.warmup * total))
    ctx = autocast_ctx(args, device)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    def stream():
        epoch = 0
        while True:
            for ids in micro_batches(examples, mb, args.seed, epoch):
                yield ids
            epoch += 1

    it = stream()
    from tqdm import tqdm
    bar = tqdm(total=round(budget) if budget else total, desc=f"train {args.method}", unit="s" if budget else "step",
               dynamic_ncols=True)
    pending, windows, real_tokens, all_tokens, text_tokens = [], [], 0, 0, 0
    t_win, tok_win, steps_win = time.perf_counter(), 0, 0
    t0 = time.perf_counter()
    log = open(log_path, "w", encoding="utf-8")
    model.train()

    def flush():
        nonlocal pending, t_win, tok_win, steps_win
        vals = torch.stack([torch.stack([lo.float(), gn.float()]) for _, _, lo, gn in pending]).tolist()
        now = time.perf_counter()                               # tolist() synchronized
        dt = now - t_win
        last = pending[-1][0]
        win = {"step": last + 1, "ms_per_step": 1000 * dt / steps_win, "target_tok_s": tok_win / dt,
               "elapsed_s": now - t0}
        windows.append(win)
        for (s, l_, _, _), (lo, gn) in zip(pending, vals):
            rec = {"step": s + 1, "loss": round(lo, 5), "lr": l_, "grad_norm": round(gn, 4)}
            if s == last:
                rec.update({k: round(v, 2) for k, v in win.items() if k != "step"})
            log.write(json.dumps(rec) + "\n")
        log.flush()
        bar.update(min(round(now - t0), bar.total) - bar.n if budget else steps_win)
        bar.set_postfix_str(f"loss {vals[-1][0]:.3f}  {win['ms_per_step']:.0f} ms/step")
        pending, t_win, tok_win, steps_win = [], time.perf_counter(), 0, 0

    step = 0
    try:
        while True:
            if budget:
                if cuda:
                    torch.cuda.synchronize()                    # the clock counts finished work only
                elapsed = time.perf_counter() - t0
                if elapsed >= budget:
                    break
                lr = lr_at_time(elapsed / budget, args.lr, args.warmup)
            else:
                if step >= total:
                    break
                lr = lr_at(step, total, args.lr, warmup)
            for g in opt.param_groups:
                g["lr"] = lr
            id_lists = [next(it) for _ in range(accum)]
            text_tokens += sum(len(examples[i][0]) + len(examples[i][1]) for ids in id_lists for i in ids)
            group = [collate(examples, ids, pad_id) for ids in id_lists]
            n_tgt = sum(int((lab[:, 1:] != -100).sum()) for _, lab in group)
            loss_sum = torch.zeros((), device=device)
            for inp, lab in group:
                with ctx:
                    loss = lm_loss(model, to_dev(inp, device), to_dev(lab, device), reduction="sum")
                (loss / n_tgt).backward()
                loss_sum += loss.detach()
                all_tokens += inp.numel()
                tok_win += int((lab != -100).sum())
            real_tokens += n_tgt
            opt.ready()
            gnorm = torch.nn.utils.clip_grad_norm_(opt.clip_params, args.clip)
            opt.step()
            opt.zero_grad()
            pending.append((step, lr, loss_sum / n_tgt, gnorm))
            steps_win += 1
            step += 1
            if step % args.log_every == 0:
                flush()
        if pending:
            flush()
    finally:
        log.close()
        bar.close()
    if not step:
        raise SystemExit("no optimizer step ran (--time-budget too short?)")
    total = step
    seconds = time.perf_counter() - t0
    losses = [json.loads(line)["loss"] for line in open(log_path, encoding="utf-8")]
    tail = losses[-max(1, len(losses) // 10):]
    steady = [w for w in windows if w["step"] > max(20, total // 10)] or windows   # skip the kernel tuning
    ms = sorted(w["ms_per_step"] for w in steady)
    tps = sorted(w["target_tok_s"] for w in steady)
    return {"steps": total, "steps_per_epoch": per_epoch, "warmup_steps": None if budget else warmup,
            "time_budget_min": budget / 60 or None, "epochs_seen": round(total / max(1, per_epoch), 3),
            "seconds": round(seconds, 1),
            "loss_first": losses[0], "loss_final": round(sum(tail) / len(tail), 4),
            "step_ms_median": round(ms[len(ms) // 2], 1), "target_tokens_per_s": round(tps[len(tps) // 2], 1),
            "target_tokens": real_tokens, "text_tokens": text_tokens, "padded_tokens": all_tokens,
            "padding_share": round(1 - text_tokens / all_tokens, 3) if all_tokens else None,
            "target_share": round(real_tokens / all_tokens, 3) if all_tokens else None,
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None}


# ----------------------------------------------------------------------------
# GSM8K
# ----------------------------------------------------------------------------

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def extract_answer(text):
    """MetaMathQA responses end with 'The answer is: X'. Without it, the last number."""
    text = text.split("### Instruction")[0]
    m = re.search(r"The answer is:?\s*(.*)", text)
    nums = NUM.findall(m.group(1) if m else text)
    if not nums:
        return None
    return (nums[0] if m else nums[-1]).replace(",", "")


def same_number(a, b):
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-4
    except ValueError:
        return False


@torch.no_grad()
def evaluate_gsm8k(model, tok, args, device, samples_path):
    from transformers import GenerationConfig
    rows = load_rows(args.eval_data, "test")
    rows = list(rows)[:args.eval_limit or None]
    prompts = [PROMPT.format(query=r["question"]) for r in rows]
    golds = [r["answer"].split("####")[-1].strip().replace(",", "") for r in rows]
    order = sorted(range(len(rows)), key=lambda i: -len(prompts[i]))
    gc = GenerationConfig(max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id,
                          eos_token_id=tok.eos_token_id)
    outs = [None] * len(rows)
    side = tok.padding_side
    tok.padding_side = "left"
    if device.type == "cuda":                 # generation has a padding mask: let PyTorch pick per call
        for name in ps.SDPA_ORDER:
            getattr(torch.backends.cuda, {"flash": "enable_flash_sdp", "cudnn": "enable_cudnn_sdp",
                                          "efficient": "enable_mem_efficient_sdp", "math": "enable_math_sdp"}[name])(True)
    model.eval()
    ctx = autocast_ctx(args, device)
    t0 = time.perf_counter()
    from tqdm import tqdm
    try:
        with plain_linears(model):
            for s in tqdm(range(0, len(order), args.eval_batch), desc="GSM8K", unit="batch", dynamic_ncols=True):
                idx = order[s:s + args.eval_batch]
                enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(device)
                with ctx:
                    gen = model.generate(**enc, generation_config=gc, use_cache=True)
                texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                for i, t in zip(idx, texts):
                    outs[i] = t
    finally:
        tok.padding_side = side
    correct = 0
    with open(samples_path, "w", encoding="utf-8") as f:
        for r, out, gold in zip(rows, outs, golds):
            pred = extract_answer(out)
            ok = same_number(pred, gold)
            correct += ok
            f.write(json.dumps({"question": r["question"], "output": out, "pred": pred, "gold": gold,
                                "correct": ok}, ensure_ascii=False) + "\n")
    return {"task": "gsm8k", "n": len(rows), "correct": correct, "accuracy": round(100 * correct / max(1, len(rows)), 2),
            "seconds": round(time.perf_counter() - t0, 1), "max_new_tokens": args.max_new_tokens}


# ----------------------------------------------------------------------------
# sub-commands
# ----------------------------------------------------------------------------

def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except Exception:
        return None


def run_tag(args):
    t = args.method
    if args.method in ("sparse", "masked"):
        t += f"-{args.select}-d{args.density:g}"
    if args.method == "lora":
        t += (f"-r{args.lora_r}" + ("-lean" if getattr(args, "lora_impl", "peft") == "lean" else "")
              + ("-bf16" if getattr(args, "lora_dtype", "fp32") == "bf16" else ""))
    if args.method != "none":
        t += f"-lr{args.lr:g}-s{args.seed}"
        if getattr(args, "time_budget", 0):
            t += f"-t{args.time_budget:g}m"
    return t + (f"-{args.tag}" if args.tag else "")


def pin(args):
    if args.pin == "off":                     # a suite's child: report the affinity it inherited
        cpus, every = ro.process_affinity(), os.cpu_count()
        if cpus and every and len(cpus) < every:
            return f"{cpus[0]}-{cpus[-1]} ({len(cpus)} logical processors, inherited)"
        return None
    cpus = ro.performance_cores()
    if cpus and ro.set_affinity(cpus):
        return f"{cpus[0]}-{cpus[-1]} ({len(cpus)} logical processors)"
    return None


def need_bf16_gpu(cap, name):
    """Stop on a GPU without bf16 tensor cores (before Ampere: T4, V100, P100): bf16 training and the bf16
    Triton tile kernels need compute capability 8.0 or newer."""
    if cap is not None and tuple(cap) < (8, 0):
        raise SystemExit(f"{name} (compute capability {cap[0]}.{cap[1]}) has no bf16 tensor cores; train.py needs an "
                         "Ampere or newer GPU (A100, L4, H100, RTX 30/40/50 series). On Colab: Runtime > Change "
                         "runtime type > A100 or L4.")


def gpu_capability():
    """(major, minor) of GPU 0 from nvidia-smi, without starting CUDA in this process; None if unknown."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=30).stdout.split()
        major, minor = out[0].split(".")
        return int(major), int(minor)
    except Exception:
        return None


def apply_checkpoint(model, ck, device):
    """sparse / masked: write the saved tiles into W."""
    data = torch.load(os.path.join(ck, "tiles.pt"), map_location="cpu")
    B = data["block"]
    mods = dict(ps.decoder_layers(model).named_modules())
    with torch.no_grad():
        for w in data["weights"]:
            W = mods[w["name"]].weight
            to, ti = W.shape[0] // B, W.shape[1] // B
            W.view(to, B, ti, B)[w["rows"].to(device), :, w["cols"].to(device), :] = w["tiles"].to(device, W.dtype)


def cmd_run(args):
    if args.lr is None:
        args.lr = DEFAULT_LR[args.method]
    device = ps.get_device()
    if device.type == "cuda" and args.dtype == "bf16":
        need_bf16_gpu(torch.cuda.get_device_capability(device), torch.cuda.get_device_name(device))
    pinned = pin(args)
    ro.keep_awake()
    gpu = ro.gpu_name() if device.type == "cuda" else "cpu"
    mslug = "tiny" if args.tiny else rp.slug(args.model.split("/")[-1])
    name = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{run_tag(args)}"
    root = os.path.join(args.out, rp.slug(gpu), mslug, name)
    os.makedirs(root, exist_ok=True)
    ck = os.path.join(args.checkpoints, rp.slug(gpu), mslug, name)
    print(f">>> {name} on {gpu} -> {root}" + (f" | pinned to {pinned}" if pinned else ""), flush=True)

    torch.manual_seed(args.seed)
    tok = load_tokenizer(args)
    model = load_model(args, tok, device)
    sdpa = None
    if device.type == "cuda" and args.attn == "sdpa":
        # the first SDPA backend that runs this model's training shapes (no mask: right padding); without
        # this a GQA model can fall back to the slow math path on builds without FlashAttention (Windows)
        sdpa = ps.pick_sdpa_for_model(model, args.max_len)
        if sdpa is None:
            raise SystemExit("no SDPA backend runs this model on this GPU")
        ps.use_sdpa_backend(sdpa)
        print(f"attention: SDPA backend '{sdpa}' for training", flush=True)
    t = time.time()
    examples, dropped = ([], 0) if args.method == "none" else train_examples(tok, args)
    data_s = time.time() - t
    model, opt, info, names = setup_method(model, args, examples, tok.pad_token_id, device)
    result = {"name": name, "model": "tiny" if args.tiny else args.model, "gpu": gpu, "pinned": pinned, "sdpa_backend": sdpa,
              "commit": git_commit(), "versions": ps.versions(), "started": datetime.now().isoformat(timespec="seconds"),
              "config": {k: v for k, v in vars(args).items() if k != "func"},
              "data": {"train": args.train_data, "examples": len(examples), "dropped_too_long": dropped,
                       "tokenize_seconds": round(data_s, 1)},
              "method_info": info}
    path = os.path.join(root, "run.json")

    def save():
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)

    save()
    if opt is not None:
        result["train"] = train(model, opt, examples, tok.pad_token_id, args, device, os.path.join(root, "log.jsonl"))
        if isinstance(opt, MasterTileAdamW):
            result["train"]["writeback"] = info.get("writeback")
        save()
        if args.save:
            os.makedirs(ck, exist_ok=True)
            if isinstance(opt, MasterTileAdamW):
                torch.save(opt.state_dict_tiles(names), os.path.join(ck, "tiles.pt"))
            elif info.get("lora_impl") == "lean":
                torch.save(ps.lean_lora_state(model), os.path.join(ck, "lean_lora.pt"))
            else:
                model.save_pretrained(ck)
            result["checkpoint"] = os.path.relpath(ck, HERE)
            save()
        tr = result["train"]
        print(f"trained {tr['steps']} steps in {tr['seconds'] / 60:.1f} min: loss {tr['loss_first']:.3f} -> "
              f"{tr['loss_final']:.3f}, {tr['step_ms_median']:.0f} ms/step, {tr['target_tokens_per_s']:.0f} target tok/s, "
              f"peak {tr['peak_mem_gb']} GB", flush=True)
    if args.eval_limit >= 0:
        result["eval"] = evaluate_gsm8k(model, tok, args, device, os.path.join(root, "eval_samples.jsonl"))
        save()
        e = result["eval"]
        print(f"GSM8K: {e['correct']}/{e['n']} = {e['accuracy']}% ({e['seconds'] / 60:.1f} min)", flush=True)
    return 0


def cmd_eval(args):
    with open(os.path.join(args.run, "run.json"), encoding="utf-8") as f:
        result = json.load(f)
    cfg = argparse.Namespace(**result["config"])
    for k in ("eval_limit", "eval_batch", "max_new_tokens", "eval_data"):
        if getattr(args, k) is not None:
            setattr(cfg, k, getattr(args, k))
    device = ps.get_device()
    pin(cfg)
    tok = load_tokenizer(cfg)
    model = load_model(cfg, tok, device)
    ck = os.path.join(HERE, result["checkpoint"]) if result.get("checkpoint") else None
    if cfg.method in ("sparse", "masked"):
        apply_checkpoint(model, ck, device)
    elif cfg.method == "lora" and getattr(cfg, "lora_impl", "peft") == "lean":
        ps.attach_lean_lora(model, cfg.lora_r, lean_lora_dtype(cfg, model, device))
        ps.load_lean_lora_state(model, torch.load(os.path.join(ck, "lean_lora.pt"), map_location="cpu"))
    elif cfg.method == "lora":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ck)
    result["eval"] = evaluate_gsm8k(model, tok, cfg, device, os.path.join(args.run, "eval_samples.jsonl"))
    with open(os.path.join(args.run, "run.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    e = result["eval"]
    print(f"GSM8K: {e['correct']}/{e['n']} = {e['accuracy']}%")
    return 0


def read_log(d):
    with open(os.path.join(d, "log.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def compare_runs(a, b):
    la, lb = read_log(a), read_log(b)
    n = min(len(la), len(lb))
    if not n:
        return None
    d = [abs(x["loss"] - y["loss"]) for x, y in zip(la[:n], lb[:n])]
    rel = [abs(x["loss"] - y["loss"]) / max(1e-6, abs(y["loss"])) for x, y in zip(la[:n], lb[:n])]
    tail = max(1, n // 10)
    return {"steps": n, "max_abs": max(d), "mean_abs": sum(d) / n, "max_rel": max(rel),
            "final_a": sum(x["loss"] for x in la[n - tail:n]) / tail,
            "final_b": sum(y["loss"] for y in lb[n - tail:n]) / tail}


def cmd_compare(args):
    c = compare_runs(args.a, args.b)
    if c is None:
        raise SystemExit("no common steps")
    print(f"{c['steps']} steps: |loss A - loss B| max {c['max_abs']:.4f} (relative {100 * c['max_rel']:.2f}%), "
          f"mean {c['mean_abs']:.4f}; last 10%: {c['final_a']:.4f} vs {c['final_b']:.4f}")
    return 0


def mean_std(xs):
    m = sum(xs) / len(xs)
    s = (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else 0.0
    return m, s


def cmd_report(args):
    runs = []
    for dp, _, files in os.walk(args.out):
        if "run.json" in files:
            with open(os.path.join(dp, "run.json"), encoding="utf-8") as f:
                r = json.load(f)
            r["_dir"] = dp
            runs.append(r)
    if not runs:
        raise SystemExit(f"no runs under {args.out}")
    runs.sort(key=lambda r: r["name"])
    # stopped before the end (a disconnect, a crash): not in the tables, listed at the end
    def finished(r):
        return "eval" in r if r["config"].get("eval_limit", 0) >= 0 else "train" in r

    unfinished = [r for r in runs if not finished(r)]
    runs = [r for r in runs if finished(r)]
    lines = ["# Training runs", "", "Accuracy: GSM8K test, greedy, MetaMathQA prompt. Loss: mean over the last 10% "
             "of steps. Speed: median of the logged windows after the first 10% of steps.", ""]
    head = ("| model | method | select | density | lr | seed | examples | steps | loss | GSM8K % | ms/step | "
            "target tok/s | peak GB | trained params | run |")
    lines += [head, "|" + "---|" * 15]
    groups = {}
    for r in runs:
        c, tr, ev, mi = r["config"], r.get("train", {}), r.get("eval", {}), r.get("method_info", {})
        sel = c["select"] if c["method"] in ("sparse", "masked") else ""
        dens = f"{c['density']:g}" if sel else ""
        lr = f"{c['lr']:g}" if c["method"] != "none" else ""
        meth = (f"lora r{c['lora_r']}" + (" lean" if c.get("lora_impl") == "lean" else "")
                + (" bf16" if c.get("lora_dtype") == "bf16" else "") if c["method"] == "lora" else c["method"])
        if c["method"] == "sparse" and c.get("kernel", "model") != "model":
            meth += f" ({c['kernel']})"
        if c.get("time_budget"):
            meth += f" @{c['time_budget']:g}min"
        acc = ev.get("accuracy")
        if ev and ev.get("n", 0) < 1319:
            acc = f"{acc} (n={ev['n']})"
        lines.append(f"| {r['model'].split('/')[-1]} | {meth} | {sel} | {dens} | {lr} | "
                     f"{c['seed'] if c['method'] != 'none' else ''} | {r['data']['examples']} | {tr.get('steps', '')} | "
                     f"{tr.get('loss_final', '')} | {acc if acc is not None else ''} | {tr.get('step_ms_median', '')} | "
                     f"{tr.get('target_tokens_per_s', '')} | {tr.get('peak_mem_gb', '')} | "
                     f"{mi.get('params_trained', '')} | {r['name']} |")
        if ev.get("n") == 1319 and c["method"] != "none":
            key = (r["model"], meth, sel, dens, lr, r["data"]["examples"], c.get("tag") or "")
            groups.setdefault(key, []).append(ev["accuracy"])
    multi = {k: v for k, v in groups.items() if len(v) > 1}
    if multi:
        lines += ["", "## Over seeds (full GSM8K test)", "", "| model | method | select | density | lr | examples | "
                  "seeds | GSM8K % |", "|---|---|---|---|---|---|---:|---:|"]
        for (m, meth, sel, dens, lr, ex, _), v in sorted(multi.items()):
            mu, sd = mean_std(v)
            lines.append(f"| {m.split('/')[-1]} | {meth} | {sel} | {dens} | {lr} | {ex} | {len(v)} | {mu:.2f} ± {sd:.2f} |")
    checks = [r for r in runs if (r["config"].get("tag") or "").startswith("check")]
    pairs = {}
    for r in checks:
        pairs.setdefault((r["model"], r["config"]["tag"]), {})[r["config"]["method"]] = r["_dir"]
    rows = [(k, p) for k, p in sorted(pairs.items()) if "sparse" in p and "masked" in p]
    if rows:
        lines += ["", "## Correctness: sparse (tile dW kernels) against masked (dense dW), same tiles and seed", "",
                  "| model | check | steps | max abs loss diff | max rel | mean abs | final sparse | final masked |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for (m, tag), p in rows:
            c = compare_runs(p["sparse"], p["masked"])
            if c:
                lines.append(f"| {m.split('/')[-1]} | {tag} | {c['steps']} | {c['max_abs']:.4f} | {100 * c['max_rel']:.2f}% | "
                             f"{c['mean_abs']:.4f} | {c['final_a']:.4f} | {c['final_b']:.4f} |")
    if unfinished:
        lines += ["", f"Unfinished runs, not in the tables ({len(unfinished)}): "
                  + ", ".join(r["name"] for r in unfinished)]
    md = "\n".join(lines) + "\n"
    path = os.path.join(args.out, "summary.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"written to {path}")
    return 0


# ----------------------------------------------------------------------------
# suite: several runs, one after another
# ----------------------------------------------------------------------------

# two runs with equal values here train and evaluate the same thing (the kernel, the write-back, pinning and the
# output folders change only the speed, or where the files go)
SAME_RUN = ("model", "tiny", "method", "select", "density", "block", "select_batches", "lora_r", "lora_dtype", "lr",
            "weight_decay", "warmup", "clip", "epochs", "max_steps", "micro_batch", "accum", "max_len", "dtype", "seed",
            "examples", "train_data", "eval_data", "eval_limit", "max_new_tokens", "tag", "lora_impl", "time_budget")
# options newer than some saved runs: a run.json without the key was made with this value
OLD_RUN = {"lora_impl": "peft", "time_budget": 0}


def run_config(a):
    """The configuration `train.py run <a>` would use."""
    ns = make_parser()[1].parse_args(a)
    if ns.lr is None:
        ns.lr = DEFAULT_LR[ns.method]
    if ns.eval_limit is None:
        ns.eval_limit = 0
    return vars(ns)


def finished_run(gdir, a):
    """A finished run under gdir (one GPU's results) with the configuration of `train.py run <a>`, or None.
    Finished: evaluated, or trained if it evaluates nothing (--eval-limit -1)."""
    want = run_config(a)
    for dp, _, files in os.walk(gdir):
        if "run.json" not in files:
            continue
        try:
            with open(os.path.join(dp, "run.json"), encoding="utf-8") as f:
                r = json.load(f)
        except (OSError, ValueError):
            continue
        c = r.get("config", {})
        if all(c.get(k, OLD_RUN.get(k)) == want[k] for k in SAME_RUN if k in c or k in OLD_RUN) and ("eval" in r if want["eval_limit"] >= 0 else "train" in r):
            return r
    return None


class BestLr:
    """A suite job whose learning rate is chosen when it starts: the lr of the best finished seed-0 run among
    `lrs` on this GPU (the first lr if none has finished). suite_plan fills in pre / post (the common and extra
    arguments of every job)."""

    def __init__(self, base, lrs, more):
        self.base, self.lrs, self.more, self.pre, self.post = base, lrs, more, [], []

    def args(self, lr, seed0=False):
        return self.pre + self.base + ["--lr", lr] + ([] if seed0 else self.more) + self.post

    def choose(self, find):
        acc = {}
        for lr in self.lrs:
            r = find(self.args(lr, seed0=True))
            if r and r.get("eval"):
                acc[lr] = r["eval"]["accuracy"]
        best = max(self.lrs, key=lambda lr: acc.get(lr, -1.0))          # ties, and nothing finished: the first
        seen = ", ".join(f"lr {lr} {acc[lr]}%" if lr in acc else f"lr {lr} not finished" for lr in self.lrs)
        return self.args(best), f"lr {best} (seed 0 on GSM8K: {seen})"


def suite_plan(plan, args):
    common = ["--model", args.model, "--examples", str(args.examples)] + (["--tiny", "--tokenizer", args.tokenizer]
                                                                          if args.tiny else [])
    if args.eval_limit is not None:
        common += ["--eval-limit", str(args.eval_limit)]
    check = ["--max-steps", str(args.check_steps), "--eval-limit", "-1", "--no-save"]
    jobs = []
    if plan in ("check", "first"):
        for m in ("masked", "sparse"):
            jobs.append((f"check_{m}", ["--method", m, "--select", "random", "--density", "0.05", "--tag", "check"] + check))
    if plan == "first":
        jobs += [
            ("base", ["--method", "none"]),
            ("lora", ["--method", "lora"]),
            ("sparse_random", ["--method", "sparse", "--select", "random"]),
            ("sparse_grad", ["--method", "sparse", "--select", "grad"]),
            ("sparse_wanda", ["--method", "sparse", "--select", "wanda"]),
            ("sparse_grad_lr3e-5", ["--method", "sparse", "--select", "grad", "--lr", "3e-5"]),
            ("sparse_grad_lr3e-4", ["--method", "sparse", "--select", "grad", "--lr", "3e-4"]),
        ]
    if plan == "seeds":
        for s in ("1", "2"):
            jobs += [(f"lora_s{s}", ["--method", "lora", "--seed", s]),
                     (f"sparse_grad_s{s}", ["--method", "sparse", "--select", "grad", "--seed", s]),
                     (f"sparse_random_s{s}", ["--method", "sparse", "--select", "random", "--seed", s])]
    if plan == "density":
        for d in ("0.01", "0.02", "0.1", "0.2"):
            jobs.append((f"sparse_grad_d{d}", ["--method", "sparse", "--select", "grad", "--density", d]))
    if plan == "round2":
        # 1. seeds 1 and 2 of the three main arms (with seed 0 from `first`: mean and std over 3 seeds)
        for sd in ("1", "2"):
            jobs += [(f"lora_s{sd}", ["--method", "lora", "--seed", sd]),
                     (f"sparse_grad_s{sd}", ["--method", "sparse", "--select", "grad", "--seed", sd]),
                     (f"sparse_random_s{sd}", ["--method", "sparse", "--select", "random", "--seed", sd])]
        # 2. a fair LoRA: its learning rate, and a rank with about as many trained parameters as 5% tiles
        jobs += [("lora_lr1e-4", ["--method", "lora", "--lr", "1e-4"]),
                 ("lora_lr5e-4", ["--method", "lora", "--lr", "5e-4"]),
                 ("lora_r64", ["--method", "lora", "--lora-r", "64"])]
        # 3. density: does selection matter more when fewer tiles are trained?
        for d in ("0.01", "0.02", "0.1", "0.2"):
            jobs.append((f"sparse_grad_d{d}", ["--method", "sparse", "--select", "grad", "--density", d]))
        jobs.append(("sparse_random_d0.01", ["--method", "sparse", "--select", "random", "--density", "0.01"]))
        # 4. more data: 50k examples, the main pair (last: skipped if the time budget is used up)
        jobs += [("sparse_grad_50k", ["--method", "sparse", "--select", "grad", "--examples", "50000"]),
                 ("lora_50k", ["--method", "lora", "--examples", "50000"])]
    if plan == "llama":
        # Qwen2.5-1.5B starts at 58% on GSM8K and every method ends at ~70%: too little headroom to tell
        # methods apart. Llama-3.2-1B is a much weaker math model. Main jobs first, extras after.
        L = ["--model", "meta-llama/Llama-3.2-1B"]
        Q = ["--model", "Qwen/Qwen2.5-1.5B"]
        for m in ("masked", "sparse"):
            jobs.append((f"llama_check_{m}", L + ["--method", m, "--select", "random", "--density", "0.05",
                                                   "--tag", "check"] + check))
        jobs.append(("llama_base", L + ["--method", "none"]))
        for sd in ("0", "1", "2"):
            jobs += [(f"llama_lora_s{sd}", L + ["--method", "lora", "--seed", sd]),
                     (f"llama_sparse_random_s{sd}", L + ["--method", "sparse", "--select", "random", "--seed", sd]),
                     (f"llama_sparse_grad_s{sd}", L + ["--method", "sparse", "--select", "grad", "--seed", sd])]
        # LoRA with bf16 adapters (the speed runs' setting): its training speed and whether quality holds
        jobs += [("llama_lora_bf16", L + ["--method", "lora", "--lora-dtype", "bf16"]),
                 ("qwen_lora_bf16", Q + ["--method", "lora", "--lora-dtype", "bf16"])]
        jobs += [("llama_sparse_random_d0.01", L + ["--method", "sparse", "--select", "random", "--density", "0.01"]),
                 ("llama_sparse_grad_d0.01", L + ["--method", "sparse", "--select", "grad", "--density", "0.01"]),
                 ("llama_sparse_random_d0.1", L + ["--method", "sparse", "--select", "random", "--density", "0.1"]),
                 ("qwen_sparse_grad_d0.2_lr3e-5", Q + ["--method", "sparse", "--select", "grad", "--density", "0.2",
                                                       "--lr", "3e-5"])]
        jobs += [("llama_sparse_random_50k", L + ["--method", "sparse", "--select", "random", "--examples", "50000"]),
                 ("llama_lora_50k", L + ["--method", "lora", "--examples", "50000"])]
    if plan == "llama2":
        # Llama-3.2-1B, after `llama`: sparse 5% beat LoRA r16 by ~3 points over 3 seeds, but trains ~4x the
        # parameters and ~0.5 GB more memory, and LoRA ran at one lr. Fairness first, then more seeds.
        L = ["--model", "meta-llama/Llama-3.2-1B"]
        lora, grad, rnd = (L + ["--method", "lora"], L + ["--method", "sparse", "--select", "grad"],
                           L + ["--method", "sparse", "--select", "random"])
        # 1. a tuned, parameter-matched LoRA: lr sweep at r16, and r64 (~45M parameters, as 5% tiles)
        jobs += [("llama_lora_lr1e-4", lora + ["--lr", "1e-4"]),
                 ("llama_lora_lr5e-4", lora + ["--lr", "5e-4"]),
                 ("llama_lora_lr1e-3", lora + ["--lr", "1e-3"]),
                 ("llama_lora_r64", lora + ["--lora-r", "64"])]
        # 2. seeds 3 and 4 of the main arms (5 seeds with `llama`)
        for sd in ("3", "4"):
            jobs += [(f"llama_lora_s{sd}", lora + ["--seed", sd]),
                     (f"llama_sparse_grad_s{sd}", grad + ["--seed", sd]),
                     (f"llama_sparse_random_s{sd}", rnd + ["--seed", sd])]
        # 3. about LoRA's memory: 2% tiles
        jobs += [("llama_sparse_grad_d0.02", grad + ["--density", "0.02"]),
                 ("llama_sparse_random_d0.02", rnd + ["--density", "0.02"])]
        # 4. 10% (random 10% was the best 20k run): grad, and a lower lr
        jobs += [("llama_sparse_grad_d0.1", grad + ["--density", "0.1"]),
                 ("llama_sparse_grad_d0.1_lr5e-5", grad + ["--density", "0.1", "--lr", "5e-5"])]
        # 5. more seeds where 1-4 may lead: LoRA r64 and grad 10%
        for sd in ("1", "2"):
            jobs += [(f"llama_lora_r64_s{sd}", lora + ["--lora-r", "64", "--seed", sd]),
                     (f"llama_sparse_grad_d0.1_s{sd}", grad + ["--density", "0.1", "--seed", sd])]
        # 6. 50k examples, grad (random and LoRA ran in `llama`)
        jobs.append(("llama_sparse_grad_50k", grad + ["--examples", "50000"]))
    if plan == "fair":
        # Llama-3.2-1B, after `llama2`: every arm at a tuned lr, all on one GPU, 3 seeds each. In `llama2` LoRA r16
        # was best at the largest lr tried (1e-3), and LoRA r64 and sparse 5% / 2% ran at one lr only.
        #   1. the correctness pair (the GPU or its software may be new) and two `llama2` results again (anchors:
        #      does this GPU reproduce the 4080's numbers?)
        #   2. lr sweep at seed 0, upward from `llama2`'s lrs
        #   3. seeds 1 and 2 of every arm, at the lr of its best seed-0 run in 1-2 on this GPU (all of seed 1 first)
        # On another GPU, run with --skip-done: after a disconnect the same command goes on where it stopped.
        L = ["--model", "meta-llama/Llama-3.2-1B", "--micro-batch", "2", "--accum", "16"]     # as every 4080 run
        lora, grad = L + ["--method", "lora"], L + ["--method", "sparse", "--select", "grad"]
        for m in ("masked", "sparse"):
            jobs.append((f"llama_check_{m}", L + ["--method", m, "--select", "random", "--density", "0.05",
                                                   "--tag", "check"] + check))
        jobs += [("llama_lora_lr1e-3", lora + ["--lr", "1e-3"]),                                   # 4080: 32.73 +- 0.45
                 ("llama_sparse_grad_d0.1_lr2e-4", grad + ["--density", "0.1", "--lr", "2e-4"])]  # 4080: 35.00 +- 0.43
        arms = [("llama_lora", lora, ["1e-3", "2e-3"]),                                 # 4080 r16: 5e-4 30.96, 2e-4 27.46
                ("llama_lora_r64", lora + ["--lora-r", "64"], ["5e-4", "1e-3"]),        # 4080: 2e-4 32.30
                ("llama_sparse_grad_d0.05", grad + ["--density", "0.05"], ["2e-4", "5e-4"]),   # 4080: 1e-4 30.52
                ("llama_sparse_grad_d0.02", grad + ["--density", "0.02"], ["2e-4", "5e-4"])]   # 4080: 1e-4 24.94
        jobs += [(f"{n}_lr{lr}", base + ["--lr", lr]) for n, base, lrs in arms for lr in lrs
                 if (n, lr) != ("llama_lora", "1e-3")]                                  # an anchor already
        for sd in ("1", "2"):
            jobs += [(f"{n}_best_s{sd}", BestLr(base, lrs, ["--seed", sd])) for n, base, lrs in arms]
            jobs.append((f"llama_sparse_grad_d0.1_lr2e-4_s{sd}", grad + ["--density", "0.1", "--lr", "2e-4", "--seed", sd]))
    if plan == "speed":
        # Llama-3.2-1B: is the LoRA speed baseline fair, and what do the Triton kernels add over a gather-based
        # tile dW? 80 optimizer steps per run, no evaluation; read ms/step and peak GB in the report.
        #   LoRA: peft against lean (profile_step.LeanLoRALinear), fp32 adapters under autocast against bf16
        #   sparse: --kernel model (ours) against cublas (gather the tiles' slices, one batched matmul per
        #           weight: how SMT-style code computes sub-matrix gradients), at 5 / 10 / 20% tiles
        # at micro-batch 2 x 16 (every quality run so far) and 4 x 8 (twice the tokens per launch: more GPU-bound).
        # The tag keeps --skip-done from taking one kernel's run for the other's.
        # Then one full run of lean LoRA per adapter dtype at LoRA r16's tuned lr (peft: 32.5-32.7 on GSM8K).
        L = ["--model", "meta-llama/Llama-3.2-1B"]
        short = ["--max-steps", "80", "--eval-limit", "-1", "--no-save"]
        for mb, acc in (("2", "16"), ("4", "8")):
            b = L + ["--micro-batch", mb, "--accum", acc] + short
            for impl in ("peft", "lean"):
                for dt in ("fp32", "bf16"):
                    jobs.append((f"speed_mb{mb}_lora_{impl}_{dt}", b + ["--method", "lora", "--lr", "1e-3", "--lora-impl",
                                                                       impl, "--lora-dtype", dt, "--tag", "speed"]))
            jobs.append((f"speed_mb{mb}_lora_r64_lean_bf16", b + ["--method", "lora", "--lora-r", "64", "--lr", "5e-4",
                                                                 "--lora-impl", "lean", "--lora-dtype", "bf16",
                                                                 "--tag", "speed"]))
            for d, lr in (("0.05", "5e-4"), ("0.1", "2e-4"), ("0.2", "1e-4")):
                for k in ("model", "cublas"):
                    jobs.append((f"speed_mb{mb}_sparse_d{d}_{k}", b + ["--method", "sparse", "--select", "random",
                                                                      "--density", d, "--lr", lr, "--kernel", k,
                                                                      "--tag", f"speed-{k}"]))
        lean = L + ["--micro-batch", "2", "--accum", "16", "--method", "lora", "--lora-impl", "lean", "--lr", "1e-3"]
        jobs += [("llama_lora_lean_fp32", lean), ("llama_lora_lean_bf16", lean + ["--lora-dtype", "bf16"])]
    if plan == "dense":
        # Llama-3.2-1B, after `fair`: more tiles. 10% was the best sparse arm, and the tile kernels gain most over
        # a gather-based dW at 20% and above. Does quality keep rising, and does it beat a LoRA with as many
        # trained parameters (r128 ~ 10% tiles, r256 ~ 20%)? lr sweep at seed 0, then seeds 1 and 2 at the best lr.
        L = ["--model", "meta-llama/Llama-3.2-1B", "--micro-batch", "2", "--accum", "16"]
        lora, grad = L + ["--method", "lora"], L + ["--method", "sparse", "--select", "grad"]
        arms = [("llama_sparse_grad_d0.2", grad + ["--density", "0.2"], ["1e-4", "2e-4", "5e-5"]),  # 10%: best at 2e-4
                ("llama_lora_r128", lora + ["--lora-r", "128"], ["2e-4", "5e-4"]),                  # r64: best at 5e-4
                ("llama_lora_r256", lora + ["--lora-r", "256"], ["2e-4", "1e-4"]),
                ("llama_sparse_grad_d0.3", grad + ["--density", "0.3"], ["1e-4", "5e-5"])]
        jobs += [(f"{n}_lr{lr}", base + ["--lr", lr]) for n, base, lrs in arms for lr in lrs]
        for sd in ("1", "2"):
            jobs += [(f"{n}_best_s{sd}", BestLr(base, lrs, ["--seed", sd])) for n, base, lrs in arms]
    if plan == "budget":
        # Llama-3.2-1B: the same wall-clock time for every arm (--time-budget), not the same number of steps.
        # Sparse takes less time per step, so it sees more examples in the budget: does that turn the tie with
        # tuned LoRA into a lead? Every arm at its best lr from `fair`. LoRA runs as lean LoRA (the fastest
        # LoRA here) with fp32 adapters; if `speed` shows bf16 adapters faster at equal quality, add
        # `-- --lora-dtype bf16`. 100k examples: no arm reaches a second epoch within 20 minutes.
        # Seed 0 of every arm and budget first, so a stopped night still has a complete comparison.
        L = ["--model", "meta-llama/Llama-3.2-1B", "--micro-batch", "2", "--accum", "16", "--examples", "100000"]
        lora = L + ["--method", "lora", "--lora-impl", "lean"]
        grad = L + ["--method", "sparse", "--select", "grad"]
        arms = [("lora_r16", lora + ["--lr", "1e-3"]),
                ("lora_r64", lora + ["--lora-r", "64", "--lr", "5e-4"]),
                ("sparse_d0.05", grad + ["--density", "0.05", "--lr", "5e-4"]),
                ("sparse_d0.1", grad + ["--density", "0.1", "--lr", "2e-4"])]
        for sd in ("0", "1", "2"):
            for minutes in ("10", "20"):
                jobs += [(f"budget{minutes}_{n}_s{sd}", base + ["--time-budget", minutes, "--seed", sd])
                         for n, base in arms]
    if plan == "smoke":
        jobs = [(f"check_{m}", ["--method", m, "--select", "random", "--density", "0.05", "--tag", "check",
                                "--max-steps", "6", "--eval-limit", "-1", "--no-save"]) for m in ("masked", "sparse")]
        jobs += [("sparse_grad", ["--method", "sparse", "--select", "grad", "--max-steps", "4", "--select-batches", "2",
                                  "--eval-limit", "4", "--max-new-tokens", "8"]),
                 ("base", ["--method", "none", "--eval-limit", "4", "--max-new-tokens", "8"])]
    for _, a in jobs:
        if isinstance(a, BestLr):
            a.pre, a.post = common, args.extra
    return [(n, a if isinstance(a, BestLr) else common + a + args.extra) for n, a in jobs]


def cmd_suite(args):
    jobs = suite_plan(args.plan, args)
    if not jobs:
        raise SystemExit(f"unknown plan {args.plan}")
    if args.dry_run:
        for n, a in jobs:
            if isinstance(a, BestLr):
                print(f"{n:<34} python train.py run {' '.join(a.args('<lr>'))}   "
                      f"(lr: best seed-0 run of {', '.join(a.lrs)})")
            else:
                print(f"{n:<34} python train.py run {' '.join(a)}")
        return 0
    if torch.cuda.is_available() and "fp32" not in args.extra:
        need_bf16_gpu(gpu_capability(), ro.gpu_name())
    gdir = os.path.join(args.out, rp.slug(ro.gpu_name() if torch.cuda.is_available() else "cpu"))
    pinned = pin(args)                       # children inherit the affinity
    ro.keep_awake()
    print(f">>> suite {args.plan}: {len(jobs)} runs -> {gdir}" + (f" | pinned to {pinned}" if pinned else ""), flush=True)
    t0, done, skipped = time.time(), [], []
    for i, (n, a) in enumerate(jobs, 1):
        if args.hours and time.time() - t0 > args.hours * 3600:
            print(f"time budget of {args.hours} h used up: {len(jobs) - i + 1} runs not started", flush=True)
            break
        if isinstance(a, BestLr):
            a, why = a.choose(lambda x: finished_run(gdir, x))
            print(f"\n{n}: {why}", flush=True)
        if args.skip_done:
            r = finished_run(gdir, a)
            if r:
                print(f"=== [{i}/{len(jobs)}] {n}: finished before ({r['name']}), skipped", flush=True)
                skipped.append(n)
                continue
        print(f"\n=== [{i}/{len(jobs)}] {n} ({(time.time() - t0) / 60:.0f} min so far)", flush=True)
        t = time.time()
        code = subprocess.call([sys.executable, os.path.join(HERE, "train.py"), "run", "--out", args.out, "--pin", "off"] + a,
                               cwd=HERE)
        done.append((n, code, (time.time() - t) / 60))
        print(f"=== {n}: exit {code}, {(time.time() - t) / 60:.1f} min", flush=True)
    print("\n" + "\n".join(f"{n:<34} exit {c}  {m:5.1f} min" for n, c, m in done), flush=True)
    if skipped:
        print(f"skipped, finished before: {len(skipped)} runs", flush=True)
    if os.path.isdir(gdir):
        cmd_report(argparse.Namespace(out=gdir))
    return 0 if all(c == 0 for _, c, _ in done) else 1


# ----------------------------------------------------------------------------

def add_common(p):
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--tiny", action="store_true", help="a 4-layer random Llama (CPU smoke tests); needs --tokenizer")
    p.add_argument("--tokenizer", default=None, help="default: the model's")
    p.add_argument("--examples", type=int, default=20000, help="training examples (0 = all)")
    p.add_argument("--eval-limit", type=int, default=None,
                   help="GSM8K questions (0 = all 1319, -1 = no evaluation)")
    p.add_argument("--out", default=os.path.join(HERE, "results", "train"))
    p.add_argument("--pin", default="auto", choices=["auto", "off"],
                   help="auto: on a hybrid Intel CPU (Windows), run on the performance cores")


def make_parser():
    """The command line parser, and its `run` sub-parser (the suite reads a job's configuration with it)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="train one configuration and evaluate it")
    add_common(r)
    r.add_argument("--method", default="sparse", choices=["none", "lora", "sparse", "masked"])
    r.add_argument("--select", default="grad", choices=["random", "grad", "wanda", "magnitude"])
    r.add_argument("--density", type=float, default=0.05)
    r.add_argument("--block", type=int, default=128)
    r.add_argument("--select-batches", type=int, default=64, help="warm-up micro-batches for grad / wanda scores")
    r.add_argument("--kernel", default="model", choices=["model", "layer", "fused", "cublas"],
                   help="sparse's tile dW: model = one grouped launch per backward (sparse_dw_model)")
    r.add_argument("--writeback", default="auto", choices=["auto", "grouped", "loop"])
    r.add_argument("--lora-r", type=int, default=16)
    r.add_argument("--lora-dtype", default="fp32", choices=["fp32", "bf16"],
                   help="fp32: adapters in fp32 under bf16 autocast (usual); bf16: as profile_step's speed runs")
    r.add_argument("--lora-impl", default="peft", choices=["peft", "lean"],
                   help="lean: profile_step.LeanLoRALinear, the same adapters without peft's per-layer overhead")
    r.add_argument("--time-budget", type=float, default=0,
                   help="train for this many minutes of wall-clock time instead of --epochs / --max-steps (0 = off)")
    r.add_argument("--lr", type=float, default=None, help="default: lora 2e-4, sparse / masked 1e-4")
    r.add_argument("--weight-decay", type=float, default=0.0)
    r.add_argument("--warmup", type=float, default=0.03, help="warm-up share of the steps (then cosine to 0)")
    r.add_argument("--clip", type=float, default=1.0)
    r.add_argument("--epochs", type=int, default=1)
    r.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (0 = the epochs)")
    r.add_argument("--micro-batch", type=int, default=4)
    r.add_argument("--accum", type=int, default=8, help="micro-batches per optimizer step (batch = micro-batch x accum)")
    r.add_argument("--max-len", type=int, default=512, help="longer examples are dropped")
    r.add_argument("--grad-ckpt", action="store_true")
    r.add_argument("--attn", default="sdpa")
    r.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"],
                   help="model weights (fp32 only for CPU tests: Triton's CPU interpreter gets bf16 wrong)")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--log-every", type=int, default=10)
    r.add_argument("--train-data", default=TRAIN_DATA, help="HF dataset or a .jsonl with query / response")
    r.add_argument("--eval-data", default=EVAL_DATA, help="HF dataset or a .jsonl with question / answer ('#### x')")
    r.add_argument("--eval-batch", type=int, default=64)
    r.add_argument("--max-new-tokens", type=int, default=512)
    r.add_argument("--checkpoints", default=os.path.join(HERE, "checkpoints"))
    r.add_argument("--no-save", dest="save", action="store_false", help="keep no checkpoint")
    r.add_argument("--tag", default="")
    r.set_defaults(func=cmd_run)

    e = sub.add_parser("eval", help="evaluate a saved run again")
    e.add_argument("--run", required=True, help="the run's results folder")
    e.add_argument("--eval-limit", type=int, default=None)
    e.add_argument("--eval-batch", type=int, default=None)
    e.add_argument("--max-new-tokens", type=int, default=None)
    e.add_argument("--eval-data", default=None)
    e.set_defaults(func=cmd_eval)

    s = sub.add_parser("suite", help="several runs one after another, then the report")
    add_common(s)
    s.add_argument("--plan", default="first",
                   choices=["check", "first", "round2", "llama", "llama2", "fair", "speed", "dense", "budget", "seeds",
                            "density", "smoke"])
    s.add_argument("--check-steps", type=int, default=200, help="optimizer steps of the correctness pair")
    s.add_argument("--hours", type=float, default=0, help="start no new run after this many hours (0 = no limit)")
    s.add_argument("--skip-done", action="store_true",
                   help="skip a run whose configuration finished before on this GPU (under --out): resumes a stopped suite")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("extra", nargs=argparse.REMAINDER, help="after --: passed to every run")
    s.set_defaults(func=cmd_suite)

    c = sub.add_parser("compare", help="loss curves of two runs, step by step")
    c.add_argument("a")
    c.add_argument("b")
    c.set_defaults(func=cmd_compare)

    p = sub.add_parser("report", help="one table of every run")
    p.add_argument("--out", default=os.path.join(HERE, "results", "train"))
    p.set_defaults(func=cmd_report)
    return ap, r


def main():
    args = make_parser()[0].parse_args()
    if getattr(args, "eval_limit", None) is None and args.cmd == "run":
        args.eval_limit = 0
    if args.cmd == "suite":
        args.extra = [x for x in args.extra if x != "--"]
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
