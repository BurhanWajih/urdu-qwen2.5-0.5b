"""Faster trainer for 16 GB T4 GPUs, used for the final model (docs/decisions.md D18): continued pretraining and SFT.

cpt.py and sft.py run one sequence at a time with gradient checkpointing and compute all 152k output scores at once, which gives about
1,000 tokens/s per T4. This file does the same training with less waste:
  * several sequences per step of the GPU, no checkpointing, fp16 with loss scaling, compiled layers
  * a compact forward pass over the transformers model's own weights; --check compares its output with transformers
  * the output layer is computed in chunks, and only at positions that have a label (in SFT: the assistant's tokens)
  * the learning-rate schedule follows the clock (--hours), so a run always finishes on time with the rate fully decayed
  * with --resume, an interrupted run continues where it was: <out>/state.pt holds the full-precision weights, the optimiser, the loss scale and the step

  --task cpt   packed 2048-token blocks: <data>/train.bin, val_urdu.bin, val_english.bin (uint32)
  --task sft   <data>/sft_train.jsonl, sft_val.jsonl; ChatML, loss on assistant tokens only, same masking as sft.py

Usage: python src/train/fast_train.py --task cpt --init runs/cpt/final --data data/mixes/stage2 --out runs/cpt2 --lr 8e-5 --hours 4
       torchrun --standalone --nproc_per_node=2 src/train/fast_train.py --task sft --init runs/cpt2/final --data data/sft_v3 --out runs/sft --lr 3e-5 --epochs 2
"""
import argparse
import json
import math
import os
import random
import shutil
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SEQ = 2048


def rms(x, w):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w


def rope(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


class Block(nn.Module):
    """One Qwen2.5 layer, written over the modules of the transformers model (shared weights)."""

    def __init__(self, layer, cfg):
        super().__init__()
        a, m = layer.self_attn, layer.mlp
        self.q, self.k, self.v, self.o = a.q_proj, a.k_proj, a.v_proj, a.o_proj
        self.gate, self.up, self.down = m.gate_proj, m.up_proj, m.down_proj
        self.n1, self.n2 = layer.input_layernorm, layer.post_attention_layernorm
        self.h, self.kv = cfg.num_attention_heads, cfg.num_key_value_heads
        self.d = cfg.hidden_size // self.h

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        y = rms(x, self.n1.weight)
        q = rope(self.q(y).view(B, T, self.h, self.d).transpose(1, 2), cos, sin)
        k = rope(self.k(y).view(B, T, self.kv, self.d).transpose(1, 2), cos, sin)
        v = self.v(y).view(B, T, self.kv, self.d).transpose(1, 2)
        r = self.h // self.kv
        k = k[:, :, None].expand(B, self.kv, r, T, self.d).reshape(B, self.h, T, self.d)
        v = v[:, :, None].expand(B, self.kv, r, T, self.d).reshape(B, self.h, T, self.d)
        a = F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        y = rms(x, self.n2.weight)
        return x + self.down(F.silu(self.gate(y)) * self.up(y))


class Fast:
    def __init__(self, hf, device, compile_):
        self.hf, c = hf, hf.config
        self.blocks = [Block(l, c) for l in hf.model.layers]
        if compile_:
            for b in self.blocks:
                b.compile()
        theta = getattr(c, "rope_theta", None) or c.rope_parameters["rope_theta"]
        d = c.hidden_size // c.num_attention_heads
        f = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
        t = torch.outer(torch.arange(4096, dtype=torch.float32), f)
        t = torch.cat((t, t), -1)
        self.cos, self.sin = t.cos().to(device), t.sin().to(device)

    def hidden(self, ids):
        x = F.embedding(ids, self.hf.model.embed_tokens.weight)
        cos, sin = self.cos[:ids.shape[1]], self.sin[:ids.shape[1]]
        for b in self.blocks:
            x = b(x, cos, sin)
        return rms(x, self.hf.model.norm.weight)


def step_loss(model, amp, ids, lab, denom=None, scaler=None, chunk=1536):
    """Sum of the token losses of one micro-batch; with a scaler, also back-propagates loss / denom."""
    train = scaler is not None
    with torch.set_grad_enabled(train), amp():
        h = model.hidden(ids)[:, :-1].reshape(-1, model.hf.config.hidden_size)
    y = lab[:, 1:].reshape(-1)
    keep = (y != -100).nonzero(as_tuple=True)[0]
    sel, y = h.index_select(0, keep), y.index_select(0, keep)
    s = sel.detach().requires_grad_(train)
    W, total = model.hf.model.embed_tokens.weight, 0.0
    for i in range(0, len(y), chunk):
        with torch.set_grad_enabled(train), amp():
            loss = F.cross_entropy(F.linear(s[i:i + chunk], W).float(), y[i:i + chunk], reduction="sum")
        if train:
            scaler.scale(loss / denom).backward()
        total += loss.detach()
    if train:
        sel.backward(s.grad)
    return total, len(y)


# data -------------------------------------------------------------------------------------------------------------------

class CPTData:
    """Blocks in file order (the mix is already shuffled). Each optimiser step takes `seqs` blocks, split over the GPUs."""

    def __init__(self, args, rank, world):
        self.x = np.memmap(os.path.join(args.data, "train.bin"), dtype=np.uint32, mode="r").reshape(-1, SEQ)
        self.seqs, self.mb = max(world, args.batch_tokens // SEQ), max(1, args.micro_tokens // SEQ)
        self.rank, self.world, self.steps = rank, world, len(self.x) // self.seqs
        self.val = {n: np.memmap(os.path.join(args.data, f"val_{n}.bin"), dtype=np.uint32, mode="r").reshape(-1, SEQ)[:args.val_blocks] for n in ("urdu", "english")}

    def step(self, i):
        b = self.x[i * self.seqs:(i + 1) * self.seqs][self.rank::self.world]
        out = []
        for j in range(0, len(b), self.mb):
            t = torch.from_numpy(b[j:j + self.mb].astype(np.int64))
            out.append((t, t))
        return out, self.seqs * (SEQ - 1)

    def evals(self):
        for n, v in self.val.items():
            v = v[self.rank::self.world]
            yield n, [(lambda t: (t, t))(torch.from_numpy(v[j:j + self.mb].astype(np.int64))) for j in range(0, len(v), self.mb)]


class SFTData:
    """Rows are shuffled every epoch; the rows of a step are sorted by length and padded together on the right.
    Attention is causal, so real tokens never see the padding and no mask is needed."""

    def __init__(self, args, rank, world):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval"))
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from gen_utils import SYSTEM
        from sft import encode
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
        self.dropped = 0

        def load(name):
            rows = []
            for l in open(os.path.join(args.data, name), encoding="utf-8"):
                m = json.loads(l)["messages"]
                if m[0]["role"] != "system":
                    m = [{"role": "system", "content": SYSTEM}] + m
                ids, lab = encode(tok, m)
                if len(ids) > args.max_len:
                    self.dropped += 1
                    continue
                rows.append((ids, lab))
            return rows
        self.rows, self.valrows = load("sft_train.jsonl"), sorted(load("sft_val.jsonl"), key=lambda r: len(r[0]))
        self.bs, self.mt, self.rank, self.world = args.batch_rows, args.micro_tokens, rank, world
        per = len(self.rows) // self.bs
        self.steps, order = math.ceil(args.epochs * per), []
        for e in range(math.ceil(args.epochs)):
            p = list(range(len(self.rows)))
            random.Random(args.seed + e).shuffle(p)
            order += p[:per * self.bs]
        self.order = order
        # replay (docs/decisions.md D19): windows of plain pretraining text in every step, with the ordinary next-token loss on all their tokens,
        # so fine-tuning moves the model less away from what it knows; the validation text of that mix shows how much it still moves
        self.replay, self.replay_share = None, 0.0
        if args.replay:
            x = np.memmap(os.path.join(args.replay, "train.bin"), dtype=np.uint32, mode="r")
            self.replay, self.rk, self.rl = x, args.replay_blocks, args.replay_len
            self.rorder = np.random.default_rng(args.seed + 7).permutation(len(x) // self.rl)
            self.val = {n: np.memmap(os.path.join(args.replay, f"val_{n}.bin"), dtype=np.uint32, mode="r").reshape(-1, SEQ)[:args.val_blocks] for n in ("urdu", "english")}
            sample = self.rows[:2000]
            chat = sum(sum(t != -100 for t in r[1][1:]) for r in sample) / max(1, len(sample)) * self.bs     # supervised chat tokens in an average step
            self.replay_share = round(self.rk * (self.rl - 1) / (self.rk * (self.rl - 1) + chat), 3)

    def pad(self, rows):
        n = min(SEQ, -(-max(len(r[0]) for r in rows) // 64) * 64)
        ids = torch.full((len(rows), n), 151643)
        lab = torch.full((len(rows), n), -100)
        for i, (a, b) in enumerate(rows):
            ids[i, :len(a)], lab[i, :len(b)] = torch.tensor(a), torch.tensor(b)
        return ids, lab

    def split(self, rows):
        out, cur = [], []
        for r in rows:                                  # rows are sorted, so the last one is the longest
            if cur and (len(cur) + 1) * (-(-len(r[0]) // 64) * 64) > self.mt:
                out.append(self.pad(cur))
                cur = []
            cur.append(r)
        return out + [self.pad(cur)] if cur else out

    def step(self, i):
        rows = sorted((self.rows[j] for j in self.order[i * self.bs:(i + 1) * self.bs]), key=lambda r: len(r[0]))
        micro, denom = self.split(rows[self.rank::self.world]), sum(sum(x != -100 for x in r[1][1:]) for r in rows)
        if self.replay is not None:                     # the same windows on every GPU count, each GPU computes its share of them
            w = [int(self.rorder[(i * self.rk + j) % len(self.rorder)]) for j in range(self.rk)][self.rank::self.world]
            if w:
                t = torch.from_numpy(np.stack([self.replay[k * self.rl:(k + 1) * self.rl] for k in w]).astype(np.int64))
                micro.append((t, t))
            denom += self.rk * (self.rl - 1)
        return micro, denom

    def evals(self):
        yield "sft", self.split(self.valrows[self.rank::self.world])
        if self.replay is not None:
            mb = max(1, self.mt // SEQ)
            for n, v in self.val.items():
                v = v[self.rank::self.world]
                yield n, [(lambda t: (t, t))(torch.from_numpy(v[j:j + mb].astype(np.int64))) for j in range(0, len(v), mb)]


# ------------------------------------------------------------------------------------------------------------------------

def save(hf, tok_src, out, sft):
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    sd = {k: v.detach().to(torch.float16).cpu() for k, v in hf.state_dict().items() if k != "lm_head.weight"}
    from safetensors.torch import save_file
    os.makedirs(tmp)
    save_file(sd, os.path.join(tmp, "model.safetensors"), metadata={"format": "pt"})
    cfg = hf.config.to_dict()
    cfg.update(torch_dtype="float16", dtype="float16", use_cache=True, tie_word_embeddings=True, architectures=["Qwen2ForCausalLM"])
    json.dump(cfg, open(os.path.join(tmp, "config.json"), "w"), indent=2)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    if sft:
        tok.eos_token = "<|im_end|>"
        json.dump({"bos_token_id": 151643, "eos_token_id": [151645, 151643], "pad_token_id": 151643, "do_sample": False}, open(os.path.join(tmp, "generation_config.json"), "w"))
    tok.save_pretrained(tmp)
    shutil.rmtree(out, ignore_errors=True)
    os.rename(tmp, out)


def save_state(path, hf, opt, scaler, **extra):
    """Everything a restart needs, in one file that is replaced in one operation: a kill while writing leaves the previous state intact."""
    torch.save({"model": {k: v.detach().cpu() for k, v in hf.named_parameters()}, "opt": opt.state_dict(), "scaler": scaler.state_dict(), **extra}, path + ".tmp")
    os.replace(path + ".tmp", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["cpt", "sft"], required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--data")
    ap.add_argument("--out")
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--min-lr", type=float, default=0.08, help="final rate as a share of the peak")
    ap.add_argument("--warmup", type=int, default=30, help="optimiser steps")
    ap.add_argument("--wd", type=float, default=None)
    ap.add_argument("--batch-tokens", type=int, default=65536, help="CPT: tokens per optimiser step, all GPUs together")
    ap.add_argument("--batch-rows", type=int, default=64, help="SFT: rows per optimiser step")
    ap.add_argument("--micro-tokens", type=int, default=8192, help="padded tokens per forward pass on one GPU")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--hours", type=float, default=0, help="finish within this time; the schedule follows the clock")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--eval-every", type=float, default=45, help="minutes")
    ap.add_argument("--save-every", type=float, default=30, help="minutes")
    ap.add_argument("--val-blocks", type=int, default=64)
    ap.add_argument("--replay", default="", help="SFT: folder of a pretraining mix (train.bin, val_urdu.bin, val_english.bin); plain text from it goes into "
                    "every step, and the loss on its validation text is reported with the chat validation loss")
    ap.add_argument("--replay-blocks", type=int, default=2, help="SFT with --replay: windows of plain text per optimiser step, all GPUs together")
    ap.add_argument("--replay-len", type=int, default=1024, help="SFT with --replay: tokens per window")
    ap.add_argument("--keep-at", default="", help="also keep the model at these shares of training, e.g. 0.5,0.75 -> <out>/ckpt_050, <out>/ckpt_075")
    ap.add_argument("--resume", action="store_true", help="write <out>/state.pt every --save-every minutes and continue from it if it exists; does nothing if <out>/final exists")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--optim", choices=["bnb", "torch"], default="bnb")
    ap.add_argument("--init-scale", type=float, default=2.0 ** 15, help="first fp16 loss scale; it halves after an overflow and doubles after 500 clean steps")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--check", action="store_true", help="compare the forward pass and the loss with transformers, then exit")
    args = ap.parse_args()

    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    if args.resume and not args.check and os.path.exists(os.path.join(args.out, "run_info.json")):
        print("already finished:", args.out, flush=True)
        return
    cuda = torch.cuda.is_available()
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(dev)
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    amp = (lambda: torch.autocast("cuda", dtype=torch.float16)) if cuda else (lambda: torch.autocast("cpu", enabled=False))
    hf = AutoModelForCausalLM.from_pretrained(args.init, dtype=torch.float32).to(dev)
    hf.config.use_cache = False
    model = Fast(hf, dev, compile_=cuda and not args.no_compile and not args.check)

    if args.check:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
        x = tok("پاکستان جنوبی ایشیا کا ایک ملک ہے۔ اس کا دارالحکومت اسلام آباد ہے اور سب سے بڑا شہر کراچی ہے۔ The capital of France is Paris.", return_tensors="pt").input_ids.to(dev)
        with torch.no_grad():
            a = hf(x).logits.float()
            b = F.linear(model.hidden(x), hf.model.embed_tokens.weight).float()
            la = F.cross_entropy(a[0, :-1], x[0, 1:]).item()
        # the loss weight of one token is the same as in training: this text is short, so the full scale would overflow fp16
        sc = torch.amp.GradScaler(dev.type, init_scale=args.init_scale * (x.shape[1] - 1) / args.batch_tokens, enabled=cuda)
        hf.zero_grad()
        lb, n = step_loss(model, amp, x, x, x.shape[1] - 1, sc)
        g1 = {k: p.grad / sc.get_scale() for k, p in hf.named_parameters()}
        hf.zero_grad()
        hf(x, labels=x).loss.backward()
        ref = {k: p.grad.clone() for k, p in hf.named_parameters()}

        def gap(g):
            """relative difference from the full-precision transformers gradient: over all weights, and in the worst tensor"""
            d = {k: (g[k] - ref[k]).norm().item() for k in ref}
            total = math.sqrt(sum(v * v for v in d.values()) / sum(v.norm().item() ** 2 for v in ref.values()))
            return f"{total:.1e} overall, {max(d[k] / ref[k].norm().item() for k in ref):.1e} worst"
        print(f"max logit difference {(a - b).abs().max():.2e} | same top token {(a.argmax(-1) == b.argmax(-1)).all().item()} | loss {la:.5f} vs {(lb / n).item():.5f} | gradient difference {gap(g1)}")
        if cuda:                                        # how much of that is fp16 rounding: transformers itself under fp16
            hf.zero_grad()
            with amp():
                l2 = hf(x, labels=x).loss
            sc.scale(l2).backward()
            print(f"transformers under fp16: loss {l2.item():.5f} | gradient difference {gap({k: p.grad / sc.get_scale() for k, p in hf.named_parameters()})}")
        return

    data = (CPTData if args.task == "cpt" else SFTData)(args, rank, world)
    params = list(hf.named_parameters())
    wd = args.wd if args.wd is not None else (0.1 if args.task == "cpt" else 0.0)
    groups = [{"params": [p for _, p in params if p.ndim >= 2], "weight_decay": wd}, {"params": [p for _, p in params if p.ndim < 2], "weight_decay": 0.0}]
    betas = (0.9, 0.95) if args.task == "cpt" else (0.9, 0.999)
    if args.optim == "bnb" and cuda:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(groups, lr=args.lr, betas=betas, eps=1e-8)
    else:
        opt = torch.optim.AdamW(groups, lr=args.lr, betas=betas, eps=1e-8, fused=cuda)
    scaler = torch.amp.GradScaler(dev.type, init_scale=args.init_scale, growth_interval=500, enabled=cuda)
    os.makedirs(args.out, exist_ok=True)
    steps = min(data.steps, args.max_steps or 10 ** 9)
    state_path, state = os.path.join(args.out, "state.pt"), None
    same = {k: v for k, v in vars(args).items() if k not in ("eval_every", "save_every", "micro_tokens", "no_compile", "resume")}   # what must not change in a restart
    if args.resume and os.path.exists(state_path):
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if state["same"] != same or state["steps"] != steps:
            raise SystemExit(f"{state_path} belongs to a run with other settings: {state['same']}, {state['steps']} steps")
        with torch.no_grad():
            for k, p in params:
                p.copy_(state["model"][k])
        opt.load_state_dict(state["opt"])
        scaler.load_state_dict(state["scaler"])
        if rank == 0:                                   # the steps after the saved one are done again, so their log rows go
            path = os.path.join(args.out, "log_0.jsonl")
            rows = [l for l in open(path) if json.loads(l).get("step", json.loads(l).get("kept", 0)) <= state["i"]]
            open(path, "w").writelines(rows)
    log = open(os.path.join(args.out, f"log_{rank}.jsonl"), "a") if rank == 0 else None

    def say(d):
        if rank == 0:
            print(json.dumps(d), flush=True)
            log.write(json.dumps(d) + "\n")
            log.flush()

    def reduce(*v):
        t = torch.tensor(v, dtype=torch.float64, device=dev)
        if world > 1:
            dist.all_reduce(t)
        return t.tolist()

    def evaluate(step):
        r = {"step": step}
        for name, batches in data.evals():
            s = n = 0
            for ids, lab in batches:
                a, b = step_loss(model, amp, ids.to(dev), lab.to(dev))
                s, n = s + float(a), n + b
            s, n = reduce(s, n)
            r["val_" + name] = round(s / n, 4)
        say(r)

    say({"args": vars(args), "steps_available": data.steps, "world": world, "rows_dropped": getattr(data, "dropped", 0), "replay_share": getattr(data, "replay_share", 0),
         "gpu": torch.cuda.get_device_name(0) if cuda else "cpu"})
    keep = sorted(float(x) for x in args.keep_at.split(",") if x.strip())
    if state is None:
        evaluate(0)
    t0 = last_eval = last_save = last_log = time.time()
    seen, run, run_n, i = 0, 0.0, 0, 0
    if state is not None:
        i, run, run_n, keep, t0 = state["i"], state["run"], state["run_n"], state["keep"], t0 - state["seconds"]
        say({"resumed": i})
        state = None
    while i < steps:
        p = i / steps
        if args.hours:
            p = max(p, (time.time() - t0) / 3600 / args.hours)
            p = reduce(p)[0] / world
            if p >= 1:
                break
        lr = args.lr * min(1, (i + 1) / args.warmup) * (args.min_lr + (1 - args.min_lr) * 0.5 * (1 + math.cos(math.pi * min(1, p))))
        for g in opt.param_groups:
            g["lr"] = lr
        micro, denom = data.step(i)
        tot = torch.zeros((), device=dev)
        for ids, lab in micro:
            a, _ = step_loss(model, amp, ids.to(dev, non_blocking=True), lab.to(dev, non_blocking=True), denom, scaler)
            tot += a
            seen += ids.numel()
        if world > 1:
            for _, q in params:
                if q.grad is None:
                    q.grad = torch.zeros_like(q)
                dist.all_reduce(q.grad)
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_([q for _, q in params], 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        run, run_n, i = run + reduce(float(tot))[0], run_n + denom, i + 1
        now = time.time()
        if i <= 3 or i % 20 == 0 or i == steps:
            say({"step": i, "loss": round(run / run_n, 4), "lr": round(lr, 8), "gnorm": round(float(gn), 2), "scale": scaler.get_scale(), "tok_s": round(seen * world / (now - last_log)), "min": round((now - t0) / 60, 1),
                 "progress": round(p, 3), "mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1) if cuda else 0})
            run, run_n, seen, last_log = 0.0, 0, 0, now
        if keep and i < steps:                          # every GPU must agree on the moment, so the share of training is averaged over them
            done = i / steps if not args.hours else reduce(max(i / steps, (now - t0) / 3600 / args.hours))[0] / world
            if done >= keep[0]:
                f = keep.pop(0)
                evaluate(i)
                if rank == 0:
                    save(hf, args.init, os.path.join(args.out, f"ckpt_{round(f * 100):03d}"), args.task == "sft")
                say({"kept": i, "share": f})
        due = reduce(float(now - last_eval > args.eval_every * 60), float(now - last_save > args.save_every * 60))
        if due[0] > 0:
            evaluate(i)
            last_eval = time.time()
        if due[1] > 0:
            if rank == 0 and args.resume:
                save_state(state_path, hf, opt, scaler, i=i, run=run, run_n=run_n, keep=keep, seconds=time.time() - t0, steps=steps, same=same)
            elif rank == 0:
                save(hf, args.init, os.path.join(args.out, "ckpt"), args.task == "sft")
            last_save = time.time()
            say({"saved": i})
    evaluate(i)
    if rank == 0:
        save(hf, args.init, os.path.join(args.out, "final"), args.task == "sft")
        rows = [json.loads(l) for l in open(os.path.join(args.out, "log_0.jsonl"))]
        json.dump({"args": vars(args), "steps": i, "minutes": round((time.time() - t0) / 60, 1), "world": world, "log": rows}, open(os.path.join(args.out, "run_info.json"), "w"), indent=1)
        if os.path.exists(state_path):
            os.remove(state_path)
        print("TRAIN DONE", flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
