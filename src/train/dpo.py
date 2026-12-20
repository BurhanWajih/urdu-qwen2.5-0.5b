"""Preference training (DPO) for the final model (docs/decisions.md D18): the teacher's answer is preferred to the model's own answer to the same prompt.

It uses the compact model and the fp16 settings of fast_train.py. The loss is DPO plus a small likelihood term on the preferred answer, which keeps its probability
from falling. The reference model is the starting point, so its scores are computed once before training and only one model is in memory.

  python src/train/dpo.py gen --model runs/sft/final --data data/sft_v3 --out data/dpo --n 4000      # the model's own sampled answers -> pairs.jsonl
  python src/train/dpo.py train --init runs/sft/final --data data/dpo --out runs/dpo --lr 5e-6       # -> runs/dpo/final
  python src/train/dpo.py check --init <small model>                                                 # loss and gradients against a plain implementation
"""
import argparse, json, math, os, random, sys, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "eval")]
from fast_train import SEQ, Fast, save          # noqa: E402
from gen_utils import SYSTEM, chat_prompt, load  # noqa: E402
from sft import encode                          # noqa: E402
SOURCES = {"teacher-chat": 1.0, "teacher-core": .35, "teacher-wikiqa": .3, "teacher-openbook": .3, "teacher-summ": .5, "teacher-search": .4, "teacher-trans": .4, "seed-native": .5, "smoltalk/smol-magpie-ultra": .25}     # share of each source that is used
read = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]


def gen(a):
    rng, rows, seen = random.Random(a.seed), [], set()
    for r in read(os.path.join(a.data, "sft_train.jsonl")):
        m = r["messages"][:2]                                   # of a conversation, the first question and answer
        if [x["role"] for x in m] == ["user", "assistant"] and rng.random() < SOURCES.get(r["source"], 0) and len(m[0]["content"].split()) < 260 and len(m[1]["content"].split()) < 230 and m[0]["content"] not in seen:
            seen.add(m[0]["content"]); rows.append({"source": r["source"], "prompt": m[0]["content"], "chosen": m[1]["content"]})
    rng.shuffle(rows)
    rows = rows[a.part[0]::a.part[1]][:a.n]
    rows.sort(key=lambda r: len(r["prompt"]) + 2 * len(r["chosen"]))
    tok, model, dev = load(a.model); stop = [151645, 151643]; torch.manual_seed(a.seed); t0 = time.time(); out = []
    for i in range(0, len(rows), a.batch):
        b = rows[i:i + a.batch]; enc = tok([chat_prompt(tok, r["prompt"]) for r in b], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        limit = min(420, int(1.5 * max(len(tok(r["chosen"])["input_ids"]) for r in b)) + 20)
        with torch.no_grad(): g = model.generate(**enc, max_new_tokens=limit, do_sample=True, temperature=a.temperature, top_k=40, eos_token_id=stop, pad_token_id=151643)[:, enc["input_ids"].shape[1]:]
        for r, x in zip(b, g.tolist()):
            end = next((j for j, t in enumerate(x) if t in stop), None)
            r["rejected"], r["finished"] = tok.decode(x[:end], skip_special_tokens=True).strip(), end is not None
            if r["rejected"] and r["rejected"] != r["chosen"]: out.append(r)
        if i // a.batch % 8 == 0: print(f"{i + len(b)}/{len(rows)} prompts, {(time.time() - t0) / 60:.1f} min", flush=True)
    os.makedirs(a.out, exist_ok=True); rng.shuffle(out)
    with open(os.path.join(a.out, f"pairs_{a.part[0]}.jsonl"), "w", encoding="utf-8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    print("PAIRS", len(out), "| unfinished rejected answers:", sum(not r["finished"] for r in out))


def rows_of(tok, r):
    """(ids, labels) of the preferred and of the rejected answer; an answer that ran into the limit gets no end token."""
    out = []
    for k in ("chosen", "rejected"):
        ids, lab = encode(tok, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r[k]}])
        if k == "rejected" and not r.get("finished", True): ids, lab = ids[:-2], lab[:-2]
        out.append((ids, lab))
    return out


def pad(pairs):
    rows = [p[0] for p in pairs] + [p[1] for p in pairs]; n = min(SEQ, -(-max(len(x[0]) for x in rows) // 64) * 64)
    ids, lab = torch.full((len(rows), n), 151643), torch.full((len(rows), n), -100)
    for i, (x, y) in enumerate(rows): ids[i, :len(x)], lab[i, :len(y)] = torch.tensor(x), torch.tensor(y)
    return ids, lab


def micro(pairs, limit):
    """Pairs of similar length together; both answers of a pair stay in the same batch."""
    size = lambda p: -(-max(len(p[0][0]), len(p[1][0])) // 64) * 64
    out, cur = [], []
    for p in sorted(pairs, key=size):
        if cur and 2 * (len(cur) + 1) * size(p) > limit: out.append(cur); cur = []
        cur.append(p)
    return out + [cur]


def pair_step(model, amp, ids, lab, ref=None, beta=.1, lam=0., denom=1, scaler=None, chunk=1536):
    """Rows: n preferred answers, then the n rejected ones. The gradient of the DPO loss is a weighted sum of token gradients, so the output layer is run twice in
    chunks: once without gradients for the weights, once with them. Returns (log-probability of every answer, loss sum, margins)."""
    train = scaler is not None; W = model.hf.model.embed_tokens.weight
    with torch.set_grad_enabled(train), amp(): h = model.hidden(ids)[:, :-1].reshape(-1, model.hf.config.hidden_size)
    y = lab[:, 1:].reshape(-1); keep = (y != -100).nonzero(as_tuple=True)[0]; row = keep // (ids.shape[1] - 1); sel, y = h.index_select(0, keep), y.index_select(0, keep)

    def ce(x, i):
        with amp(): o = F.linear(x[i:i + chunk], W)
        return F.cross_entropy(o.float(), y[i:i + chunk], reduction="none")
    with torch.no_grad(): lp = -torch.cat([ce(sel.detach(), i) for i in range(0, len(y), chunk)])
    s = torch.zeros(len(ids), device=ids.device).index_add_(0, row, lp); m = torch.zeros_like(s).index_add_(0, row, torch.ones_like(lp)); n = len(ids) // 2
    if ref is None: return s, m
    z = beta * ((s[:n] - s[n:]) - (ref[:n] - ref[n:])); g = beta * torch.sigmoid(-z)
    if train:
        w = torch.cat((g + lam / m[:n], -g))[row] / denom; x = sel.detach().requires_grad_(True)
        for i in range(0, len(y), chunk): scaler.scale((ce(x, i) * w[i:i + chunk]).sum()).backward()
        sel.backward(x.grad)
    return s, (-F.logsigmoid(z)).sum() + lam * (-s[:n] / m[:n]).sum(), z, m


def train(a):
    cuda = torch.cuda.is_available(); dev = torch.device("cuda" if cuda else "cpu"); amp = (lambda: torch.autocast("cuda", dtype=torch.float16)) if cuda else (lambda: torch.autocast("cpu", enabled=False))
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B"); hf = AutoModelForCausalLM.from_pretrained(a.init, dtype=torch.float32).to(dev); hf.config.use_cache = False; model = Fast(hf, dev, compile_=cuda and not a.no_compile)
    rows = [r for f in sorted(os.listdir(a.data)) if f.startswith("pairs") for r in read(os.path.join(a.data, f))]; random.Random(a.seed).shuffle(rows)
    data = [p for p in (rows_of(tok, r) for r in rows) if max(len(p[0][0]), len(p[1][0])) <= 1024]; nv = min(128, len(data) // 10); os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "log.jsonl"), "a")

    def say(d): print(json.dumps(d), flush=True); log.write(json.dumps(d) + "\n"); log.flush()
    say({"args": {k: v for k, v in vars(a).items() if k != "fn"}, "pairs": len(data), "validation": nv}); t0 = time.time()
    for b in micro([(p[0], p[1], i) for i, p in enumerate(data)], a.micro_tokens * 2):          # reference scores: the starting model
        ids, lab = pad(b)
        with torch.no_grad(): s, _ = pair_step(model, amp, ids.to(dev), lab.to(dev))
        for j, p in enumerate(b): data[p[2]] = (p[0], p[1], float(s[j]), float(s[len(b) + j]))
    say({"reference_min": round((time.time() - t0) / 60, 1)}); val, tr = data[:nv], data[nv:]

    def run(b, **kw):
        ids, lab = pad(b); ref = torch.tensor([p[2] for p in b] + [p[3] for p in b], device=dev)
        s, loss, z, m = pair_step(model, amp, ids.to(dev), lab.to(dev), ref, a.beta, a.lam, **kw); n = len(b)
        return torch.stack((loss.detach(), (z > 0).float().sum(), ((s - ref) / m)[:n].sum(), ((s - ref) / m)[n:].sum()))

    def evaluate(i):
        with torch.no_grad(): t = sum(run(b) for b in micro(val, a.micro_tokens)) / len(val)
        say({"step": i, "val_loss": round(float(t[0]), 4), "val_prefers_teacher": round(float(t[1]), 3), "val_chosen_change": round(float(t[2]), 3), "val_rejected_change": round(float(t[3]), 3)})
    ps = list(hf.parameters()); groups = [{"params": [p for p in ps if p.ndim >= 2], "weight_decay": 0.}, {"params": [p for p in ps if p.ndim < 2], "weight_decay": 0.}]
    if cuda:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(groups, lr=a.lr, betas=(.9, .99), eps=1e-8)
    else: opt = torch.optim.AdamW(groups, lr=a.lr, betas=(.9, .99), eps=1e-8)
    scaler = torch.amp.GradScaler(dev.type, init_scale=a.init_scale, growth_interval=200, enabled=cuda); steps = math.ceil(a.epochs * (len(tr) // a.batch)); order = []
    for e in range(math.ceil(a.epochs)): o = list(range(len(tr))); random.Random(a.seed + e).shuffle(o); order += o[:len(tr) // a.batch * a.batch]
    evaluate(0); tot, t0 = 0, time.time()
    for i in range(steps):
        lr = a.lr * min(1, (i + 1) / a.warmup) * (.1 + .9 * .5 * (1 + math.cos(math.pi * i / steps)))
        for g in opt.param_groups: g["lr"] = lr
        for b in micro([tr[j] for j in order[i * a.batch:(i + 1) * a.batch]], a.micro_tokens): tot = tot + run(b, denom=a.batch, scaler=scaler)
        scaler.unscale_(opt); gn = torch.nn.utils.clip_grad_norm_(ps, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        if (i + 1) % 10 == 0 or i + 1 == steps:
            k = (i % 10 + 1) * a.batch; t = (tot / k).tolist(); tot = 0
            say({"step": i + 1, "of": steps, "loss": round(t[0], 4), "prefers_teacher": round(t[1], 3), "chosen_change": round(t[2], 3), "rejected_change": round(t[3], 3), "lr": round(lr, 9), "gnorm": round(float(gn), 2), "scale": scaler.get_scale(), "min": round((time.time() - t0) / 60, 1)})
        if (i + 1) % max(1, steps // 4) == 0: evaluate(i + 1)
    save(hf, a.init, os.path.join(a.out, "final"), True); print("DPO DONE", flush=True)


def check(a):
    """pair_step against a direct implementation with the transformers model (CPU, full precision)."""
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B"); hf = AutoModelForCausalLM.from_pretrained(a.init, dtype=torch.float32); model = Fast(hf, torch.device("cpu"), False); off = lambda: torch.autocast("cpu", enabled=False)
    R = [{"prompt": "پاکستان کا دارالحکومت کیا ہے؟", "chosen": "پاکستان کا دارالحکومت اسلام آباد ہے۔", "rejected": "کراچی"}, {"prompt": "سلام", "chosen": "وعلیکم السلام!", "rejected": "سلام سلام سلام سلام", "finished": False}]
    b = [rows_of(tok, r) for r in R]; ids, lab = pad(b); ref = torch.tensor([-30., -9., -31., -12.]); hf.zero_grad()
    s, loss, z, m = pair_step(model, off, ids, lab, ref, .1, .5, 2, torch.amp.GradScaler("cpu", enabled=False), chunk=5); g = {k: p.grad.clone() for k, p in hf.named_parameters()}; hf.zero_grad()
    lp = hf(ids).logits[:, :-1].float().log_softmax(-1); y = lab[:, 1:]; t = (lp.gather(-1, y.clamp(min=0)[..., None])[..., 0] * (y != -100)); s2 = t.sum(1); k = (y != -100).sum(1)
    l2 = (-F.logsigmoid(.1 * ((s2[:2] - s2[2:]) - (ref[:2] - ref[2:]))) - .5 * s2[:2] / k[:2]).sum(); (l2 / 2).backward()
    worst = max(((g[n] - p.grad).norm() / p.grad.norm()).item() for n, p in hf.named_parameters())
    print(f"log-probabilities {(s - s2).abs().max().item():.1e} | loss {loss.item():.6f} vs {l2.item():.6f} | worst relative gradient difference {worst:.1e}"); print("rejected answer without an end token:", repr(tok.decode([i for i, l in zip(*b[1][1]) if l != -100])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(required=True)
    g = sp.add_parser("gen"); g.set_defaults(fn=gen); g.add_argument("--model", required=True); g.add_argument("--data", required=True); g.add_argument("--out", required=True); g.add_argument("--n", type=int, default=4000); g.add_argument("--batch", type=int, default=192)
    g.add_argument("--temperature", type=float, default=.8); g.add_argument("--part", type=int, nargs=2, default=(0, 1), help="which part of how many, to split the work over GPUs"); g.add_argument("--seed", type=int, default=5)
    t = sp.add_parser("train"); t.set_defaults(fn=train); t.add_argument("--init", required=True); t.add_argument("--data", required=True); t.add_argument("--out", required=True); t.add_argument("--lr", type=float, default=5e-6); t.add_argument("--beta", type=float, default=.1)
    t.add_argument("--lam", type=float, default=.2, help="weight of the likelihood term"); t.add_argument("--epochs", type=float, default=1); t.add_argument("--batch", type=int, default=32, help="pairs per step"); t.add_argument("--micro-tokens", type=int, default=4096)
    t.add_argument("--warmup", type=int, default=10); t.add_argument("--seed", type=int, default=42); t.add_argument("--init-scale", type=float, default=2. ** 12); t.add_argument("--no-compile", action="store_true")
    c = sp.add_parser("check"); c.set_defaults(fn=check); c.add_argument("--init", required=True)
    a = ap.parse_args(); a.fn(a)
