"""Phase 0.2 - Bits-per-byte (BPB) of a causal LM on held-out documents, with bootstrap CIs.

BPB = sum over tokens of -log2 p(token | context)  /  UTF-8 bytes of the text.
Unlike token-level perplexity it does not depend on the tokenizer, so it can be compared across
Urdu vs English, and across models with different vocabularies (e.g. after vocab extension).
Perplexity per token is also reported for the brief's "PPL before/after CPT" requirement.

Each document is scored independently: "<|endoftext|>" + text, long docs in sliding windows
(max_len, stride) so every token is scored once with up to max_len - stride tokens of context.

Usage:
  python src/eval/bpb.py --model Qwen/Qwen2.5-0.5B --data data/eval/en_fineweb_edu_eval.jsonl \
      --max-tokens 200000 --out results/phase0/bpb/base__en.json
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick_device():
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    if torch.backends.mps.is_available():
        return "mps", torch.float32   # fp16 on MPS gives noticeably noisier log-probs
    return "cpu", torch.float32


def load_docs(path, max_tokens, tok, seed=0):
    docs = [json.loads(l)["text"] for l in open(path, encoding="utf-8")]
    random.Random(seed).shuffle(docs)           # fixed order -> same docs for every model
    out, n = [], 0
    for d in docs:
        ids = tok.encode(d, add_special_tokens=False)
        out.append((d, ids))
        n += len(ids)
        if max_tokens and n >= max_tokens:
            break
    return out


@torch.no_grad()
def doc_nll(model, ids, prefix_id, device, max_len, stride):
    """Total NLL (nats) of ids given a prefix token, scoring each token exactly once."""
    ids = [prefix_id] + ids
    total, start, n_scored = 0.0, 0, 0
    n = len(ids)
    scored_upto = 1                                 # position of first token still to score
    while scored_upto < n:
        end = min(start + max_len, n)
        x = torch.tensor([ids[start:end]], device=device)
        logits = model(x).logits.float()
        logp = torch.log_softmax(logits[0, :-1], dim=-1)
        tgt = x[0, 1:]
        tok_lp = logp.gather(1, tgt[:, None])[:, 0]
        first = scored_upto - start - 1             # index into tok_lp of first unscored target
        total += -tok_lp[first:].sum().item()
        n_scored += len(tok_lp) - first
        scored_upto = end
        if end == n:
            break
        start = end - (max_len - stride)
    assert n_scored == n - 1, (n_scored, n)
    return total


def bootstrap_ci(bits, nbytes, ntoks, iters=2000, seed=0):
    rng = np.random.default_rng(seed)
    bits, nbytes = np.asarray(bits), np.asarray(nbytes)
    idx = rng.integers(0, len(bits), size=(iters, len(bits)))
    samples = bits[idx].sum(1) / nbytes[idx].sum(1)
    return [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="jsonl with a 'text' field")
    ap.add_argument("--max-tokens", type=int, default=200000, help="stop adding docs after this many tokens")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=512)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device, dtype = pick_device()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    prefix = tok.convert_tokens_to_ids("<|endoftext|>")
    docs = load_docs(args.data, args.max_tokens, tok)

    t0 = time.time()
    per_doc = []
    for text, ids in docs:
        if not ids:
            continue
        nll = doc_nll(model, ids, prefix, device, args.max_len, args.stride)
        per_doc.append({"bits": nll / math.log(2), "bytes": len(text.encode("utf-8")), "tokens": len(ids)})
    bits = [d["bits"] for d in per_doc]
    nb = [d["bytes"] for d in per_doc]
    nt = [d["tokens"] for d in per_doc]
    res = {
        "model": args.model, "data": args.data, "device": device, "dtype": str(dtype),
        "docs": len(per_doc), "tokens": sum(nt), "bytes": sum(nb),
        "bpb": sum(bits) / sum(nb), "bpb_95ci": bootstrap_ci(bits, nb, nt),
        "token_ppl": math.exp(sum(bits) * math.log(2) / sum(nt)),
        "max_len": args.max_len, "stride": args.stride, "seconds": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res | {"per_doc": per_doc}, f, indent=1)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
