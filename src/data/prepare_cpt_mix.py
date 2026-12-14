"""Phase 2 - Tokenise and pack one CPT data mix: --urdu-share of --total-tokens, the rest English replay.

Controlled design for the Q1 sweep:
  * each source is shuffled ONCE with a fixed seed; an arm takes a *prefix* of that order. So the 90% arm
    sees every Urdu doc the 70% arm sees, plus more, and arms differ only in proportion.
  * total tokens are identical across arms; Urdu repetition (epochs over the Urdu pool) is reported per arm,
    so the "more Urdu" vs "more epochs" confound is visible (with ~225M Urdu tokens available and budgets
    of tens of millions, every arm should see each Urdu doc at most once).
  * docs are joined with <|endoftext|> and packed into fixed seq_len blocks (no padding), then the
    blocks are shuffled so Urdu and English are interleaved throughout training.
Validation blocks (Urdu val + English val) are packed the same way, for the two loss curves.

Output dir: train.bin / val_urdu.bin / val_english.bin (uint32 token ids, length = n_blocks * seq_len)
            + mix_stats.json
Usage:
  python src/data/prepare_cpt_mix.py --urdu-share 0.7 --total-tokens 20000000 --out data/mixes/ur70_20M
"""
import argparse
import json
import os
import random

import numpy as np
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEED = 42


def read_texts(path):
    return [json.loads(l)["text"] for l in open(path, encoding="utf-8")]


def take_tokens(tok, texts, budget, eot, batch=256, cycle=True):
    """Tokenise docs in order until `budget` tokens; returns (ids, docs_used). With cycle=True docs are
    reused if the pool is exhausted (reported as epochs > 1); with cycle=False it stops at the end."""
    ids, used, i = [], 0, 0
    while len(ids) < budget and (cycle or i < len(texts)):
        chunk = [texts[(i + k) % len(texts)] for k in range(batch if cycle else min(batch, len(texts) - i))]
        for e in tok(chunk, add_special_tokens=False)["input_ids"]:
            ids.extend(e + [eot])
            used += 1
            if len(ids) >= budget:
                break
        i += batch
    return ids[:budget], used


def pack(ids, seq_len):
    n = len(ids) // seq_len
    return np.asarray(ids[:n * seq_len], dtype=np.uint32).reshape(n, seq_len)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdu-share", type=float, required=True)
    ap.add_argument("--total-tokens", type=int, required=True)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--urdu", default=os.path.join(ROOT, "data", "processed", "urdu"))
    ap.add_argument("--english", default=os.path.join(ROOT, "data", "processed", "english"))
    ap.add_argument("--val-tokens", type=int, default=1_000_000, help="per language")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    ur = read_texts(os.path.join(args.urdu, "train.jsonl"))
    en = read_texts(os.path.join(args.english, "en_replay.jsonl")) if args.urdu_share < 1 else []
    random.Random(SEED).shuffle(ur)
    random.Random(SEED + 1).shuffle(en)

    n_ur = int(round(args.total_tokens * args.urdu_share))
    n_en = args.total_tokens - n_ur
    ur_ids, ur_docs = take_tokens(tok, ur, n_ur, eot)
    en_ids, en_docs = take_tokens(tok, en, n_en, eot) if n_en else ([], 0)
    # pack each language separately (a block never mixes languages mid-sequence), then shuffle blocks
    blocks = np.concatenate([b for b in (pack(ur_ids, args.seq_len), pack(en_ids, args.seq_len)) if len(b)])
    lang = np.array([0] * (len(ur_ids) // args.seq_len) + [1] * (len(en_ids) // args.seq_len))
    perm = np.random.default_rng(SEED).permutation(len(blocks))
    blocks, lang = blocks[perm], lang[perm]

    os.makedirs(args.out, exist_ok=True)
    blocks.tofile(os.path.join(args.out, "train.bin"))
    np.save(os.path.join(args.out, "train_block_lang.npy"), lang)
    for name, path in [("val_urdu", os.path.join(args.urdu, "val.jsonl")),
                       ("val_english", os.path.join(args.english, "en_val.jsonl"))]:
        texts = read_texts(path)
        ids, _ = take_tokens(tok, texts, args.val_tokens, eot, cycle=False)
        pack(ids, args.seq_len).tofile(os.path.join(args.out, f"{name}.bin"))

    stats = {"urdu_share": args.urdu_share, "total_tokens": args.total_tokens, "seq_len": args.seq_len,
             "blocks": int(len(blocks)), "urdu_blocks": int((lang == 0).sum()), "english_blocks": int((lang == 1).sum()),
             "urdu_tokens": len(ur_ids), "english_tokens": len(en_ids),
             "urdu_docs_used": ur_docs, "urdu_pool_docs": len(ur),
             "urdu_epochs": round(ur_docs / len(ur), 3) if ur else 0,
             "english_docs_used": en_docs, "english_pool_docs": len(en),
             "english_epochs": round(en_docs / len(en), 3) if en else 0, "seed": SEED}
    json.dump(stats, open(os.path.join(args.out, "mix_stats.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
