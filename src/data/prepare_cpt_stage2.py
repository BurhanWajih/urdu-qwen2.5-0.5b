"""Data for the second stage of continued pretraining (docs/decisions.md D18): Urdu the first stage has not seen, plus English replay.

Stage 1 (prepare_cpt_mix.py, 60M tokens) took the first 42M Urdu tokens of our corpus in a fixed random order; about 180M are left.
This script repeats that order, skips what stage 1 used, drops short Wikipedia stubs ("X is a town in Y county"), and adds English from
FineWeb-Edu documents that stage 1 did not use. Validation blocks are the same as in stage 1, so the loss curves can be joined.

Usage: python src/data/prepare_cpt_stage2.py --urdu data/processed/urdu --out data/mixes/stage2 --total-tokens 100000000 --urdu-share 0.75
"""
import argparse
import json
import multiprocessing as mp
import os
import random

import numpy as np

SEED, SEQ, EOT = 42, 2048, 151643
MIN_WORDS = {"wikipedia": 150, "news_express": 60, "cc100": 80}
EN_HELD = 2500                  # FineWeb-Edu documents [0, 2500) are the English test and validation sets
TOK = None


def init():
    global TOK
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer
    TOK = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")


def enc(texts):
    return [np.array(e + [EOT], np.uint32) for e in TOK(texts, add_special_tokens=False)["input_ids"]]


def chunks(x, n=256):
    for i in range(0, len(x), n):
        yield x[i:i + n]


def take(pool, texts, budget):
    """Token ids of the documents in order until the budget is reached, and the number of documents used."""
    got, n, docs, group = [], 0, 0, 16 * 256
    for i in range(0, len(texts), group):
        for ids in pool.map(enc, list(chunks(texts[i:i + group], 64))):
            for a in ids:
                if n >= budget:
                    return np.concatenate(got)[:budget], docs
                got.append(a)
                n, docs = n + len(a), docs + 1
    return np.concatenate(got)[:budget] if got else np.zeros(0, np.uint32), docs


def pack(x):
    return x[:len(x) // SEQ * SEQ].reshape(-1, SEQ)


def english(n_docs):
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    out = []
    for i, r in enumerate(ds):
        out.append(r["text"])
        if len(out) >= n_docs:
            return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdu", required=True, help="folder with train.jsonl and val.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--total-tokens", type=int, default=100_000_000)
    ap.add_argument("--urdu-share", type=float, default=0.75)
    ap.add_argument("--stage1-urdu", type=int, default=42_000_000)
    ap.add_argument("--stage1-english", type=int, default=18_000_000)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    docs = [(d["src"], d["text"]) for d in map(json.loads, open(os.path.join(args.urdu, "train.jsonl"), encoding="utf-8"))]
    random.Random(SEED).shuffle(docs)                        # the same order as in stage 1 (a shuffle depends only on the length)
    pool = mp.get_context("spawn").Pool(args.workers, initializer=init)
    _, used = take(pool, [t for _, t in docs], args.stage1_urdu)
    rest = [t for s, t in docs[used:] if len(t.split()) >= MIN_WORDS.get(s, 80)]
    n_ur = int(args.total_tokens * args.urdu_share)
    ur, ur_docs = take(pool, rest, n_ur)
    print(f"stage 1 used {used} of {len(docs)} Urdu documents; stage 2 takes {ur_docs} of the {len(rest)} remaining long enough: {len(ur) / 1e6:.1f}M tokens", flush=True)

    n_en = args.total_tokens - n_ur
    en_docs = english(EN_HELD + (args.stage1_english + n_en) // 700)    # about 1,000 tokens per document; 700 leaves a margin
    val_en, train_en = en_docs[2000:EN_HELD], en_docs[EN_HELD:]
    _, en_used = take(pool, train_en, args.stage1_english)
    held = {t.strip() for t in en_docs[:EN_HELD]}
    en, en_n = take(pool, [t for t in train_en[en_used:] if t.strip() not in held], n_en)
    print(f"English: {len(en) / 1e6:.1f}M tokens from {en_n} documents after the {en_used} of stage 1", flush=True)

    blocks = np.concatenate([pack(ur), pack(en)])
    np.random.default_rng(SEED + 2).shuffle(blocks)
    blocks.tofile(os.path.join(args.out, "train.bin"))
    val_ur = [json.loads(l)["text"] for l in open(os.path.join(args.urdu, "val.jsonl"), encoding="utf-8")]
    for name, texts in (("urdu", val_ur), ("english", val_en)):
        pack(take(pool, texts, 1_000_000)[0]).tofile(os.path.join(args.out, f"val_{name}.bin"))
    stats = {"blocks": len(blocks), "seq_len": SEQ, "urdu_tokens": len(ur), "english_tokens": len(en), "urdu_docs": ur_docs, "english_docs": en_n,
             "stage1_urdu_docs_skipped": used, "stage1_english_docs_skipped": en_used, "min_words": MIN_WORDS, "seed": SEED + 2}
    json.dump(stats, open(os.path.join(args.out, "mix_stats.json"), "w"), indent=2)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
