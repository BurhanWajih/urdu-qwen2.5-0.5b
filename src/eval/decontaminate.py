"""Contamination check: 13-gram overlap between Urdu evaluation sets and the training data.

For each eval set we report the share of eval items with ANY 13-gram (whitespace words, after the project's
normalize()) that also appears in the training text, and the share of all eval 13-grams found. Items with
hits are listed in the output so they can be removed or reported. (13-grams: as in GPT-3's analysis;
short FLORES sentences have only ~10-20 of them.)

Eval sets: FLORES-200 devtest (ur side), Belebele urd_Arab passages + questions, XL-Sum Urdu test,
held-out news. Training: CPT train.jsonl (+ SFT train if present).
Usage: python src/eval/decontaminate.py --out results/phase1/contamination.json
"""
import argparse
import json
import os
import sys
import hashlib
from collections import defaultdict

import pandas as pd
from huggingface_hub import hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src", "data"))
from normalize import normalize  # noqa: E402

N = 13


def grams(text):
    w = normalize(text).split()
    # 64-bit hashes: with 32-bit crc32, 72M training grams x 4.5M eval grams gave ~1.5% false hits
    return {int.from_bytes(hashlib.blake2b(" ".join(w[i:i + N]).encode("utf-8"), digest_size=8).digest(), "little")
            for i in range(len(w) - N + 1)}


def eval_sets():
    sets = {}
    p = hf_hub_download("haoranxu/FLORES-200", "en-ur/test-00000-of-00001.parquet", repo_type="dataset")
    sets["flores_ur"] = [r["en-ur"]["ur"] for r in pd.read_parquet(p).to_dict("records")]
    p = hf_hub_download("facebook/belebele", "data/urd_Arab.jsonl", repo_type="dataset")
    bb = [json.loads(l) for l in open(p, encoding="utf-8")]
    sets["belebele_passages"] = sorted({r["flores_passage"] for r in bb})
    xl = os.path.join(ROOT, "data", "eval", "xlsum_urdu_test.jsonl")
    if os.path.exists(xl):
        sets["xlsum_test"] = [json.loads(l)["text"] for l in open(xl, encoding="utf-8")]
    sets["heldout_news"] = [json.loads(l)["text"] for l in
                            open(os.path.join(ROOT, "data", "processed", "urdu", "heldout_news.jsonl"), encoding="utf-8")]
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=[os.path.join(ROOT, "data", "processed", "urdu", "train.jsonl")])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "phase1", "contamination.json"))
    args = ap.parse_args()
    sets = eval_sets()
    index = defaultdict(set)                      # gram -> {(set, item)}
    for name, items in sets.items():
        for i, t in enumerate(items):
            for g in grams(t):
                index[g].add((name, i))
    found = set()
    for path in args.train:
        for line in open(path, encoding="utf-8"):
            d = json.loads(line)
            text = d["text"] if "text" in d else " ".join(m["content"] for m in d["messages"])
            for g in grams(text):
                if g in index:
                    found.add(g)
    report = {}
    for name, items in sets.items():
        hits_items, total_g, hit_g = set(), 0, 0
        for i, t in enumerate(items):
            g = grams(t)
            total_g += len(g)
            h = g & found
            hit_g += len(h)
            if h:
                hits_items.add(i)
        report[name] = {"items": len(items), "items_with_13gram_hit": len(hits_items),
                        "item_hit_rate": round(len(hits_items) / max(1, len(items)), 4),
                        "gram_hit_rate": round(hit_g / max(1, total_g), 5),
                        "examples": [items[i][:200] for i in sorted(hits_items)[:5]],
                        "hit_item_ids": sorted(hits_items)}
        print(name, {k: v for k, v in report[name].items() if k not in ("examples", "hit_item_ids")}, flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"n": N, "train": args.train, "sets": report}, open(args.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
