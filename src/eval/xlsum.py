"""XL-Sum Urdu (BBC Urdu) one-sentence summarisation: ROUGE-1/2/L and chrF on a fixed test sample.

The standard `rouge_score` package deletes non-Latin characters, which gives Urdu a score of ~0. We
therefore compute ROUGE on whitespace tokens after the project's Urdu normalize() (the same idea as the
XL-Sum authors' multilingual ROUGE, without their stemmer), and add chrF, which needs no tokenisation.

Contamination: 630 of 8,458 test articles share a 13-gram with the CPT corpus (CC-100's 2018 crawl
contains BBC Urdu text); they are excluded automatically using results/phase1/contamination.json.

Usage: python src/eval/xlsum.py --model Qwen/Qwen2.5-0.5B-Instruct --mode chat --out results/eval/instruct
"""
import argparse
import io
import json
import os
import random
import sys
import tarfile
import urllib.request
from collections import Counter

import sacrebleu

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src", "data"))
from gen_utils import chat_prompt, generate, load, save_jsonl  # noqa: E402
from normalize import normalize  # noqa: E402

URL = "https://huggingface.co/datasets/csebuetnlp/xlsum/resolve/main/data/urdu_XLSum_v2.0.tar.bz2"
CACHE = os.path.join(ROOT, "data", "eval", "xlsum_urdu_test.jsonl")
MAX_ARTICLE_WORDS = 500


def load_test():
    if not os.path.exists(CACHE):
        raw = urllib.request.urlopen(URL).read()
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:bz2") as tf:
            member = next(m for m in tf.getmembers() if m.name.endswith("_test.jsonl"))
            data = tf.extractfile(member).read().decode("utf-8")
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        open(CACHE, "w", encoding="utf-8").write(data)
    return [json.loads(l) for l in open(CACHE, encoding="utf-8")]


def ngrams(toks, n):
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def rouge_n(h, r, n):
    hc, rc = ngrams(h, n), ngrams(r, n)
    overlap = sum((hc & rc).values())
    if not hc or not rc or not overlap:
        return 0.0
    p, rec = overlap / sum(hc.values()), overlap / sum(rc.values())
    return 2 * p * rec / (p + rec)


def rouge_l(h, r):
    if not h or not r:
        return 0.0
    dp = [0] * (len(r) + 1)
    for x in h:
        prev = 0
        for j, y in enumerate(r, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    lcs = dp[-1]
    if not lcs:
        return 0.0
    p, rec = lcs / len(h), lcs / len(r)
    return 2 * p * rec / (p + rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["chat", "base"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    data = load_test()
    cont = os.path.join(ROOT, "results", "phase1", "contamination.json")
    if os.path.exists(cont):                      # drop test articles sharing a 13-gram with CPT training data
        bad = set(json.load(open(cont))["sets"].get("xlsum_test", {}).get("hit_item_ids", []))
        data = [d for i, d in enumerate(data) if i not in bad]
    else:                                         # never score a contaminated sample silently
        sys.exit("results/phase1/contamination.json missing: it comes with the corpus archive (or run src/eval/decontaminate.py)")
    random.Random(0).shuffle(data)
    data = data[:args.n]
    tok, model, device = load(args.model)
    prompts = []
    for d in data:
        article = " ".join(d["text"].split()[:MAX_ARTICLE_WORDS])
        if args.mode == "chat":
            prompts.append(chat_prompt(tok, f"درج ذیل خبر کا ایک جملے میں خلاصہ لکھیں۔\n\n{article}"))
        else:
            prompts.append(f"خبر: {article}\n\nایک جملے میں خلاصہ:")
    outs = generate(tok, model, device, prompts, args.mode, max_new_tokens=120, batch_size=args.batch_size)
    hyps = [o["output"].split("\n")[0] for o in outs]
    refs = [d["summary"] for d in data]
    H = [normalize(h).split() for h in hyps]
    R = [normalize(r).split() for r in refs]
    k = len(H)
    res = {"model": args.model, "mode": args.mode, "n": k,
           "rouge1": round(100 * sum(rouge_n(h, r, 1) for h, r in zip(H, R)) / k, 2),
           "rouge2": round(100 * sum(rouge_n(h, r, 2) for h, r in zip(H, R)) / k, 2),
           "rougeL": round(100 * sum(rouge_l(h, r) for h, r in zip(H, R)) / k, 2),
           "chrf": round(sacrebleu.corpus_chrf(hyps, [refs]).score, 2),
           "hit_max_tokens": sum(o["hit_max_tokens"] for o in outs)}
    save_jsonl(os.path.join(args.out, "xlsum_ur.jsonl"),
               [{"id": d["id"], "ref": r, "hyp": h} for d, r, h in zip(data, refs, hyps)])
    with open(os.path.join(args.out, "xlsum_summary.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(res)


if __name__ == "__main__":
    main()
