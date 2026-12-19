"""Phase 1.4 - Build the bilingual SFT set (chat 'messages' format), every row tagged with its provenance.

Sources (v1):
  ur  large-traversaal/urdu-instruct   8,000, stratified by category    synthetic, written in Urdu (CC-BY-SA-4.0)
  ur  CohereLabs/aya_dataset (Urdu)    all 654                         human-annotated, partly translated
  ur  XL-Sum Urdu *train* split        1,500 article -> summary        native BBC Urdu, task-derived
  ur  data/sft/seed_native.jsonl       hand-written by the group       human, native (upsampled x2)
  en  HuggingFaceTB/smoltalk           3k magpie-ultra + 2k everyday-conversations + 1k summarize (<= 4,000 chars)

Also writes audit sheets: 200 random rows per Urdu source as CSV for the native-speaker audit
(data/sft/audit/<source>.csv with empty columns: fluent?, translationese?, correct?, notes).
Rows whose prompt or answer matches a judge prompt or an XL-Sum test summary, or that share a 13-gram with an XL-Sum
test article, are dropped here. Overlap with FLORES, Belebele and held-out news is measured by src/eval/decontaminate.py --train data/sft/sft_train.jsonl.

Usage: python src/data/build_sft_data.py --out data/sft
"""
import argparse
import csv
import io
import json
import os
import random
import re
import sys
import tarfile
import urllib.request
from collections import Counter, defaultdict

from datasets import load_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src", "eval"))
SEED = 42
MAX_EN_CHARS = 4000
XLSUM_URL = "https://huggingface.co/datasets/csebuetnlp/xlsum/resolve/main/data/urdu_XLSum_v2.0.tar.bz2"


def norm_key(s):
    return re.sub(r"\W+", "", s.lower())[:200]


def single(user, assistant, lang, source, provenance, category=""):
    return {"messages": [{"role": "user", "content": user.strip()}, {"role": "assistant", "content": assistant.strip()}],
            "lang": lang, "source": source, "provenance": provenance, "category": category}


def urdu_instruct(n, rng):
    rows = list(load_dataset("large-traversaal/urdu-instruct", split="train"))
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    per = n // len(by_cat)
    out = []
    for cat, rs in sorted(by_cat.items()):
        rng.shuffle(rs)
        out += [single(r["instruction"], r["output"], "ur", "urdu-instruct", "synthetic-urdu", cat) for r in rs[:per]]
    return out


def aya_urdu():
    ds = load_dataset("CohereLabs/aya_dataset", split="train")
    return [single(r["inputs"], r["targets"], "ur", "aya", "human-partly-translated")
            for r in ds if r["language"] == "Urdu"]


def xlsum_train(n, rng):
    raw = urllib.request.urlopen(XLSUM_URL).read()
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:bz2") as tf:
        member = next(m for m in tf.getmembers() if m.name.endswith("_train.jsonl"))
        rows = [json.loads(l) for l in tf.extractfile(member).read().decode("utf-8").splitlines()]
    rng.shuffle(rows)
    out = []
    for r in rows[:n]:
        article = " ".join(r["text"].split()[:500])
        out.append(single(f"درج ذیل خبر کا ایک جملے میں خلاصہ لکھیں۔\n\n{article}", r["summary"], "ur", "xlsum-train",
                          "native-task-derived", "summarization"))
    return out


def seed_native(path):
    if not os.path.exists(path):
        print(f"[warn] {path} not found - the hand-written native seed set is missing")
        return []
    out = []
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        # provenance follows the author field: Claude-drafted rows stay labelled as such even after review
        prov = "claude-draft" if r.get("author", "") == "claude-draft" else "human-native"
        out.append(single(r["instruction"], r["response"], r["lang"], "seed-native", prov, r.get("category", "")))
    return out


def smoltalk(rng):
    out = []
    for cfg, n in [("smol-magpie-ultra", 3000), ("everyday-conversations", 2000), ("smol-summarize", 1000)]:
        ds = load_dataset("HuggingFaceTB/smoltalk", cfg, split="train").shuffle(seed=SEED)
        rows = []
        for r in ds:                        # first n rows short enough (~900 tokens): magpie averages ~1,470 tokens,
            if sum(len(m["content"]) for m in r["messages"]) <= MAX_EN_CHARS:   # which made SFT 70% English by tokens
                rows.append(r)
            if len(rows) == n:
                break
        for r in rows:
            msgs = [m for m in r["messages"] if m["role"] in ("user", "assistant")]
            if msgs and msgs[0]["role"] == "user" and msgs[-1]["role"] == "assistant":
                out.append({"messages": msgs, "lang": "en", "source": f"smoltalk/{cfg}", "provenance": "english",
                            "category": cfg})
    return out


def eval_overlap():
    """Judge prompts and XL-Sum test summaries (normalised keys), and 13-grams of the XL-Sum test articles."""
    from decontaminate import grams
    from xlsum import load_test                          # downloads the test set if it is not cached yet
    with open(os.path.join(ROOT, "data", "eval", "judge_prompts.jsonl"), encoding="utf-8") as f:
        keys = {norm_key(json.loads(l)["prompt"]) for l in f}
    test = load_test()
    keys |= {norm_key(r["summary"]) for r in test}
    return keys, set().union(*(grams(r["text"]) for r in test)), grams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "sft"))
    ap.add_argument("--val-frac", type=float, default=0.02)
    args = ap.parse_args()
    rng = random.Random(SEED)
    seed = seed_native(os.path.join(args.out, "seed_native.jsonl"))
    parts = {"urdu-instruct": urdu_instruct(8000, rng), "aya": aya_urdu(), "xlsum-train": xlsum_train(1500, rng),
             "seed-native": seed * 2, "smoltalk": smoltalk(rng)}

    # audit sheets (before decontamination, so the audit reflects the source as published)
    audit_dir = os.path.join(args.out, "audit")
    os.makedirs(audit_dir, exist_ok=True)
    for name in ("urdu-instruct", "aya"):
        sample = rng.sample(parts[name], min(200, len(parts[name])))
        path = os.path.join(audit_dir, f"{name}.csv")
        if os.path.exists(path):                # may already be filled in by hand: never overwrite it
            continue
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["row", "instruction", "response", "fluent (1-5)", "translationese (y/n)",
                        "factually correct (y/n/na)", "notes"])
            for i, r in enumerate(sample):
                w.writerow([i, r["messages"][0]["content"], r["messages"][1]["content"], "", "", "", ""])

    banned, test_grams, grams = eval_overlap()
    rows, dropped = [], Counter()
    seen = set()
    for name, rs in parts.items():
        for r in rs:
            # all user turns, not just the first: multi-turn chats nearly all open with "Hi"
            k = norm_key(" ".join(m["content"] for m in r["messages"] if m["role"] == "user"))
            if k in banned or norm_key(r["messages"][-1]["content"]) in banned:
                dropped[f"{name}:eval_overlap"] += 1
                continue
            if r["lang"] == "ur" and any(grams(m["content"]) & test_grams for m in r["messages"]):
                dropped[f"{name}:xlsum_test_13gram"] += 1
                continue
            if k in seen and name != "seed-native":
                dropped[f"{name}:duplicate_prompt"] += 1
                continue
            seen.add(k)
            rows.append(r)
    rng.shuffle(rows)
    n_val = int(len(rows) * args.val_frac)
    splits = {"val": rows[:n_val], "train": rows[n_val:]}
    for s, rs in splits.items():
        with open(os.path.join(args.out, f"sft_{s}.jsonl"), "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"rows": {s: len(rs) for s, rs in splits.items()},
             "by_source": dict(Counter(r["source"] for r in rows)),
             "by_lang": dict(Counter(r["lang"] for r in rows)),
             "by_provenance": dict(Counter(r["provenance"] for r in rows)),
             "dropped": dict(dropped), "seed_native_rows": len(seed)}
    json.dump(stats, open(os.path.join(args.out, "sft_stats.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
