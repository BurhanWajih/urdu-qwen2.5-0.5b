"""English-Urdu sentences translated by people, for the fine-tuning set v3 (docs/decisions.md D18): TED talks, Global Voices and Tatoeba,
as prepared by sentence-transformers on the Hugging Face Hub. Keeps complete sentences whose two sides mean the same according to LaBSE
(subtitles are often only loosely aligned).

Usage: python src/data/human_pairs.py [--min .8]   -> data/human_pairs.jsonl, best first      (runs on the CPU in a few minutes)
"""
import argparse, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from build_sft_data import ROOT, norm_key            # noqa: E402
from build_sft_v3 import clean, pair_ok              # noqa: E402


def candidates():
    from datasets import load_dataset
    out, seen = [], set()
    for name in ("global-voices", "tatoeba", "talks"):
        n = len(out)
        for r in load_dataset("sentence-transformers/parallel-sentences-" + name, "en-ur", split="train"):
            en, ur = " ".join(r["english"].split()), clean(" ".join(r["non_english"].split())); k = norm_key(en)
            if (k in seen or not pair_ok(en, ur) or re.search(r"https?:|www\.|[@#()\[\]{}|~♫]|--|Global Voices|گلوبل وائس", en + ur) or len(en.split()) < 4
                    or not en[0].isupper() or en[-1] not in ".?!\"”" or ur[-1] not in "۔؟!.?\"”“"): continue
            seen.add(k); out.append({"en": en, "ur": ur, "from": name})
        print(name, len(out) - n, "candidates", flush=True)
    return out


def labse(texts, tok, model, bs=64):
    import torch
    order, out = sorted(range(len(texts)), key=lambda i: len(texts[i])), [None] * len(texts)
    for i in range(0, len(order), bs):
        b = order[i:i + bs]
        with torch.no_grad(): v = torch.nn.functional.normalize(model(**tok([texts[j] for j in b], padding=True, truncation=True, max_length=96, return_tensors="pt")).pooler_output, dim=-1)
        for j, x in zip(b, v): out[j] = x
    return torch.stack(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--min", type=float, default=.8); ap.add_argument("--threads", type=int, default=2); a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer, BertModel
    torch.set_num_threads(a.threads)
    rows = candidates()
    tok, model = AutoTokenizer.from_pretrained("setu4993/LaBSE"), BertModel.from_pretrained("setu4993/LaBSE").eval()
    s = (labse([r["en"] for r in rows], tok, model) * labse([r["ur"] for r in rows], tok, model)).sum(-1).tolist()
    for r, x in zip(rows, s): r["labse"] = round(x, 3)
    rows.sort(key=lambda r: -r["labse"])
    print("LaBSE at 10/25/50/75/90% of the pairs:", [rows[int(len(rows) * q)]["labse"] for q in (.1, .25, .5, .75, .9)])
    keep = [r for r in rows if r["labse"] >= a.min]
    with open(os.path.join(ROOT, "data", "human_pairs.jsonl"), "w", encoding="utf-8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in keep)
    print(len(keep), "of", len(rows), "pairs kept")
    for q in (a.min, .75, .7, .6):
        for r in [r for r in rows if r["labse"] <= q + .01][:3]: print(r["labse"], "|", r["en"][:130], "|", r["ur"][:130])
