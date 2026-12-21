"""Where did pretraining help, and what was forgotten? Bits per byte of each model on the test texts, grouped by how often a word occurs in our pretraining text (docs/decisions.md D20).

Urdu words are counted in the corpus (train.jsonl), English words in the English replay blocks of stages 2 and 3. Tokens are scored as in bpb.py (same windows, every token
once) and belong to the word their first character is in; spaces and punctuation next to a word count with it.

Usage: python src/eval/token_loss.py --corpus /vol/corpus/urdu/train.jsonl --mixes /vol/mixes/stage2 /vol/mixes/stage3 --models base=Qwen/Qwen2.5-0.5B ... -> results/token_loss.json"""
import argparse, json, math, os, re, sys
from collections import Counter
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE)
from bpb import load_docs, pick_device                                   # noqa: E402

WORD, BINS = re.compile(r"\w+"), [(0, 0, "never"), (1, 99, "1-99"), (100, 9_999, "100-9,999"), (10_000, 10 ** 12, "10,000+")]
SETS = {"urdu_news": "data/processed/urdu/heldout_news_clean.jsonl", "english": "data/eval/en_fineweb_edu_eval.jsonl"}


@torch.no_grad()
def token_bits(model, ids, prefix, device, max_len=1024, stride=512):
    ids, out, start, done = [prefix] + ids, [], 0, 1
    while done < len(ids):
        end = min(start + max_len, len(ids)); x = torch.tensor([ids[start:end]], device=device)
        lp = torch.log_softmax(model(x).logits[0, :-1].float(), -1).gather(1, x[0, 1:, None])[:, 0]
        out += (-lp[done - start - 1:] / math.log(2)).tolist(); done = end; start = end - (max_len - stride)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--corpus", required=True); ap.add_argument("--mixes", nargs="+", required=True); ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--max-tokens", type=int, default=150_000); a = ap.parse_args(); tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    docs = {k: load_docs(os.path.join(ROOT, p), a.max_tokens, tok) for k, p in SETS.items()}
    need = {k: {w.lower() for t, _ in d for w in WORD.findall(t)} for k, d in docs.items()}; freq = {k: Counter() for k in SETS}
    for l in open(a.corpus, encoding="utf-8"): freq["urdu_news"].update(w for w in WORD.findall(json.loads(l)["text"].lower()) if w in need["urdu_news"])
    for m in a.mixes:
        x = np.memmap(os.path.join(m, "train.bin"), dtype=np.uint32, mode="r").reshape(-1, 2048)
        for i in range(0, len(x), 1000):
            for t in tok.batch_decode(x[i:i + 1000]):
                if len(re.findall(r"[A-Za-z]", t)) > len(t) / 2: freq["english"].update(w for w in WORD.findall(t.lower()) if w in need["english"])
    path = os.path.join(ROOT, "results", "token_loss.json"); out = json.load(open(path)) if os.path.exists(path) else {}      # models can be added later
    assert not out or out["max_tokens"] == a.max_tokens; out |= {"bins": [b[2] for b in BINS], "max_tokens": a.max_tokens}; device, dtype = pick_device(); prefix = tok.convert_tokens_to_ids("<|endoftext|>")
    for spec in a.models:
        name, src = spec.split("=", 1); model = AutoModelForCausalLM.from_pretrained(src, dtype=dtype).to(device).eval(); out[name] = {}
        for k, ds in docs.items():
            bits, size, words = np.zeros(len(BINS)), np.zeros(len(BINS)), np.zeros(len(BINS), int)
            for text, ids in ds:
                enc = tok(text, add_special_tokens=False, return_offsets_mapping=True); assert enc["input_ids"] == ids
                spans = [m.span() for m in WORD.finditer(text)]
                if not spans: continue
                which = np.zeros(len(text) + 1, int); prev = 0          # character -> bin: a word's stretch runs from the end of the word before it to its own end
                for s, e in spans:
                    n = freq[k][text[s:e].lower()]; b = next(i for i, (lo, hi, _) in enumerate(BINS) if lo <= n <= hi); which[prev:e] = b; size[b] += len(text[prev:e].encode()); words[b] += 1; prev = e
                which[prev:] = b; size[b] += len(text[prev:].encode())
                for (s, _), v in zip(enc["offset_mapping"], token_bits(model, ids, prefix, device)): bits[which[min(s + (text[s:s + 1] == " "), len(text))]] += v
            out[name][k] = {"bpb": round(bits.sum() / size.sum(), 4), "by_frequency": [round(x, 4) if n else None for x, n in zip(bits / np.maximum(size, 1), size)], "words": words.tolist(),
                            "share_of_bytes": np.round(size / size.sum(), 3).tolist(), "share_of_bits": np.round(bits / bits.sum(), 3).tolist()}
            print(name, k, out[name][k], flush=True)
        del model; torch.cuda.empty_cache()
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
