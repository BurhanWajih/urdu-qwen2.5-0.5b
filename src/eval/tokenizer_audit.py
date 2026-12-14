"""Phase 0.1 - Tokenizer audit: how efficiently does Qwen2.5's tokenizer encode Urdu vs English?

Metrics per language (computed on the same documents for every tokenizer):
  tokens_per_word   whitespace words; the usual "fertility"
  tokens_per_char   Unicode characters
  bytes_per_token   UTF-8 bytes; higher = better compression
  single_token_word share of word types (frequency-weighted) encoded as ONE token
  partial_char_tok  share of tokens that are not valid UTF-8 on their own, i.e. pieces of a
                    character. High values mean the tokenizer falls back to bytes for this script.
  words_per_1k_ctx  how many words fit in a 1,024-token window (effective context)

Usage:
  python src/eval/tokenizer_audit.py --urdu ../Assignment/Assignment1LLM/data/test.txt \
      --n-docs 2000 --out results/phase0/tokenizer_audit.json
"""
import argparse
import json
import os
import random
import sys
from collections import Counter

from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EOT = "<|endoftext|>"


def load_urdu(path, n, seed):
    with open(path, encoding="utf-8") as f:
        docs = [d.strip() for d in f.read().split(EOT) if d.strip()]
    random.Random(seed).shuffle(docs)
    return docs[:n]


def load_english(n):
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    out = []
    for row in ds:
        out.append(row["text"].strip())
        if len(out) >= n:
            break
    return out


def audit(name, encode, decode_one, docs):
    n_tok = n_words = n_chars = n_bytes = partial = 0
    word_single = word_total = 0
    word_cache = {}
    for d in docs:
        ids = encode(d)
        n_tok += len(ids)
        n_words += len(d.split())
        n_chars += len(d)
        n_bytes += len(d.encode("utf-8"))
        for i in ids:
            if "�" in decode_one(i):
                partial += 1
    # word-level: encode each word with a leading space (as it appears mid-sentence)
    wc = Counter(w for d in docs for w in d.split())
    for w, c in wc.items():
        if w not in word_cache:
            word_cache[w] = len(encode(" " + w))
        word_total += c
        if word_cache[w] == 1:
            word_single += c
    return {
        "tokenizer": name,
        "docs": len(docs),
        "tokens": n_tok,
        "tokens_per_word": round(n_tok / n_words, 3),
        "tokens_per_char": round(n_tok / n_chars, 3),
        "bytes_per_token": round(n_bytes / n_tok, 3),
        "single_token_word_share": round(word_single / word_total, 3),
        "partial_char_token_share": round(partial / n_tok, 3),
        "words_per_1k_ctx": round(1024 * n_words / n_tok, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdu", required=True)
    ap.add_argument("--n-docs", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--a1-tokenizer", default=os.path.join(ROOT, "..", "Assignment", "Assignment1LLM"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "phase0", "tokenizer_audit.json"))
    args = ap.parse_args()

    urdu = load_urdu(args.urdu, args.n_docs, args.seed)
    english = load_english(args.n_docs)

    qwen = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    q_enc = lambda s: qwen.encode(s, add_special_tokens=False)
    q_dec = lambda i: qwen.decode([i])

    results = {"qwen2.5": {"urdu": audit("qwen2.5", q_enc, q_dec, urdu),
                           "english": audit("qwen2.5", q_enc, q_dec, english)},
               "vocab_size_qwen": len(qwen)}

    # Reference: the group's own 50k Urdu BPE from Assignment 1 (Urdu only; trained on Urdu)
    a1 = os.path.abspath(args.a1_tokenizer)
    if os.path.exists(os.path.join(a1, "bpe.py")):
        sys.path.insert(0, a1)
        from bpe import BPETokenizer
        from normalize import normalize
        tok = BPETokenizer.load(os.path.join(a1, "tokenizer", "urdu_bpe_50k.json"))
        results["a1_urdu_bpe_50k"] = {"urdu": audit(
            "a1_urdu_bpe_50k", lambda s: tok.encode(normalize(s)), lambda i: tok.decode([i]), urdu)}

    u, e = results["qwen2.5"]["urdu"], results["qwen2.5"]["english"]
    results["urdu_to_english_fertility_ratio"] = round(u["tokens_per_word"] / e["tokens_per_word"], 2)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
