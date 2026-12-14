"""Phase 1.3 - English replay buffer from FineWeb-Edu (sample-10BT), never overlapping the English eval set.

Stream layout (deterministic, same on every machine):
  docs [0, 2000)        en_fineweb_edu_eval.jsonl  (final BPB / forgetting; written by make_english_eval.py)
  docs [2000, 2500)     en_val.jsonl               (loss curves during CPT; checkpoint selection)
  docs [2500, ...)      en_replay.jsonl            (training), until --tokens Qwen tokens

Exact-duplicate texts of eval/val docs are skipped as a guard (FineWeb is already deduplicated).
Usage: python src/data/build_english_replay.py --tokens 60000000
"""
import argparse
import hashlib
import json
import os

from datasets import load_dataset
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EVAL_N, VAL_N = 2000, 500


def h(t):
    return hashlib.blake2b(t.strip().encode("utf-8"), digest_size=16).digest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=60_000_000)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "data", "processed", "english"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    held = set()
    val_f = open(os.path.join(args.out_dir, "en_val.jsonl"), "w", encoding="utf-8")
    tr_f = open(os.path.join(args.out_dir, "en_replay.jsonl"), "w", encoding="utf-8")
    n_tok = n_docs = skipped = 0
    for i, row in enumerate(ds):
        text = row["text"]
        if i < EVAL_N:
            held.add(h(text))
            continue
        rec = json.dumps({"id": row["id"], "src": "fineweb-edu", "text": text}, ensure_ascii=False) + "\n"
        if i < EVAL_N + VAL_N:
            held.add(h(text))
            val_f.write(rec)
            continue
        if h(text) in held:
            skipped += 1
            continue
        tr_f.write(rec)
        n_docs += 1
        n_tok += len(tok.encode(text, add_special_tokens=False)) + 1
        if n_docs % 20000 == 0:
            print(f"{n_docs} docs, {n_tok / 1e6:.1f}M tokens", flush=True)
        if n_tok >= args.tokens:
            break
    val_f.close()
    tr_f.close()
    stats = {"replay_docs": n_docs, "replay_tokens": n_tok, "skipped_dupes_of_eval": skipped,
             "eval_docs": EVAL_N, "val_docs": VAL_N, "source": "HuggingFaceFW/fineweb-edu sample-10BT"}
    json.dump(stats, open(os.path.join(args.out_dir, "replay_stats.json"), "w"), indent=2)
    print(stats, flush=True)
    os._exit(0)   # datasets streaming threads can keep the process alive


if __name__ == "__main__":
    main()
