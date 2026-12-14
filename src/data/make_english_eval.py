"""English held-out set for BPB / forgetting: the first N docs of FineWeb-Edu sample-10BT.

The replay-buffer builder (build_english_replay.py) skips every id listed here, so the English
eval text is never trained on. Usage: python src/data/make_english_eval.py --n 2000
"""
import argparse
import json
import os

from datasets import load_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--out", default=os.path.join(ROOT, "data", "eval", "en_fineweb_edu_eval.jsonl"))
args = ap.parse_args()
ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(args.out, "w", encoding="utf-8") as f:
    for i, row in enumerate(ds):
        if i >= args.n:
            break
        f.write(json.dumps({"id": row["id"], "src": "fineweb-edu", "text": row["text"]}, ensure_ascii=False) + "\n")
print("wrote", args.out, flush=True)
os._exit(0)  # datasets streaming threads can keep the process alive after break
