"""Compare two SFT sets row by row: python tests/compare_sft.py <old dir> <new dir>"""
import json, sys
from collections import Counter
old, new = ([json.loads(l) for s in ("train", "val") for l in open(f"{d}/sft_{s}.jsonl", encoding="utf-8")] for d in sys.argv[1:3])
key = lambda r: json.dumps(r["messages"], ensure_ascii=False, sort_keys=True)
a, b = Counter(map(key, old)), Counter(map(key, new))
print(f"rows {len(old)} -> {len(new)}; distinct {len(a)} -> {len(b)}; distinct rows in both {len(a.keys() & b.keys())}; identical sets: {a == b}")
for name, x, y in (("only in old", a.keys() - b.keys(), old), ("only in new", b.keys() - a.keys(), new)):
    print(name, dict(Counter(r["source"] for r in {key(r): r for r in y if key(r) in x}.values()).most_common()))
