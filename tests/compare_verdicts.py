"""Agreement of two verdict files of dev_compare.py: python tests/compare_verdicts.py <reference.json> <new.json>"""
import json, sys
from collections import Counter
a, b = ({r["id"]: r["outcome"] for r in json.load(open(p))} for p in sys.argv[1:3])
score = lambda v: sum({"win": 1, "tie": .5, "loss": 0}[x] for x in v.values()) / len(v)
same = sum(a[k] == b[k] for k in a); flip = sum({a[k], b[k]} == {"win", "loss"} for k in a)
print(f"reference {dict(Counter(a.values()))} score {score(a):.3f} | new {dict(Counter(b.values()))} score {score(b):.3f} | same outcome {same}/{len(a)}, opposite {flip}")
print("PASS" if abs(score(a) - score(b)) <= 0.06 and flip <= 0.06 * len(a) and same >= 0.75 * len(a) else "FAIL")
