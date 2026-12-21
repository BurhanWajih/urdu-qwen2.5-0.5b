"""Checks of the stage-3 mix, independent of the script that built it: is any text in it that stage 2 was trained on, are the shares right, is it clean?

Usage: python tests/check_stage3_mix.py   (needs /vol)"""
import json, re, sys
import numpy as np
from transformers import AutoTokenizer
sys.path.insert(0, "src/data")
from prepare_cpt_stage3 import CTRL, TAG

rd = lambda p: np.fromfile(p, dtype=np.uint32).reshape(-1, 2048)
x, old = rd("/vol/mixes/stage3/train.bin"), rd("/vol/mixes/stage2/train.bin")
trained, st, N = old[:1763 * 16], json.load(open("/vol/mixes/stage3/mix_stats.json")), 24


def hashes(a):                                          # one 64-bit hash for every run of N tokens inside a block
    h = np.zeros((a.shape[0], a.shape[1] - N + 1), np.uint64)
    for k in range(N):
        h = h * np.uint64(6364136223846793005) + a[:, k:a.shape[1] - N + 1 + k].astype(np.uint64) + np.uint64(1442695040888963407)
    return h


seen = np.unique(np.concatenate([hashes(trained[i:i + 2000]).ravel() for i in range(0, len(trained), 2000)]))
pick = [100, 700, 1300, 1900]
q = hashes(x)[:, pick] if len(x) < 5000 else np.concatenate([hashes(x[i:i + 2000])[:, pick] for i in range(0, len(x), 2000)])


def member(v):
    return seen[np.minimum(np.searchsorted(seen, v), len(seen) - 1)] == v


hit = member(q)
ctl = member(hashes(trained[:2000])[:, pick])
print(f"{len(x)} blocks ({x.size / 1e6:.1f}M tokens), {len(x) // 16} steps; stats say {st['blocks']}")
print(f"24-token runs that stage 2 was trained on: {hit.mean():.3%} of samples, blocks with 2 or more of 4: {(hit.sum(1) >= 2).mean():.3%} (control on trained blocks: {ctl.mean():.0%})")
u = len(np.unique(q[:, 1])) / len(q)
print(f"distinct blocks: {u:.3%}")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
rng = np.random.default_rng(0)
ar = re.compile(r"[\u0600-\u06ff]")
main = st["main_blocks"]
for name, part in (("main", x[:main]), ("closing", x[main:])):
    t = tok.batch_decode(part[rng.choice(len(part), 1500, replace=False)])
    ur = np.mean([len(ar.findall(s)) > len(s) / 3 for s in t])
    bad = sum(bool(TAG.search(s) or CTRL.search(s.strip("\ufffd"))) for s in t)
    print(f"{name}: {len(part)} blocks, {ur:.1%} Urdu, {bad} of 1500 sampled blocks with tags or control characters")
print(json.dumps(st))
# Different documents of this corpus share about 1.6% of such runs anyway (templated articles, quotations): tests/overlap_baseline.py measured 1.62% between
# the two halves of the trained part and 1.59% between stage 3 and one half; no block of the halves had all 4. A block that was used again has all 4.
ok = hit.mean() < 0.03 and (hit.sum(1) == 4).mean() < 0.002 and ctl.mean() == 1 and u > 0.99 and abs(st["urdu_share"] - 0.7) < 0.005 and int(x.max()) < 151665
print("PASS" if ok else "FAIL"); sys.exit(not ok)
