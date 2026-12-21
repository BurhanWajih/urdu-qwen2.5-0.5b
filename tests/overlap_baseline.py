"""How much do disjoint parts of the corpus share anyway? Sets the scale for the overlap that check_stage3_mix.py reports, by part and language, with examples."""
import re, sys
import numpy as np
from collections import Counter
from transformers import AutoTokenizer
rd = lambda p: np.fromfile(p, dtype=np.uint32).reshape(-1, 2048)
x, old = rd("/vol/mixes/stage3/train.bin"), rd("/vol/mixes/stage2/train.bin")
tr, N, pick = old[:1763 * 16], 24, [100, 700, 1300, 1900]
def hashes(a, cols=None):
    cols = np.arange(a.shape[1] - N + 1) if cols is None else np.array(cols)
    h = np.zeros((len(a), len(cols)), np.uint64)
    for k in range(N): h = h * np.uint64(6364136223846793005) + a[:, cols + k].astype(np.uint64) + np.uint64(1442695040888963407)
    return h
def index(a): return np.unique(np.concatenate([hashes(a[i:i + 2000]).ravel() for i in range(0, len(a), 2000)]))
def member(s, v): return s[np.minimum(np.searchsorted(s, v), len(s) - 1)] == v
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
ar = re.compile(r"[\u0600-\u06ff]")
lang = lambda a: np.array([len(ar.findall(s)) > len(s) / 3 for s in tok.batch_decode(a[:, :200])])
half = len(tr) // 2
A, B = index(tr[:half]), index(tr[half:])
full = np.union1d(A, B)
def show(name, blocks, idx):
    h, u = member(idx, hashes(blocks, pick)), lang(blocks)
    for n, m in (("Urdu", u), ("English", ~u)):
        print(f"{name:52s} {n:8s} {m.sum():6d} blocks: {h[m].mean():.2%} of runs, {(h[m].sum(1) >= 2).mean():.2%} of blocks with 2+, {(h[m].sum(1) == 4).mean():.2%} with 4", flush=True)
    return h
print("BASELINE, different documents by construction, index = half of the trained part")
show("trained half 1 in trained half 2", tr[:half][::3], B); show("stage-2 blocks never reached, in trained half 2", old[len(tr):][::3], B)
print("STAGE 3, same index size, then the full index")
main = 70961
show("stage-3 main in trained half 2", x[:main][::5], B); show("stage-3 closing in trained half 2", x[main:][::2], B)
show("stage-3 main in all trained", x[:main][::5], full)
h = show("stage-3 closing in all trained", x[main:], full)
r, c = np.nonzero(h); rng = np.random.default_rng(1)
print("EXAMPLES of shared runs in the closing part")
for j in rng.choice(len(r), 14, replace=False): print(" *", repr(tok.decode(x[main + r[j], pick[c[j]]:pick[c[j]] + N])))
