"""Is the rebuilt stage-2 mix the one the Kaggle run was trained on, in the same order? The Kaggle log gives the mean training loss of every 20 steps (320 blocks).
The loss of the final stage-2 checkpoint on the same blocks must rise and fall with it (which texts are hard does not depend on the model). A wrong token budget,
language share or document order would give other blocks, and a correlation near 0. The first 60 windows are used.

Usage: python tests/check_stage2_order.py   (needs /vol)"""
import json, os, sys, time
import numpy as np, torch
sys.path.insert(0, "src/train")
import fast_train as ft
from transformers import AutoModelForCausalLM

log = [json.loads(l) for l in open("/vol/kaggle_v2/cpt2/log_0.jsonl")]
rows = [r for r in log if "loss" in r and r["step"] % 20 == 0 and 40 <= r["step"] <= 1220]
x = np.memmap("/vol/mixes/stage2/train.bin", dtype=np.uint32, mode="r").reshape(-1, 2048)
hf = AutoModelForCausalLM.from_pretrained("/vol/kaggle_v2/cpt2/final", dtype=torch.float32).cuda()
m = ft.Fast(hf, "cuda", False)
amp = lambda: torch.autocast("cuda", dtype=torch.float16)
t = time.time()


def loss(blocks):
    s = n = 0
    for j in range(0, len(blocks), 8):
        b = torch.from_numpy(blocks[j:j + 8].astype(np.int64)).cuda()
        a, k = ft.step_loss(m, amp, b, b)
        s, n = s + float(a), n + k
    return s / n


ref = np.array([r["loss"] for r in rows])
got = np.array([loss(x[(r["step"] - 20) * 16:r["step"] * 16][::4]) for r in rows])     # every fourth block of the window
other = np.array([loss(x[(r["step"] + 1800) * 16:(r["step"] + 1820) * 16][::4]) for r in rows])   # control: windows that were never trained


def detrend(v):                                         # the training loss also falls over time
    i = np.arange(len(v)); return v - np.polyval(np.polyfit(i, v, 2), i)


r1, r0 = np.corrcoef(detrend(ref), detrend(got))[0, 1], np.corrcoef(detrend(ref), detrend(other))[0, 1]
print(f"{len(rows)} windows in {time.time() - t:.0f} s: correlation with the Kaggle log {r1:.3f}; control with other blocks {r0:.3f}")
print("PASS" if r1 > 0.6 and abs(r0) < 0.4 else "FAIL")
