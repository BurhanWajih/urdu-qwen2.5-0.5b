"""Kill-and-resume check of fast_train.py on a GPU: the same short run three times, twice without a break and once killed (SIGKILL) after a saved state and
started again. Passes if the resumed run differs from an unbroken one by no more than a few times what two unbroken runs differ by.

Usage: python tests/check_resume.py cpt|sft   (needs /vol, see modal_app/run.py)"""
import json, os, shutil, signal, subprocess, sys, time
import numpy as np

TASK, T = sys.argv[1], "/tmp/resume"
shutil.rmtree(T, ignore_errors=True)
os.makedirs(T + "/mix"); os.makedirs(T + "/sft")
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
texts = [json.loads(l)["text"] for l in open("/vol/corpus/urdu/val.jsonl", encoding="utf-8")]
ids = np.array([t for e in tok(texts, add_special_tokens=False)["input_ids"] for t in e + [151643]], np.uint32)
blocks = ids[:len(ids) // 2048 * 2048].reshape(-1, 2048)
blocks[16:].tofile(T + "/mix/train.bin")
for n in ("urdu", "english"):
    blocks[:16].tofile(f"{T}/mix/val_{n}.bin")
STEPS = 60
if TASK == "cpt":
    cmd = f"--task cpt --data {T}/mix --lr 4e-5 --batch-tokens 16384"
else:
    src = "/vol/kaggle_out/proj/data/sft_v3/"
    for f, n in (("sft_train.jsonl", 6000), ("sft_val.jsonl", 100)):
        open(f"{T}/sft/{f}", "w").writelines(l for l, _ in zip(open(src + f), range(n)))
    cmd = f"--task sft --data {T}/sft --lr 2e-5 --epochs 1 --replay {T}/mix --replay-blocks 3 --keep-at 0.5"
cmd = f"python src/train/fast_train.py {cmd} --init /vol/kaggle_v2/cpt2/final --micro-tokens 4096 --max-steps {STEPS} --warmup 5 --resume --save-every 0.05 --out {T}/"


def start(name):
    return subprocess.Popen(["bash", "-c", "exec " + cmd + name], stdout=open(f"{T}/{name}.txt", "a"), stderr=subprocess.STDOUT)


runs = {n: start(n) for n in ("a", "b", "c")}
t0, killed = time.time(), None
while killed is None:
    if runs["c"].poll() is not None or time.time() - t0 > 400:
        raise SystemExit("run c ended before it could be killed:\n" + open(f"{T}/c.txt").read()[-3000:])
    log = [json.loads(l) for l in open(f"{T}/c/log_0.jsonl")] if os.path.exists(f"{T}/c/log_0.jsonl") else []
    done = max([r.get("step", 0) for r in log if "loss" in r] or [0])
    if done >= 20 and os.path.exists(f"{T}/c/state.pt"):
        time.sleep(1.5)                                 # somewhere between two saves
        runs["c"].send_signal(signal.SIGKILL); runs["c"].wait(); killed = done
    time.sleep(0.2)
runs["c"] = start("c")
for n, p in runs.items():
    if p.wait():
        raise SystemExit(f"run {n} failed:\n" + open(f"{T}/{n}.txt").read()[-3000:])
from safetensors.torch import load_file
W = {n: load_file(f"{T}/{n}/final/model.safetensors") for n in runs}
W0 = load_file("/vol/kaggle_v2/cpt2/final/model.safetensors")


def dist(x, y):
    return sum((x[k].float() - y[k].float()).pow(2).sum().item() for k in x) ** 0.5


L = {n: [json.loads(l) for l in open(f"{T}/{n}/log_0.jsonl")] for n in runs}
print("killed after logged step", killed, "| resumed from step", [r["resumed"] for r in L["c"] if "resumed" in r])
for n in runs:
    print(n, "losses", {r["step"]: r["loss"] for r in L[n] if "loss" in r}, "| last val", {k: v for k, v in L[n][-1].items()}, "| rows", len(L[n]))
move, ab, ac = dist(W["a"], W0), dist(W["a"], W["b"]), dist(W["a"], W["c"])
print(f"weights moved by training {move:.4f}; unbroken runs differ by {ab:.5f} ({ab / move:.2%}), resumed run by {ac:.5f} ({ac / move:.2%})")
la, lc = L["a"][-1], L["c"][-1]
gap = max(abs(la[k] - lc[k]) for k in la if k.startswith("val_"))
print(f"largest validation loss gap {gap:.4f}; state.pt removed: {not os.path.exists(T + '/c/state.pt')}; kept copies: {sorted(d for d in os.listdir(T + '/c') if d.startswith('ckpt'))}")
steps_ok = [r["step"] for r in L["c"] if "loss" in r] == [r["step"] for r in L["a"] if "loss" in r]
ok = ac < max(3 * ab, 0.02 * move) and gap < 0.003 and steps_ok
print("PASS" if ok else "FAIL"); sys.exit(not ok)
