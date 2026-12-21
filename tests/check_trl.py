"""fast_train.py against TRL's SFTTrainer (docs/decisions.md D20): 50 steps on the same rows in the same order, with the same loss mask, optimiser and learning rates. The training losses
and the validation loss after 50 steps must agree.   Usage: python tests/check_trl.py   (needs /vol and one GPU)"""
import json, math, subprocess, sys, types
import torch
sys.path[:0] = ["src/train", "src/eval"]
import fast_train as ft
INIT, DATA, STEPS, BS, LR = "/vol/runs/cpt3/final", "/vol/data/sft_v4", 50, 64, 2e-5
subprocess.run(f"rm -rf /tmp/ft && python src/train/fast_train.py --task sft --init {INIT} --data {DATA} --lr {LR} --min-lr 0.08 --warmup 30 --epochs 1 --batch-rows {BS} --micro-tokens 8192 "
               f"--max-steps {STEPS} --optim torch --out /tmp/ft > /tmp/ft.txt 2>&1 || (tail -20 /tmp/ft.txt; exit 1)", shell=True, check=True)
mine = [json.loads(l) for l in open("/tmp/ft/log_0.jsonl")]
D = ft.SFTData(types.SimpleNamespace(data=DATA, max_len=2048, batch_rows=BS, micro_tokens=8192, epochs=1, seed=42, replay=""), 0, 1)
rows = [D.rows[j] for j in D.order[:STEPS * BS]]; toks = [sum(sum(t != -100 for t in r[1][1:]) for r in rows[i * BS:(i + 1) * BS]) for i in range(STEPS)]
from datasets import Dataset
from torch.utils.data import SequentialSampler
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B"); model = AutoModelForCausalLM.from_pretrained(INIT, dtype=torch.float32)
opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(.9, .999), eps=1e-8, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 30) * (.08 + .92 * .5 * (1 + math.cos(math.pi * min(1, i / STEPS)))))


def collate(b):
    n = max(len(r["input_ids"]) for r in b); pad = lambda v, x: v + [x] * (n - len(v))
    return {"input_ids": torch.tensor([pad(r["input_ids"], 151643) for r in b]), "labels": torch.tensor([pad(r["labels"], -100) for r in b]), "attention_mask": torch.tensor([pad([1] * len(r["input_ids"]), 0) for r in b])}


class T(SFTTrainer):
    def _get_train_sampler(self, *a, **k): return SequentialSampler(self.train_dataset)


cfg = SFTConfig(output_dir="/tmp/trl", max_steps=STEPS, per_device_train_batch_size=4, gradient_accumulation_steps=BS // 4, logging_steps=1, fp16=True, bf16=False, max_grad_norm=1.0, report_to=[], save_strategy="no",
                dataset_kwargs={"skip_prepare_dataset": True}, remove_unused_columns=False, gradient_checkpointing=False, seed=42)
t = T(model=model, args=cfg, train_dataset=Dataset.from_list([{"input_ids": list(a), "labels": list(b)} for a, b in rows]), data_collator=collate, processing_class=tok, optimizers=(opt, sched)); t.train()
theirs = [h["loss"] for h in t.state.log_history if "loss" in h]; assert len(theirs) == STEPS
net = t.model.cuda(); fast = ft.Fast(net, "cuda", False); amp = lambda: torch.autocast("cuda", dtype=torch.float16); s = n = 0
for ids, lab in D.split(D.valrows):
    a, b = ft.step_loss(fast, amp, ids.cuda(), lab.cuda()); s, n = s + float(a), n + b
gaps, prev = [], 0
for r in mine:
    if "loss" in r:
        w = range(prev, r["step"]); prev = r["step"]; x = sum(theirs[i] * toks[i] for i in w) / sum(toks[i] for i in w); gaps.append(abs(x - r["loss"])); print(f"steps to {r['step']:3d}: fast_train {r['loss']:.4f}  trl {x:.4f}")
v = next(r["val_sft"] for r in reversed(mine) if "val_sft" in r); print(f"validation loss after {STEPS} steps: fast_train {v:.4f}  trl {s / n:.4f}")
ok = max(gaps) < .02 and abs(v - s / n) < .005; json.dump({"steps": STEPS, "largest_training_gap": round(max(gaps), 4), "val_fast_train": v, "val_trl": round(s / n, 4), "pass": ok}, open("results/trl_check.json", "w"), indent=1)
print("PASS" if ok else "FAIL")
