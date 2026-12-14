"""Phase 2 - Continual pre-training of Qwen2.5-0.5B on a packed mix from prepare_cpt_mix.py.

  --method full            full fine-tuning (default; 0.5B fits a 16 GB T4 with 8-bit AdamW + checkpointing)
  --method lora            LoRA on all linear layers
  --method lora --train-embeddings   LoRA + trainable embed_tokens/lm_head (PEFT unties Qwen's tied
                           embeddings; adds ~2 x 136M trainable params - report this)

LR schedule follows continual-pretraining practice (Ibrahim et al. 2024): re-warm linearly, then cosine
decay to 10% of peak. Two validation losses are logged (Urdu, English) every --eval-every steps; they are
the Q1 trade-off measured during training. Final BPB is measured separately with src/eval/bpb.py.

Usage:
  python src/train/cpt.py --data data/mixes/ur70_20M --out runs/cpt_ur70_20M            # one arm
  python src/train/cpt.py --data data/mixes/ur70_20M --out runs/bench --benchmark      # tokens/sec only
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback,
                          TrainingArguments, get_cosine_with_min_lr_schedule_with_warmup)


class Blocks(Dataset):
    def __init__(self, path, seq_len, limit=None):
        arr = np.memmap(path, dtype=np.uint32, mode="r")
        self.x = arr.reshape(-1, seq_len)
        if limit:
            self.x = self.x[:limit]

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        ids = torch.from_numpy(self.x[i].astype(np.int64))
        return {"input_ids": ids, "labels": ids.clone()}


class Throughput(TrainerCallback):
    def __init__(self, tokens_per_step):
        self.tps, self.t0, self.s0 = tokens_per_step, None, None

    def on_step_end(self, args, state, control, **kw):
        if state.global_step == 5:                       # skip warm-up / compilation steps
            self.t0, self.s0 = time.time(), 5
        elif self.t0 and state.global_step % 10 == 0:
            rate = (state.global_step - self.s0) * self.tps / (time.time() - self.t0)
            state.log_history.append({"step": state.global_step, "tokens_per_sec": rate})
            print(f"[throughput] step {state.global_step}: {rate:,.0f} tokens/s "
                  f"= {10e6 / rate / 3600:.2f} h per 10M tokens", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", choices=["full", "lora"], default="full")
    ap.add_argument("--train-embeddings", action="store_true")
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None, help="peak LR (default: 5e-5 full, 2e-4 lora)")
    ap.add_argument("--warmup-ratio", type=float, default=0.02)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--global-batch-tokens", type=int, default=65536)
    ap.add_argument("--micro-batch", type=int, default=1,
                    help="per-GPU sequences; 2 x 2048 OOMs a 16 GB T4 (fp32 logits over a 152k vocab)")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=0, help="0 = only save the final model")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--benchmark", action="store_true", help="run 60 steps, report tokens/sec, exit")
    ap.add_argument("--max-steps", type=int, default=0, help="override (smoke tests only)")
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args()

    stats = json.load(open(os.path.join(args.data, "mix_stats.json")))
    seq = stats["seq_len"]
    n_gpu = max(1, torch.cuda.device_count())
    accum = max(1, args.global_batch_tokens // (seq * args.micro_batch * n_gpu))
    tokens_per_step = seq * args.micro_batch * n_gpu * accum
    bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8  # native bf16 only (T4: fp16)
    lr = args.lr or (5e-5 if args.method == "full" else 2e-4)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.config.use_cache = False
    if args.method == "lora":
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0, task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                         modules_to_save=["embed_tokens", "lm_head"] if args.train_embeddings else None)
        model = get_peft_model(model, cfg)
        model.enable_input_require_grads()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())

    train = Blocks(os.path.join(args.data, "train.bin"), seq, limit=60 * accum * args.micro_batch * n_gpu if args.benchmark else None)
    n_eval = 4 if args.max_steps else 200
    evals = {"urdu": Blocks(os.path.join(args.data, "val_urdu.bin"), seq, limit=n_eval),
             "english": Blocks(os.path.join(args.data, "val_english.bin"), seq, limit=n_eval)}
    steps = 60 if args.benchmark else math.ceil(len(train) / (args.micro_batch * n_gpu * accum))
    if args.max_steps:
        steps = args.max_steps

    targs = TrainingArguments(
        output_dir=args.out, per_device_train_batch_size=args.micro_batch, per_device_eval_batch_size=args.micro_batch,
        gradient_accumulation_steps=accum, max_steps=steps, learning_rate=lr, weight_decay=0.1,
        adam_beta1=0.9, adam_beta2=0.95, max_grad_norm=1.0,
        optim="adamw_bnb_8bit" if torch.cuda.is_available() else "adamw_torch",
        bf16=bf16, fp16=torch.cuda.is_available() and not bf16, gradient_checkpointing=True,
        eval_strategy="no" if args.benchmark else "steps", eval_steps=args.eval_every,
        logging_steps=10, save_strategy="steps" if args.save_every else "no", save_steps=args.save_every or 10**9,
        save_total_limit=3, report_to=["wandb"] if args.wandb else [], seed=args.seed, data_seed=args.seed,
        dataloader_num_workers=2, remove_unused_columns=False, ddp_find_unused_parameters=False, run_name=os.path.basename(args.out))

    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=None if args.benchmark else evals,
                      callbacks=[Throughput(tokens_per_step)])
    trainer.create_optimizer()
    trainer.lr_scheduler = get_cosine_with_min_lr_schedule_with_warmup(
        trainer.optimizer, num_warmup_steps=max(1, int(args.warmup_ratio * steps)), num_training_steps=steps,
        min_lr_rate=args.min_lr_ratio)

    info = {"args": vars(args), "mix": stats, "steps": steps, "grad_accum": accum, "n_gpu": n_gpu,
            "tokens_per_step": tokens_per_step, "peak_lr": lr, "precision": "bf16" if bf16 else "fp16",
            "trainable_params": n_train, "total_params": n_total,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"}
    os.makedirs(args.out, exist_ok=True)
    print(json.dumps(info, indent=2), flush=True)
    if not args.benchmark:
        trainer.evaluate()                               # step-0 point of both loss curves
    t0 = time.time()
    trainer.train()
    info["train_seconds"] = round(time.time() - t0)
    if not args.benchmark:
        trainer.evaluate()
    if not trainer.is_world_process_zero():       # DDP (torchrun on Kaggle 2xT4): only rank 0 writes files
        return
    if not args.benchmark:
        final = os.path.join(args.out, "final")
        if args.method == "lora":
            model = model.merge_and_unload()             # merged weights -> same eval code for every arm
        half = torch.bfloat16 if bf16 else torch.float16     # 1 GB instead of 2 GB per arm
        model.to(half).save_pretrained(final, safe_serialization=True)
        tok.save_pretrained(final)
    json.dump(info | {"log_history": trainer.state.log_history},
              open(os.path.join(args.out, "run_info.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
