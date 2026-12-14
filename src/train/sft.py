"""Phase 3 - Supervised fine-tuning in ChatML, loss on assistant tokens only.

The SAME script, data, hyper-parameters and seed are used for every Q2 arm; only --model changes:
  (a) Base->SFT:  --model Qwen/Qwen2.5-0.5B
  (b) CPT->SFT:   --model runs/cpt_<chosen>/final

Label masking is done here explicitly (not via a library flag) so it can be checked: for each assistant
turn, the tokens between "<|im_start|>assistant\n" and its "<|im_end|>" (inclusive) get labels, every
other token gets -100. The model therefore learns to *emit* <|im_end|>, which is what stops generation
(the classic "it never stops talking" bug comes from not training on it). The saved tokenizer gets
eos_token = <|im_end|> so the demo and generation code stop correctly.

Usage: python src/train/sft.py --model Qwen/Qwen2.5-0.5B --out runs/sft_base_s42 --seed 42
       python src/train/sft.py ... --check-masking      # print one example's masked tokens and exit
"""
import argparse
import json
import math
import os

import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments,
                          get_cosine_with_min_lr_schedule_with_warmup)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def encode(tok, messages, max_len):
    """Token ids + labels with only assistant spans supervised."""
    ids, labels = [], []
    prev = []
    for i, m in enumerate(messages):
        upto = tok.apply_chat_template(messages[:i + 1], tokenize=False)
        cur = tok(upto, add_special_tokens=False)["input_ids"]
        assert cur[:len(prev)] == prev, "chat template is not prefix-stable"
        new = cur[len(prev):]
        if m["role"] == "assistant":
            header = tok("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
            assert new[:len(header)] == header
            body = new[len(header):]
            # body ends with "<|im_end|>\n": supervise up to and including <|im_end|>, not the newline
            lab = [-100] * len(header) + body[:-1] + [-100]
        else:
            lab = [-100] * len(new)
        ids += new
        labels += lab
        prev = cur
    return ids[:max_len], labels[:max_len]


class SFTData(Dataset):
    def __init__(self, path, tok, max_len):
        self.rows = []
        for l in open(path, encoding="utf-8"):
            ids, lab = encode(tok, json.loads(l)["messages"], max_len)
            if any(x != -100 for x in lab):
                self.rows.append((ids, lab))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def collate(pad_id):
    def f(batch):
        n = max(len(x) for x, _ in batch)
        ids = torch.full((len(batch), n), pad_id)
        lab = torch.full((len(batch), n), -100)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, (x, y) in enumerate(batch):
            ids[i, :len(x)], lab[i, :len(y)], att[i, :len(x)] = torch.tensor(x), torch.tensor(y), 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "sft"))
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--micro-batch", type=int, default=2,
                    help="per-GPU sequences; 4 x 1024 OOMs a 16 GB T4 (fp32 logits over a 152k vocab)")
    ap.add_argument("--global-batch", type=int, default=64, help="sequences per optimizer step")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--check-masking", action="store_true")
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args()

    # every arm uses the Qwen2.5 tokenizer + its ChatML template, whatever checkpoint is loaded
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    if args.check_masking:
        row = json.loads(open(os.path.join(args.data, "sft_train.jsonl"), encoding="utf-8").readline())
        ids, lab = encode(tok, row["messages"], args.max_len)
        print("FULL:", tok.decode(ids))
        print("\nSUPERVISED:", tok.decode([i for i, l in zip(ids, lab) if l != -100]))
        return

    train = SFTData(os.path.join(args.data, "sft_train.jsonl"), tok, args.max_len)
    val = SFTData(os.path.join(args.data, "sft_val.jsonl"), tok, args.max_len)
    n_gpu = max(1, torch.cuda.device_count())
    accum = max(1, args.global_batch // (args.micro_batch * n_gpu))
    steps = math.ceil(args.epochs * len(train) / (args.micro_batch * n_gpu * accum))
    bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8  # native bf16 only (T4: fp16)

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.config.use_cache = False
    targs = TrainingArguments(
        output_dir=args.out, per_device_train_batch_size=args.micro_batch, per_device_eval_batch_size=args.micro_batch,
        gradient_accumulation_steps=accum, max_steps=steps, learning_rate=args.lr, weight_decay=0.0,
        max_grad_norm=1.0, optim="adamw_bnb_8bit" if torch.cuda.is_available() else "adamw_torch",
        bf16=bf16, fp16=torch.cuda.is_available() and not bf16, gradient_checkpointing=True,
        eval_strategy="steps", eval_steps=max(1, steps // 10), logging_steps=10, save_strategy="no",
        report_to=["wandb"] if args.wandb else [], seed=args.seed, data_seed=args.seed,
        group_by_length=True, remove_unused_columns=False, ddp_find_unused_parameters=False, run_name=os.path.basename(args.out))
    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=val,
                      data_collator=collate(tok.convert_tokens_to_ids("<|endoftext|>")))
    trainer.create_optimizer()
    trainer.lr_scheduler = get_cosine_with_min_lr_schedule_with_warmup(
        trainer.optimizer, num_warmup_steps=max(1, int(0.03 * steps)), num_training_steps=steps, min_lr_rate=0.1)
    trainer.train()
    trainer.evaluate()
    if not trainer.is_world_process_zero():       # DDP: only rank 0 writes files
        return

    final = os.path.join(args.out, "final")
    model.to(torch.bfloat16 if bf16 else torch.float16).save_pretrained(final, safe_serialization=True)
    tok.eos_token = "<|im_end|>"
    tok.save_pretrained(final)
    model.generation_config.eos_token_id = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    model.generation_config.save_pretrained(final)
    json.dump({"args": vars(args), "train_rows": len(train), "val_rows": len(val), "steps": steps,
               "grad_accum": accum, "log_history": trainer.state.log_history},
              open(os.path.join(args.out, "run_info.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
