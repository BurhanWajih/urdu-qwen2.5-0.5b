"""Shared helpers for generation-based evaluation (FLORES, XL-Sum, judge prompts, language consistency).

Two prompt modes, because the comparison includes both base and chat models:
  chat  the tokenizer's ChatML template (Instruct, our SFT models); generation stops at <|im_end|>
  base  plain few-shot completion (Base, CPT-only checkpoints); generation stops at a blank line
Every output is saved per sample so that failure cases can be read later.
"""
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick_device():
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def load(model_name):
    device, dtype = pick_device()
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = "<|endoftext|>"
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device).eval()
    return tok, model, device


SYSTEM = "You are a helpful assistant."   # same for every model (Instruct's own default names Qwen)


def chat_prompt(tok, user, system=SYSTEM):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(tok, model, device, prompts, mode, max_new_tokens=256, batch_size=16):
    """Greedy decoding (deterministic, so model differences are not sampling noise)."""
    stop_ids = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    outs = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             eos_token_id=stop_ids, pad_token_id=tok.pad_token_id)
        for row in gen[:, enc["input_ids"].shape[1]:]:
            text = tok.decode(row, skip_special_tokens=True)
            hit_limit = not any(t in stop_ids for t in row.tolist())
            if mode == "base":                      # completion models: cut at the end of the answer
                text = text.split("\n\n")[0]
            outs.append({"output": text.strip(), "hit_max_tokens": hit_limit})
    return outs


def save_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
