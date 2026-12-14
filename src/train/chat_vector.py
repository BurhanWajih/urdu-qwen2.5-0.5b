"""Q2 arm (c) - chat vector (Huang et al., 2024): CPT model + (Qwen2.5-0.5B-Instruct - Qwen2.5-0.5B).

Adds Qwen's own instruction-tuning weight delta to our CPT checkpoint, with no SFT of our own. If arm (c)
matches arm (b) CPT->SFT, our SFT adds little beyond what Qwen's delta already gives; if (b) wins, our SFT
data matters. All three models share architecture and vocabulary, so every tensor is added.
Usage: python src/train/chat_vector.py --cpt runs/cpt_ur70/final --out runs/chatvec_ur70 [--scale 1.0]
"""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--cpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--scale", type=float, default=1.0)
args = ap.parse_args()

load = lambda m: AutoModelForCausalLM.from_pretrained(m, dtype=torch.float32)
base, inst, cpt = load("Qwen/Qwen2.5-0.5B"), load("Qwen/Qwen2.5-0.5B-Instruct"), load(args.cpt)
b, i = base.state_dict(), inst.state_dict()
with torch.no_grad():
    for name, p in cpt.state_dict().items():
        p.add_(args.scale * (i[name] - b[name]))
cpt.to(torch.float16).save_pretrained(args.out, safe_serialization=True)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")   # Instruct's eos = <|im_end|>
tok.save_pretrained(args.out)
inst.generation_config.save_pretrained(args.out)
print("saved", args.out)
