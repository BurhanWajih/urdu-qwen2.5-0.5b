"""Sliding-window NLL must (1) score every token exactly once and (2) equal the plain full-context
NLL whenever the document fits in one window. Run: python tests/test_bpb.py"""
import json, math, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "eval"))
from bpb import doc_nll
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32).eval()
eot = tok.convert_tokens_to_ids("<|endoftext|>")
text = json.loads(open("data/processed/urdu/heldout_news.jsonl").readline())["text"]
ids = tok.encode(text, add_special_tokens=False)[:300]

with torch.no_grad():
    x = torch.tensor([[eot] + ids])
    lp = torch.log_softmax(model(x).logits[0, :-1].float(), -1)
    ref = -lp.gather(1, x[0, 1:, None]).sum().item()
full = doc_nll(model, ids, eot, "cpu", max_len=1024, stride=512)
win = doc_nll(model, ids, eot, "cpu", max_len=128, stride=64)   # asserts every token scored once
print(f"reference {ref:.3f}  one-window {full:.3f}  windowed(128/64) {win:.3f}")
assert abs(full - ref) < 1e-2 * len(ids) / 100, "single-window NLL differs from reference"
assert win >= full * 0.98, "less context should not make the model much better"
print("bits/byte (300 tokens):", round(full / math.log(2) / len(tok.decode(ids).encode()), 3))
print("OK")
