"""SFT and chat-vector scripts, run end to end on a tiny random Qwen2 (tied embeddings, real tokenizer). No GPU needed.
Usage: python tests/test_sft.py"""
import json
import os
import runpy
import sys
import tempfile

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")


def tiny(seed):
    torch.manual_seed(seed)
    return Qwen2ForCausalLM(Qwen2Config(vocab_size=151936, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                        num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True))


SEEDS = {"Qwen/Qwen2.5-0.5B": 0, "Qwen/Qwen2.5-0.5B-Instruct": 1}
real = AutoModelForCausalLM.from_pretrained
AutoModelForCausalLM.from_pretrained = lambda name, **k: tiny(SEEDS[name]) if name in SEEDS else real(name, **k)


def run(script, *argv):
    sys.argv = [script, *argv]
    runpy.run_path(os.path.join(ROOT, script), run_name="__main__")


def test_sft():
    long = {"messages": [{"role": "user", "content": "خبر " * 3000}, {"role": "assistant", "content": "خلاصہ"}], "source": "long"}
    short = [{"messages": [{"role": "user", "content": f"سوال {i} " * (i + 1)}, {"role": "assistant", "content": f"جواب {i}"}],
              "source": "short"} for i in range(12)]
    multi = {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"},
                          {"role": "user", "content": "Bye"}, {"role": "assistant", "content": "See you."}], "source": "multi"}
    data = os.path.join(TMP, "sft")
    os.makedirs(data)
    for s, rows in (("train", [long, multi] + short), ("val", short[:3])):
        with open(f"{data}/sft_{s}.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    sys.path.insert(0, os.path.join(ROOT, "src", "train"))
    import sft
    ds = sft.SFTData(f"{data}/sft_train.jsonl", tok, 1024)
    assert len(ds) == 13 and dict(ds.dropped) == {"long": 1}
    r = ds[0]                                                    # the multi-turn row
    sup = tok.decode([i for i, l in zip(r["input_ids"], r["labels"]) if l != -100])
    assert sup == "Hello!<|im_end|>See you.<|im_end|>", sup
    full = tok.decode(r["input_ids"])
    assert full.startswith("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n") and "Alibaba" not in full
    # the training prefix is token-for-token the prompt used by the evals
    from gen_utils import chat_prompt
    assert full.startswith(chat_prompt(tok, "Hi"))
    run("src/train/sft.py", "--model", "Qwen/Qwen2.5-0.5B", "--data", data, "--out", f"{TMP}/run", "--global-batch", "4")
    info = json.load(open(f"{TMP}/run/run_info.json"))
    assert info["train_rows"] == 13 and info["dropped_too_long"] == {"long": 1}
    assert AutoTokenizer.from_pretrained(f"{TMP}/run/final").eos_token == "<|im_end|>"
    assert 151645 in json.load(open(f"{TMP}/run/final/generation_config.json"))["eos_token_id"]
    real(f"{TMP}/run/final")


def test_chat_vector():
    tiny(2).save_pretrained(f"{TMP}/cpt")
    run("src/train/chat_vector.py", "--cpt", f"{TMP}/cpt", "--out", f"{TMP}/cv")
    got = dict(real(f"{TMP}/cv", dtype=torch.float32).named_parameters())
    b, i, c = (dict(tiny(s).named_parameters()) for s in (0, 1, 2))
    for n in got:
        assert torch.allclose(got[n], c[n] + i[n] - b[n], atol=1e-3), f"{n} is not cpt + instruct - base"


if __name__ == "__main__":
    test_sft(); print("sft ok")
    test_chat_vector(); print("chat vector ok")
