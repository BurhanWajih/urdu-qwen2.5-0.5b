"""Bilingual (Urdu-English) chat demo for the fine-tuned Qwen2.5-0.5B.
Usage: python demo/app.py [--model <local folder or Hugging Face model id>] [--share]      (default: our final model from the Hub; --share gives a public link)
"""
import argparse
import os
import sys
from threading import Thread

import gradio as gr
from transformers import LogitsProcessorList, RepetitionPenaltyLogitsProcessor, StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "eval"))
from gen_utils import SYSTEM, load  # noqa: E402   same loading and system prompt as the evaluation

EXAMPLES = ["ورزش کے تین فائدے بتائیں۔", "اس جملے کا انگریزی میں ترجمہ کریں: تعلیم ہر بچے کا حق ہے۔",
            "Translate to Urdu: The government has decided to build new hospitals.",
            "Explain photosynthesis in two sentences.", "Give three tips for learning a new language."]
CSS = """.message, textarea {unicode-bidi: plaintext; text-align: start;}
.message p, .message li {unicode-bidi: plaintext; font-family: 'Noto Naskh Arabic', 'Noto Nastaliq Urdu', system-ui; line-height: 1.9;}"""


class StopOnLoop(StoppingCriteria):
    """Stops when the last tokens are one sequence repeated three times or more (at least 24 tokens), so a loop does not fill the screen."""
    def __init__(self, start):
        self.start = start                               # prompt length: only the answer is checked

    def __call__(self, ids, scores, **kw):
        t = ids[0, self.start:].tolist()
        return any(len(t) >= (n := max(3 * p, 24)) and t[-n + p:] == t[-n:-p] for p in range(1, 61))


def build(model_name):
    tok, model, device = load(model_name)
    stop = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]

    def text(c):                                         # gradio 6 passes content as a list of parts
        return c if isinstance(c, str) else "".join(p.get("text", "") for p in c if isinstance(p, dict))

    def reply(message, history, temperature, max_tokens):
        msgs = [{"role": "system", "content": SYSTEM}]
        msgs += [{"role": h["role"], "content": text(h["content"])} for h in history[-6:]]     # last 3 turns
        prompt = tok.apply_chat_template(msgs + [{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        stream = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        n = enc["input_ids"].shape[1]
        penalty = RepetitionPenaltyLogitsProcessor(1.1, prompt_ignore_length=n)      # answer only: translations must reuse words of the prompt
        kw = dict(do_sample=True, temperature=temperature, top_p=0.9) if temperature > 0 else dict(do_sample=False)
        Thread(target=model.generate, kwargs=dict(**enc, streamer=stream, max_new_tokens=int(max_tokens), eos_token_id=stop,
                                                  pad_token_id=tok.pad_token_id, logits_processor=LogitsProcessorList([penalty]),
                                                  stopping_criteria=StoppingCriteriaList([StopOnLoop(n)]), **kw)).start()
        out = ""
        for piece in stream:
            out += piece
            yield out

    return gr.ChatInterface(
        reply, title="Urdu–English assistant (Qwen2.5-0.5B, continued pretraining → fine-tuning)",
        description="A 0.5B research model from a course project. It makes factual mistakes: check anything important.",
        examples=[[e, 0.0, 300] for e in EXAMPLES], cache_examples=False,
        additional_inputs=[gr.Slider(0, 1, 0.0, step=0.1, label="Temperature (0 = deterministic)"),
                           gr.Slider(50, 800, 300, step=50, label="Maximum new tokens")])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hammad911/qwen2.5-0.5b-urdu-final")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build(a.model).launch(share=a.share, server_port=a.port, css=CSS)
